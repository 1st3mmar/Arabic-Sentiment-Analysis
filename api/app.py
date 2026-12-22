"""FastAPI backend for the Arabic sentiment models (bonus feature).

Run from the repository root:      uvicorn api.app:app --reload
Swagger UI:                        http://127.0.0.1:8000/docs        Front end: http://127.0.0.1:8000/

* every model is loaded ONCE at start-up (in a background thread, so the web page opens immediately and shows "loading models ...");
* GET /health, GET /models, GET /results, POST /predict (one model, chosen with the "model" field), POST /compare (all models side by side);
* inputs are validated and errors are clear JSON messages.
Environment variables (optional): ASA_MODELS_DIR (folder with the saved models), ASA_LOAD_MODELS (comma-separated keys to load, default: all available).
"""
import csv
import json
import os
import sys
import threading
import time
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

try:
    from .preprocess import baseline_normalize, prepare
except ImportError:                                   # started as "cd api && uvicorn app:app"
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from preprocess import baseline_normalize, prepare

ROOT = Path(os.environ.get("ASA_ROOT", Path(__file__).resolve().parents[1]))
MODELS_DIR = Path(os.environ.get("ASA_MODELS_DIR", ROOT / "models"))
RESULTS_DIR = ROOT / "results" / "evaluation_metrics"
COMPARISON_CSV = ROOT / "results" / "comparison_table.csv"
FRONTEND = ROOT / "frontend" / "index.html"
MODEL_NAMES = {"tfidf_logreg": "TF-IDF + Logistic Regression (baseline)", "arabert_v2": "AraBERT v2", "marbert_v2": "MARBERT v2",
               "camelbert_da": "CAMeLBERT-DA", "xlm_roberta_base": "XLM-RoBERTa base", "mbert": "Multilingual BERT", "distilmbert": "DistilmBERT"}
MAX_CHARS = 2000
ID2LABEL = {0: "negative", 1: "positive"}


# ------------------------------------------------------------------ model loading
class LoadedModel:
    def __init__(self, key: str):
        self.key, self.name, self.kind = key, MODEL_NAMES[key], "transformer"
        self.available, self.reason, self.meta = False, "", {}
        self.state = "ready"                          # "loading" | "ready" | "unavailable"

    def predict_proba(self, cleaned: str) -> List[float]:
        raise NotImplementedError


class Baseline(LoadedModel):
    def __init__(self):
        super().__init__("tfidf_logreg")
        self.kind = "baseline"
        cfg = json.loads((RESULTS_DIR / "tfidf_logreg_metrics.json").read_text(encoding="utf-8"))["config"] if (RESULTS_DIR / "tfidf_logreg_metrics.json").exists() else {}
        self.use_norm = bool(cfg.get("norm", True))
        path = MODELS_DIR / "tfidf_logreg" / "tfidf_logreg.joblib"
        self.pipe = None
        if path.exists():
            try:
                import joblib
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self.pipe = joblib.load(path)
            except Exception as err:                  # e.g. saved with another scikit-learn version
                print(f"[api] could not load {path.name} ({err!r}); the baseline will be re-trained", flush=True)
        if self.pipe is None:
            self.pipe = self._train(cfg)
        self.available = True

    def _train(self, cfg: dict):
        import pandas as pd
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import FeatureUnion, Pipeline
        data = ROOT / "data" / "processed" / "train.csv.gz"
        if not data.exists() or not cfg:
            raise RuntimeError("baseline model file and training data are missing: run notebook 00 first")
        print("[api] training the TF-IDF baseline from data/processed/train.csv.gz (about a minute) ...", flush=True)
        tr = pd.read_csv(data, dtype={"text_clean": str}, keep_default_na=False)
        texts = tr["text_clean"].map(baseline_normalize) if cfg.get("norm") else tr["text_clean"]
        word = TfidfVectorizer(ngram_range=tuple(cfg["ngram"]), min_df=cfg["min_df"], sublinear_tf=True,
                               token_pattern=r"(?u)\b\w+\b|[.!؟?،,]" if cfg.get("punct") else r"(?u)\b\w\w+\b")
        feats = FeatureUnion([("word", word), ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=300_000))]) if cfg.get("char") else word
        pipe = Pipeline([("features", feats), ("clf", LogisticRegression(C=cfg["C"], solver="liblinear", max_iter=3000, random_state=42))]).fit(texts, tr["label"])
        try:
            import joblib
            (MODELS_DIR / "tfidf_logreg").mkdir(parents=True, exist_ok=True)
            joblib.dump(pipe, MODELS_DIR / "tfidf_logreg" / "tfidf_logreg.joblib", compress=3)
        except Exception:
            pass
        return pipe

    def predict_proba(self, cleaned: str) -> List[float]:
        text = baseline_normalize(cleaned) if self.use_norm else cleaned
        return [float(x) for x in self.pipe.predict_proba([text])[0]]


class TransformerModel(LoadedModel):
    def __init__(self, key: str):
        super().__init__(key)
        folder = MODELS_DIR / key
        if not (folder / "config.json").exists():
            self.reason = f"no saved model in {folder} (run notebook for '{key}' first)"
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.torch = torch
            self.meta = json.loads((folder / "asa_meta.json").read_text(encoding="utf-8")) if (folder / "asa_meta.json").exists() else {}
            self.max_length = int(self.meta.get("max_length", 128))
            self.prep = None
            if self.meta.get("preprocessing") == "arabert":
                from arabert.preprocess import ArabertPreprocessor            # may need Java (Farasa) for AraBERT v2
                self.prep = ArabertPreprocessor(model_name=self.meta.get("hf_id", "aubmindlab/bert-base-arabertv2"))
            self.tokenizer = AutoTokenizer.from_pretrained(folder)
            self.model = AutoModelForSequenceClassification.from_pretrained(folder).eval()
            self.available = True
        except Exception as err:
            self.reason = f"could not load: {err!r}"[:300]

    def predict_proba(self, cleaned: str) -> List[float]:
        text = self.prep.preprocess(cleaned) if self.prep is not None else cleaned
        enc = self.tokenizer([text], truncation=True, max_length=self.max_length, return_tensors="pt")
        with self.torch.inference_mode():
            logits = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
        return [float(x) for x in self.torch.softmax(logits.float(), dim=-1)[0]]


def wanted_keys() -> List[str]:
    wanted = [k.strip() for k in os.environ.get("ASA_LOAD_MODELS", "").split(",") if k.strip()]
    return [k for k in (wanted or list(MODEL_NAMES)) if k in MODEL_NAMES]


def load_one(key: str) -> LoadedModel:
    try:
        m = Baseline() if key == "tfidf_logreg" else TransformerModel(key)
    except Exception as err:
        m = LoadedModel(key)
        m.reason = f"could not load: {err!r}"[:300]
    m.state = "ready" if m.available else "unavailable"
    print(f"[api] {key}: " + ("loaded" if m.available else f"NOT available ({m.reason})"), flush=True)
    return m


def load_all() -> Dict[str, LoadedModel]:
    """Synchronous loader (used by the tests and by ASA_LOAD_SYNC=1)."""
    return {key: load_one(key) for key in wanted_keys()}


def _background_loader(app: FastAPI, keys: List[str]):
    for key in keys:                                  # the baseline is first: it is small, so the page is usable at once
        app.state.registry[key] = load_one(key)
        app.state.default = default_model(app.state.registry)
    app.state.loading_done.set()
    print("[api] all models processed. Ready. Open the page at / (Swagger UI at /docs)", flush=True)


def default_model(registry: Dict[str, LoadedModel]) -> str:
    """The best Transformer by validation macro F1 (models/best_model/model_info.json) if available, otherwise the baseline."""
    try:
        key = json.loads((MODELS_DIR / "best_model" / "model_info.json").read_text(encoding="utf-8")).get("model_key")
        if key in registry and registry[key].available:
            return key
    except Exception:
        pass
    return "tfidf_logreg" if "tfidf_logreg" in registry and registry["tfidf_logreg"].available else next((k for k, m in registry.items() if m.available), "tfidf_logreg")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.started = time.time()
    keys = wanted_keys()
    app.state.loading_done = threading.Event()
    app.state.default = "tfidf_logreg"
    if os.environ.get("ASA_LOAD_SYNC") == "1":               # block until everything is loaded (tests)
        app.state.registry = load_all()
        app.state.default = default_model(app.state.registry)
        app.state.loading_done.set()
    else:                                                    # models are loaded ONCE, in the background: the port opens immediately
        app.state.registry = {}
        for k in keys:
            ph = LoadedModel(k); ph.state, ph.reason = "loading", "still loading - try again in a moment"
            app.state.registry[k] = ph
        threading.Thread(target=_background_loader, args=(app, keys), daemon=True, name="model-loader").start()
    yield


# ------------------------------------------------------------------ API
def validate_text(v: str) -> str:
    v = v.strip()
    if not v:
        raise ValueError("text must not be empty")
    if len(v) > MAX_CHARS:
        raise ValueError(f"text is too long ({len(v)} characters); the limit is {MAX_CHARS}")
    return v


class PredictRequest(BaseModel):
    text: str = Field(..., description="An Arabic hotel review", examples=["الفندق نظيف جدا والموظفين ودودين"])
    model: Optional[str] = Field(None, description="Model key (see GET /models). If omitted the default model is used.")

    @field_validator("text")
    @classmethod
    def check_text(cls, v: str) -> str:
        return validate_text(v)


class PredictResponse(BaseModel):
    model: str
    model_name: str
    label: str
    confidence: float
    probabilities: Dict[str, float]
    processed_text: str
    latency_ms: float


app = FastAPI(title="Arabic Sentiment Analysis API", version="1.0",
              description="Serves the models compared in the project (TF-IDF baseline + fine-tuned Transformers). Choose the model with the `model` field.",
              lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _row(m: LoadedModel, probs: List[float], ms: float) -> dict:
    idx = max(range(2), key=lambda i: probs[i])
    return dict(model=m.key, model_name=m.name, label=ID2LABEL[idx], confidence=round(probs[idx], 4),
                probabilities={"negative": round(probs[0], 4), "positive": round(probs[1], 4)}, latency_ms=round(ms, 2))


def _check_model(key: str) -> LoadedModel:
    if key not in MODEL_NAMES:
        raise HTTPException(status_code=400, detail=f"Unknown model '{key}'. Valid models: {list(MODEL_NAMES)}")
    m = app.state.registry.get(key)
    if m is None:
        raise HTTPException(status_code=503, detail=f"Model '{key}' is not loaded (it is not in ASA_LOAD_MODELS).")
    if not m.available:
        raise HTTPException(status_code=503, detail=f"Model '{key}' is not available: {m.reason}")
    return m


def _prepare_or_422(text: str) -> str:
    cleaned = prepare(text)
    if not cleaned:
        raise HTTPException(status_code=422, detail="After cleaning (removing the score-label opening, symbols, URLs ...) nothing is left to classify.")
    return cleaned


def _run(m: LoadedModel, cleaned: str) -> dict:
    t0 = time.perf_counter()
    probs = m.predict_proba(cleaned)
    return _row(m, probs, (time.perf_counter() - t0) * 1000)


class CompareRequest(BaseModel):
    text: str = Field(..., description="An Arabic hotel review", examples=["الفندق نظيف جدا والموظفين ودودين"])
    models: Optional[List[str]] = Field(None, description="Model keys to compare (see GET /models). If omitted, every available model is used.")

    @field_validator("text")
    @classmethod
    def check_text(cls, v: str) -> str:
        return validate_text(v)


@app.get("/health", tags=["service"])
def health():
    reg = app.state.registry
    done = app.state.loading_done.is_set()
    return {"status": "ok" if done else "loading", "uptime_s": round(time.time() - app.state.started, 1), "default_model": app.state.default,
            "models_available": [k for k, m in reg.items() if m.available],
            "models_loading": [k for k, m in reg.items() if m.state == "loading"],
            "models_total": len(reg), "loading_done": done}


@app.get("/models", tags=["service"])
def models():
    out = []
    for key, m in app.state.registry.items():
        info = {"key": key, "name": m.name, "available": m.available, "state": m.state, "reason": m.reason or None, "is_default": key == app.state.default}
        p = RESULTS_DIR / f"{key}_metrics.json"
        if p.exists():
            r = json.loads(p.read_text(encoding="utf-8"))
            info.update(profile=r.get("profile", "full"), test_macro_f1=round(r["test"]["f1_macro"], 4), val_macro_f1=round(r["val"]["f1_macro"], 4), deviation=r.get("deviation"))
        out.append(info)
    return {"models": out, "loading_done": app.state.loading_done.is_set()}


@app.get("/results", tags=["service"])
def results():
    """The final comparison table (results/comparison_table.csv, written by Part B of notebook 06). Models that were not run are marked NOT RUN YET."""
    if not COMPARISON_CSV.exists():
        return {"rows": [], "note": "results/comparison_table.csv does not exist yet - run notebook 00 and Part B of notebook 06."}
    rows = []
    with COMPARISON_CSV.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            row = {}
            for k, v in r.items():
                if v in ("", None):
                    row[k] = None
                else:
                    try:
                        row[k] = float(v)
                    except ValueError:
                        row[k] = v
            rows.append(row)
    return {"rows": rows}


@app.post("/predict", response_model=PredictResponse, tags=["prediction"])
def predict(req: PredictRequest):
    m = _check_model(req.model or app.state.default)
    cleaned = _prepare_or_422(req.text)
    return PredictResponse(**_run(m, cleaned), processed_text=cleaned)


@app.post("/compare", tags=["prediction"])
def compare(req: CompareRequest):
    """Run the SAME review through several models and compare them side by side (label, confidence, latency) plus the majority and soft vote."""
    reg = app.state.registry
    keys = req.models or [k for k, m in reg.items() if m.available]
    for k in keys:
        if k not in MODEL_NAMES:
            raise HTTPException(status_code=400, detail=f"Unknown model '{k}'. Valid models: {list(MODEL_NAMES)}")
    cleaned = _prepare_or_422(req.text)
    rows, errors = [], []
    for k in keys:
        m = reg.get(k)
        if m is None or not m.available:
            errors.append({"model": k, "name": MODEL_NAMES[k], "detail": (m.reason if m else "not loaded")})
            continue
        try:
            rows.append(_run(m, cleaned))
        except Exception as err:                        # one failing model must not break the whole comparison
            errors.append({"model": k, "name": m.name, "detail": f"prediction failed: {err!r}"[:300]})
    if not rows:
        raise HTTPException(status_code=503, detail="No model is available yet (they may still be loading). " + "; ".join(e["detail"] for e in errors[:3]))
    votes = {"negative": sum(r["label"] == "negative" for r in rows), "positive": sum(r["label"] == "positive" for r in rows)}
    mean_pos = sum(r["probabilities"]["positive"] for r in rows) / len(rows)
    return {"processed_text": cleaned, "results": rows, "unavailable": errors, "votes": votes,
            "majority": "tie" if votes["negative"] == votes["positive"] else max(votes, key=votes.get),
            "unanimous": 0 in votes.values(), "soft_vote": {"label": "positive" if mean_pos >= 0.5 else "negative", "mean_positive": round(mean_pos, 4)}}


@app.get("/", include_in_schema=False)
def ui():
    if FRONTEND.exists():
        return FileResponse(FRONTEND)
    return JSONResponse({"message": "Arabic Sentiment API is running. Open /docs for the Swagger UI."})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app" if __package__ in (None, "") else "api.app:app", host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
