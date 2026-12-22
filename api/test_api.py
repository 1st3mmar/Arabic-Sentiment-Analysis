"""Tests of the API. Run from the repository root:   python api/test_api.py     (or:  pytest api/test_api.py)

They use the real TF-IDF baseline (models/tfidf_logreg, or it is re-trained from data/processed on the first start) and, to test the
Transformer code path without downloading anything, a tiny dummy Transformer given in the environment variable ASA_TEST_TINY_MODEL (optional)."""
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TMP = Path(tempfile.mkdtemp(prefix="asa_api_test_"))
TINY = os.environ.get("ASA_TEST_TINY_MODEL")                         # folder of a tiny saved Transformer (optional)
(TMP / "models").mkdir()
if (ROOT / "models" / "tfidf_logreg").exists():
    shutil.copytree(ROOT / "models" / "tfidf_logreg", TMP / "models" / "tfidf_logreg")
if TINY:
    shutil.copytree(TINY, TMP / "models" / "mbert")
    (TMP / "models" / "mbert" / "asa_meta.json").write_text('{"key": "mbert", "hf_id": "tiny", "max_length": 64, "preprocessing": "none"}')
os.environ["ASA_MODELS_DIR"] = str(TMP / "models")
os.environ["ASA_LOAD_SYNC"] = "1"                                    # TestClient: wait until every model is loaded

from fastapi.testclient import TestClient                            # noqa: E402
from api.app import app                                              # noqa: E402

POS = "الفندق نظيف جدا والموظفين ودودين والموقع ممتاز. الفطور كان رائع."
NEG = "الغرفة قذرة والخدمة سيئة جدا ولا انصح به ابدا."


def test_all():
    with TestClient(app) as client:                                  # the context manager runs the start-up (models are loaded once)
        # --- service endpoints ---
        h = client.get("/health").json()
        assert h["status"] == "ok" and "tfidf_logreg" in h["models_available"], h
        models = {m["key"]: m for m in client.get("/models").json()["models"]}
        assert models["tfidf_logreg"]["available"] and "arabert_v2" in models
        assert not models["arabert_v2"]["available"] and models["arabert_v2"]["reason"]
        reg_before = {k: id(v) for k, v in app.state.registry.items()}

        # --- predictions with the baseline: real sentiment, and the leaked label phrase is ignored ---
        r = client.post("/predict", json={"text": POS, "model": "tfidf_logreg"}); assert r.status_code == 200, r.text
        assert r.json()["label"] == "positive" and abs(sum(r.json()["probabilities"].values()) - 1) < 1e-3
        r = client.post("/predict", json={"text": NEG, "model": "tfidf_logreg"}); assert r.status_code == 200 and r.json()["label"] == "negative", r.text
        r = client.post("/predict", json={"text": "ضعيف جداً. " + POS, "model": "tfidf_logreg"}).json()
        assert r["label"] == "positive" and "ضعيف" not in r["processed_text"].split(".")[0], r            # the leaked score label is removed
        d = client.post("/predict", json={"text": POS}).json(); assert d["model"] == app.state.default       # default model when none is given

        # --- Transformer code path (only if a tiny test model was supplied) ---
        if TINY:
            assert models["mbert"]["available"]
            t = client.post("/predict", json={"text": POS, "model": "mbert"}); assert t.status_code == 200, t.text
            assert t.json()["label"] in ("negative", "positive") and abs(sum(t.json()["probabilities"].values()) - 1) < 1e-3

        # --- validation and clear errors ---
        assert client.post("/predict", json={"text": ""}).status_code == 422
        assert client.post("/predict", json={"text": "   "}).status_code == 422
        assert client.post("/predict", json={"text": "ا" * 2001}).status_code == 422
        assert client.post("/predict", json={}).status_code == 422
        e = client.post("/predict", json={"text": POS, "model": "gpt-9"}); assert e.status_code == 400 and "Valid models" in e.json()["detail"]
        e = client.post("/predict", json={"text": POS, "model": "arabert_v2"}); assert e.status_code == 503 and "not available" in e.json()["detail"]
        e = client.post("/predict", json={"text": "ممتاز."}); assert e.status_code == 422                     # only the leaked label: nothing left to classify

        # --- comparison of all models + results table ---
        c = client.post("/compare", json={"text": POS}); assert c.status_code == 200, c.text
        cj = c.json(); assert len(cj["results"]) >= 1 and cj["majority"] in ("positive", "negative", "tie") and "soft_vote" in cj and cj["unavailable"] == []
        assert client.post("/compare", json={"text": POS, "models": ["gpt-9"]}).status_code == 400
        assert client.post("/compare", json={"text": ""}).status_code == 422
        cu = client.post("/compare", json={"text": POS, "models": ["tfidf_logreg", "arabert_v2"]}).json()
        assert len(cu["results"]) == 1 and cu["unavailable"][0]["model"] == "arabert_v2"          # a missing model is reported, it does not break the comparison
        assert "distilmbert" in models and len(models) == 7
        assert isinstance(client.get("/results").json()["rows"], list) and client.get("/health").json()["loading_done"] is True

        # --- UI, Swagger, and "models are loaded once" ---
        assert "Arabic Sentiment" in client.get("/").text
        assert client.get("/docs").status_code == 200 and {"/predict", "/compare"} <= set(client.get("/openapi.json").json()["paths"])
        assert reg_before == {k: id(v) for k, v in app.state.registry.items()}, "models were reloaded during requests!"
    print("API tests passed (TestClient)")


def test_live_server():
    """Start the real server with the same command as in the README and call it over HTTP."""
    import subprocess
    import httpx
    port = 8765
    env = dict(os.environ, ASA_MODELS_DIR=str(TMP / "models"))
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.app:app", "--port", str(port)], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        for _ in range(60):
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                    break
            except Exception:
                time.sleep(1)
        else:
            raise AssertionError("server did not start")
        r = httpx.post(f"http://127.0.0.1:{port}/predict", json={"text": POS, "model": "tfidf_logreg"}, timeout=10)
        assert r.status_code == 200 and r.json()["label"] == "positive", r.text
        r2 = httpx.post(f"http://127.0.0.1:{port}/compare", json={"text": POS}, timeout=10); assert r2.status_code == 200, r2.text
        print("live server test passed:", r.json()["label"], r.json()["confidence"], f"({r.json()['latency_ms']} ms)")
    finally:
        proc.terminate(); proc.wait(timeout=10)


if __name__ == "__main__":
    try:
        test_all()
        test_live_server()
        print("ALL API TESTS PASSED")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
