# Arabic Sentiment API (bonus: FastAPI backend)

Serves the models compared in the project. Models are loaded **once at start-up**; the model is chosen with the `model` field.

## Start
From the **repository root**:
```bash
pip install -r requirements.txt
python run_app.py            # easiest: free port + opens the browser
# or the manual way:
python -m uvicorn api.app:app
```
**The server starts listening immediately and loads the models in the background** (the page shows "loading models (n/7 ready)"). Before, a long start-up made the browser say "cannot connect".
- Front end (with *Live mode*): http://127.0.0.1:8000/
- Swagger UI: http://127.0.0.1:8000/docs

The TF-IDF baseline works immediately (`models/tfidf_logreg/tfidf_logreg.joblib` is in the repository; if it cannot be loaded it is re-trained from `data/processed/` in about a minute). Each fine-tuned Transformer appears as soon as its folder `models/<key>/` exists (created by notebooks 01–06; keys: `arabert_v2`, `marbert_v2`, `camelbert_da`, `xlm_roberta_base`, `mbert`, `distilmbert`). Loading all six needs a few GB of RAM; to load only some: `ASA_LOAD_MODELS=tfidf_logreg,marbert_v2` (environment variable). `ASA_MODELS_DIR` points to another models folder.

## Endpoints
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | status, uptime, default model, models available |
| GET | `/results` | the final comparison table (`results/comparison_table.csv`); models not run yet are `NOT RUN YET` |
| POST | `/compare` | `{"text": "...", "models": [optional list]}` → the same review through **every available model** side by side + votes, majority and average probability; a missing model is listed under `unavailable` instead of failing |
| GET | `/models` | all models, whether each is available (and why not), profile and test macro F1 from the result files |
| POST | `/predict` | `{"text": "...", "model": "marbert_v2"}` → label, confidence, both probabilities, the cleaned text given to the model, latency |
| GET | `/` | the demo page |

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"text": "الفندق نظيف جدا والموظفين ودودين", "model": "tfidf_logreg"}'
```
Example answer: `{"model":"tfidf_logreg","model_name":"TF-IDF + Logistic Regression (baseline)","label":"positive","confidence":0.99,"probabilities":{"negative":0.01,"positive":0.99},"processed_text":"...","latency_ms":13.4}`

## Validation and errors (clear JSON messages)
| Situation | Answer |
|---|---|
| empty / blank text, text longer than 2,000 characters, missing field | **422** with the reason |
| only a leaked score label («ممتاز.») — nothing left to classify | **422** |
| unknown model name | **400** listing the valid names |
| model known but not available (not trained yet, missing library) | **503** with the reason |

## Same preparation as in training
`api/preprocess.py` contains the exact functions of notebook 00: the leaked Booking score-label opening is removed first, then the conservative cleaning. A Transformer is given the same preparation that its notebook used (`asa_meta.json` in its folder; AraBERT uses the `arabert` preprocessor).

## Tests
```bash
python api/test_api.py        # TestClient + a real uvicorn server; checks validation, model choice, "loaded once", UI and Swagger
```
Set `ASA_TEST_TINY_MODEL=<folder of a saved Transformer>` to also test the Transformer code path.
