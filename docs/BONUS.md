# Bonus features (course bonus: capped at 5 points)

| Course bonus | Pts | Our implementation | How to check it |
|---|---|---|---|
| **FastAPI backend** — local service, model loaded once, health + prediction endpoints, model selection, input validation, Swagger | 1 | `api/app.py` (+ `api/preprocess.py`, `api/README.md`) | `python -m uvicorn api.app:app` then open `/docs`; `python api/test_api.py` |
| **Small front end** | 1 | `frontend/index.html`: one self-contained page (no internet needed), model drop-down, example buttons, probability bar, latency | run `python run_app.py` (or open `http://127.0.0.1:8000/`); tabs: *One model*, *Compare all models*, *Results table* |
| **Real-time** — live client that shows predictions while the user types | 2 | the same page, tick **Live mode**: every pause of 250 ms in typing sends the text to `/predict` (late answers are ignored) | tick *Live mode* and type |
| **LoRA / Quantization** — report the change in size, speed and accuracy | 1 | `notebooks/07_BONUS_Quantization.ipynb`: dynamic int8 quantization of the best Transformer, fp32 vs int8 on the same test reviews | run after notebooks 01–06 |

## What was tested here, and what was not
- **Tested:** the API with the real TF-IDF baseline (real predictions, validation errors, model selection, "models loaded once", UI, Swagger) and with a tiny dummy Transformer through the Transformer code path; a real `uvicorn` server was started and called over HTTP; the baseline re-training fallback; notebook 07 end to end on a tiny dummy model.
- **Not run:** anything that needs real pre-trained weights — the Transformers in the API and notebook 07 on a real model — because the weights could not be downloaded in the build environment. Their numbers must come from your own run.

## Design notes (useful for the discussion)
- Models are loaded in a start-up hook (`lifespan`), stored in `app.state.registry` and never reloaded per request.
- The same preparation as in training is applied (leaked score label removed, conservative cleaning) so the service behaves like the evaluated models. A user who pastes a review that starts with «ممتاز.» gets the prediction from the text, not from the label.
- Unavailable models are reported clearly (`503`) instead of crashing the service.
- The default model is the best Transformer by *validation* macro F1 once `models/best_model/model_info.json` is filled; otherwise the baseline.
- Dynamic quantization converts `Linear` layers to int8 and runs on the CPU; the embedding matrix stays fp32, so models with a huge vocabulary shrink less. LoRA was not implemented (the bonus cap is already covered).
