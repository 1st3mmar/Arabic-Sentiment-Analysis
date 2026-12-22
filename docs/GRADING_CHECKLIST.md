# Grading checklist (DSC 311 cover sheet) — what is done in the code and what only the team can do

| Cover-sheet item | Pts | In the repository | Still to do by the team |
|---|---|---|---|
| Model development and pipeline | 7 | Notebook 00 (EDA, preprocessing, baseline — **already executed**); notebooks 01–06 = **6 models, one notebook each** (AraBERT v2, MARBERT v2, CAMeLBERT-DA, XLM-R, mBERT, DistilmBERT) with LR search, fine-tuning, early stopping | Run 01–06 on Colab (T4) with the **same profile**, save each notebook **with outputs** |
| Evaluation and comparison | 5 | Metrics, confusion matrices, error analysis in every notebook; **Part B at the end of notebook 06** = comparison table of all 6 + baseline, charts, McNemar test; also visible in the web page (*Results table*) and `GET /results` | Run Part B last; write the discussion cell |
| Explainability | 1 | LIME in every model notebook | Run it; fill the "TO COMPLETE" cells |
| GitHub repository | 2 | Structure `data/ notebooks/ models/ docs/ api/`, README, requirements | Each member commits **from their own account**; fill the team table in README section 12 |
| Individual discussion | 5 | `docs/VIVA_QA.md` (questions and answers) | Every member reads the part of their notebook |
| Real time (bonus) | 2 | Web page *Live mode* (prediction while typing, 250 ms debounce) in *One model* and *Compare all* | — |
| LoRA / Quantization (bonus) | 1 | `notebooks/07_BONUS_Quantization.ipynb` (int8 dynamic quantization: size, speed, accuracy) | Run it after 01–06 |
| FastAPI backend (bonus) | 1 | `api/app.py`: `/health`, `/models`, `/results`, `/predict`, `/compare`, Swagger `/docs`, validation, models loaded once | `python api/test_api.py` |
| Small front end (bonus) | 1 | `frontend/index.html` (one model / compare all / results) | — |

**No number in this repository was invented:** the six Transformer rows say `NOT RUN YET` until your own Colab runs fill them.
Start the demo with `python run_app.py`.
