# Team workflow (5 students, one GitHub repository)

The course requires **every member to contribute with their own commits** and a clean history. This file explains how to work so that this is true and visible. **Never fake commits or contributions** — the individual discussion checks them.

## 1. Who owns what (edit if your team decided differently)
| Member | Owns notebook(s) | Cross-cutting role |
|---|---|---|
| 1 | `00_Data_Preprocessing_EDA_Baseline` | data acquisition & preprocessing; `docs/dataset_reference.md`, `data/README.md` |
| 2 | `01_AraBERT_v2` | GitHub repository management (structure, `.gitignore`, reviews of pull requests) |
| 3 | `02_MARBERT_v2` | documentation (`README.md`, `docs/project_report.md`) |
| 4 | `03_CAMeLBERT_DA` | explainability review (LIME charts of all models); bonus features (`api/`, `frontend/`, notebook `06`) |
| 5 | `04_XLM_RoBERTa`, `05_Multilingual_BERT` (+ Part B) | evaluation & visualisation (final comparison) |

Each member must be able to explain **their own notebook cell by cell** and the team-level questions in `docs/VIVA_QA.md`.

## 2. Setting up the repository (member 2)
```bash
git init && git add . && git commit -m "chore: initial project structure"
git branch -M main
git remote add origin https://github.com/<OWNER>/Arabic-Sentiment-Analysis.git
git push -u origin main
```
Add the other four members as collaborators. Do **not** commit `data/raw/`, model weights or `results/_smoke/` (they are in `.gitignore`).

## 3. One branch per notebook
```bash
git checkout -b feat/arabert-notebook        # member 2; similar names for the others
# ... run the notebook on Colab, save the executed notebook ...
git add notebooks/01_AraBERT_v2.ipynb results/evaluation_metrics/arabert_v2_* results/confusion_matrices/arabert_v2_* results/visualizations/arabert_v2_*
git commit -m "feat(arabert): add executed notebook and results"
git push -u origin feat/arabert-notebook     # then open a pull request; another member reviews and merges
```
Rules: **nobody edits the same `.ipynb` at the same time** (the files are JSON and merge badly); commit your own results files; one logical change per commit.

### Commit message convention
`feat(<area>): ...` new work · `fix(<area>): ...` bug fix · `docs: ...` documentation · `results(<model>): ...` result files · `chore: ...` housekeeping. Examples: `feat(eda): add leakage analysis`, `results(marbert): add metrics and LIME charts`, `docs: fill team roles`.

## 3b. One profile for everybody
All six model notebooks must be run with the **same profile** (`full` on a GPU — the main result — or `cpu_lite` for computers without a GPU). The notebooks choose it automatically (`PROFILE = "auto"`), so agree *before* running: if only some members have a GPU, either everybody uses `cpu_lite` (set `PROFILE = "cpu_lite"` explicitly on the GPU machines too), or the GPU members run all six on Colab. Part B warns and refuses to compare mixed profiles. Never use `smoke` for anything but a code check.

## 4. Running a model notebook on Colab (each owner)
1. Open the notebook from GitHub in Colab (link pattern in the README, section 8.2); **Runtime → T4 GPU**.
2. Set `GITHUB_REPO_URL` in the *Project folders* cell. Notebook 01 also needs `!apt-get -qq install -y default-jre` first.
3. Keep `PROFILE = "auto"` (never `smoke`); **Run all**; if the GPU runs out of memory use `batch_size = 8` and `grad_accum_steps = 2` and write that in your discussion.
4. Complete every `TO COMPLETE AFTER RUNNING` cell in your own words (error analysis, LIME interpretation, discussion). Delete the "NOT RUN YET" status note at the top.
5. *File → Save a copy in GitHub* (outputs visible), download the results ZIP, copy its files into `results/`, commit and push.
6. Upload `models/<key>/` to Drive/Hugging Face and add the link to `models/MODEL_LINKS.md`.

## 5. Final integration (member 5, then everybody)
1. Merge all result files into `main`.
2. Run Part B at the end of notebook 06 (it reads `results/evaluation_metrics/*_metrics.json`), complete its discussion cell, commit `results/comparison_table.*` and `results/visualizations/comparison_*.png`.
3. Member 3 updates the README (the results table is filled by Part B), `docs/project_report.md` and the team table.
4. Fill `models/best_model/` with the model that has the highest **validation** macro F1.
5. Everybody re-reads `docs/VIVA_QA.md`.

## 6. Checklist before submission
- [ ] All six notebooks are executed with visible outputs (no script-style notebooks).
- [ ] Every member has commits under their own account.
- [ ] README: team table, dataset variant, results table with **real** numbers only.
- [ ] No weights or raw data in Git; links in `models/MODEL_LINKS.md`.
- [ ] Cover sheet (typed Arabic names and IDs) attached.
