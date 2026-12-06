# Arabic Sentiment Analysis Using Pretrained Transformer Models

**DSC 311 — Basic of AI Programming Skills · Fall 2026 · NLP track · project idea #8 (Arabic Sentiment Analysis)**
Classify real Arabic hotel reviews (HARD dataset) as **positive** or **negative**, compare **five fine-tuned Transformer models** with a **TF-IDF + Logistic Regression baseline**, analyse the errors and explain predictions with **LIME**.

---

## 0. Project status — read this first (what was really executed)

| Part | Status | What it means |
|---|---|---|
| Dataset download, EDA, cleaning, de-duplication, split | **Executed on the real data** | Notebook `00` was run top to bottom (single-core CPU, ~12 min). All numbers in this README for these parts come from its outputs. |
| TF-IDF + Logistic Regression baseline, leakage audit | **Executed on the real data** | Real results in `results/evaluation_metrics/`. |
| Notebooks `01`–`05` (the five Transformers) | **Written and tested, NOT RUN YET** | The code was checked cell by cell on a tiny dummy model (training loop, early stopping, checkpoint reload, test evaluation, timing, error analysis, LIME, saving, comparison). **The real fine-tuning needs a GPU and has not been run**, so there are **no Transformer results in this repository yet** and the table in section 6 shows `NOT RUN YET`. |
| Final comparison (Part B at the end of notebook `05`) | **Written and tested on synthetic files, NOT RUN YET on real results** | It fills the table in section 6 automatically as soon as the model notebooks have produced their result files. |
| AraBERT v2 preprocessing (Farasa) | **Not testable in the build environment** | Needs Java and downloads Farasa files; see notebook `01`. |
| Tested environments | Checked | Notebook 00 was executed in full on **pandas 3 with PyArrow** (Python 3.12) — the setup that exposed a bug in an earlier version, now fixed — and its data pipeline was re-run on **pandas 2.3** (Colab-style), producing byte-identical processed files. Notebooks 01–05 were smoke-tested in both. |
| Bonus features (FastAPI, front end, LoRA, real-time) | Not attempted | No `api/` folder. |

> **Rule of this repository:** no number is written by hand. Everything in the results tables is produced by code from files in `results/`. Anything that has not been run says `NOT RUN YET`.

---

## 1. Problem statement
Hotel guests write reviews in Modern Standard Arabic and in many dialects. We want a model that reads a review and decides whether the guest was **satisfied (positive)** or **not (negative)**. Labels come from the star rating: ratings 1–2 → negative, 4–5 → positive.

## 2. Objectives
1. Build a reproducible pipeline: data → cleaning → one fixed train/validation/test split → models → evaluation.
2. Compare **five pretrained Transformers** (AraBERT v2, MARBERT v2, CAMeLBERT-DA, XLM-RoBERTa base, multilingual BERT) fairly, against a strong classical baseline.
3. Report accuracy, precision, recall, **macro F1** (primary), confusion matrices, parameters, model size, training time and inference time, and discuss the trade-offs.
4. Analyse errors and **explain predictions** (LIME).
5. Detect and handle **data-quality problems** — in particular the label leakage described in section 4.

## 3. Dataset
**HARD — Hotel Arabic-Reviews Dataset** (Booking.com reviews), balanced version, official file `data/balanced-reviews.zip` of https://github.com/elnagara/HARD-Arabic-Dataset .

| Fact (measured by notebook 00) | Value |
|---|---|
| Reviews in the file | **105,698** (52,849 negative + 52,849 positive; ratings 1: 14,382 · 2: 38,467 · 4: 26,450 · 5: 26,399) |
| Columns | `no, Hotel name, rating, user type, room type, nights, review` (the dataset's own README is outdated: its file names, 93,700 reviews and column list do not match the current file) |
| Encoding | UTF-16, tab-separated (load with `quoting=csv.QUOTE_NONE`) |
| Words per review | mean 24.0 · median 16 · 95th percentile 67 · 99th percentile 120 |
| After de-duplication | **102,907** reviews (51,726 negative, 51,181 positive) |
| Split (stratified, `random_state=42`) | train **82,325** · validation **10,291** · test **10,291** |

Only the review **text** is a model input. Rating, hotel, user type, room type and nights are never used as features.

**Citation:** Elnagar A., Khalifa Y.S., Einea A. (2018) *Hotel Arabic-Reviews Dataset Construction for Sentiment Analysis Applications.* In: Shaalan K., Hassanien A., Tolba F. (eds) *Intelligent Natural Language Processing: Trends and Applications.* Studies in Computational Intelligence, vol 740, pp. 35–52. Springer. https://doi.org/10.1007/978-3-319-67056-0_3

## 4. Key finding: the review text contains the label (data leakage)
Every review starts either with a headline typed by the guest (in “quotes”, 58.67 %) or with **one of eight fixed score labels** (41.33 %, 43,685 reviews) — most likely the automatic headline Booking.com shows when a guest writes none. **Each label always has exactly one rating**, so the text already contains the answer:

| Opening phrase | Rating | Reviews | | Opening phrase | Rating | Reviews |
|---|---|---|---|---|---|---|
| استثنائي | 5 | 7,294 | | جيد | 4 | 7,464 |
| ممتاز | 5 | 2,775 | | مخيب للأمل | 2 | 9,521 |
| رائع | 4 | 2,551 | | ضعيف | 2 | 6,360 |
| جيد جداً | 4 | 2,552 | | ضعيف جداً | 1 | 5,168 |

A rule that reads **only this first phrase** reaches **71.4 % accuracy** with no understanding of Arabic. We therefore use a **leak-free primary protocol**: the phrase is removed before any other cleaning, for the baseline and for all five Transformers. A **leakage audit** with the identical baseline shows the size of the effect:

| Text given to the baseline | Validation macro F1 | Test macro F1 | Accuracy on test reviews that had the phrase |
|---|---|---|---|
| **with** the phrase (as distributed) | 0.9541 | 0.9529 | 99.5 % |
| **without** it (our primary protocol) | 0.8956 | **0.8897** | 83.6 % |

Removing the leak lowers the baseline by **6.3 points**; reviews with a guest headline are unaffected (92.5 % vs 92.6 %). Details: notebook `00`, sections 8 and 16.

![Leaked phrases](results/visualizations/eda_leakage_label_phrases.png)

## 5. Methodology

### 5.1 Preprocessing (conservative; notebook 00)
Remove the leaked phrase → Unicode NFKC → decode HTML entities, remove tags/URLs/e-mails → remove diacritics and tatweel → shorten letter elongation to ≤ 2 → collapse whitespace.
**Kept on purpose:** punctuation (the full stop separates the *liked* from the *disliked* comment: «كل شي. لا شي» is positive, «لا شي. كل شي» is negative), negation words, digits, Latin text, emojis.
**Not done:** stop-word removal, stemming, lemmatisation, and Alef/Yaa/Teh-Marbuta unification for Transformers (they were pre-trained on un-normalised text; unification is tested only for the baseline). Unit tests in the notebook prove these properties. Both `review_raw` and the cleaned text are stored for inspection.
**De-duplication (before the split):** drop empty keys (25), drop all copies of texts that occur with *both* labels (1,516 rows), keep one copy of the remaining duplicates (1,250 removed) → no review appears in two splits.

### 5.2 Baseline: TF-IDF + Logistic Regression
Staged search on the **validation** set (word 1/2/3-grams, punctuation tokens, extra Arabic normalisation, character n-grams, `min_df`, `C`). Chosen: word 1–3-grams + punctuation tokens + character 2–5-grams + extra Arabic normalisation, `min_df=2`, `C=1`.

| Stage-A feature set (C=3) | Val macro F1 |
|---|---|
| word 1-grams | 0.8674 |
| word 1–2-grams | 0.8760 |
| word 1–3-grams | 0.8752 |
| 1–2-grams + punctuation tokens | 0.8811 |
| 1–3-grams + punctuation tokens | 0.8840 |
| … + extra Arabic normalisation | 0.8863 |
| … + character n-grams | 0.8939 |
| … + character n-grams + normalisation | **0.8955** |

Keeping punctuation as tokens and adding character n-grams are the two clear gains; Arabic spelling normalisation helps a little.

### 5.3 The five Transformers (one notebook each)
| # | Notebook | Hugging Face checkpoint | Input text |
|---|---|---|---|
| 1 | `01_AraBERT_v2.ipynb` | `aubmindlab/bert-base-arabertv2` | Farasa-segmented via `arabert` (required by this checkpoint; needs Java) |
| 2 | `02_MARBERT_v2.ipynb` | `UBC-NLP/MARBERTv2` | cleaned text |
| 3 | `03_CAMeLBERT_DA.ipynb` | `CAMeL-Lab/bert-base-arabic-camelbert-da` | cleaned text (diacritics/kashida already removed, as in its pre-training) |
| 4 | `04_XLM_RoBERTa.ipynb` | `FacebookAI/xlm-roberta-base` | cleaned text |
| 5 | `05_Multilingual_BERT.ipynb` | `google-bert/bert-base-multilingual-cased` | cleaned text (cased) |

**Identical training budget for all five:** max length 128 · dynamic padding · AdamW (weight decay 0.01) · linear warm-up (10 %) and decay · batch 16 · ≤ 3 epochs · early stopping on **validation macro F1** (patience 1) · fp16 mixed precision · gradient clipping 1.0 · seed 42 · best checkpoint reloaded for testing.
**Hyper-parameter tuning (same for all):** learning rate ∈ {1e-5, 2e-5, 3e-5}, 1 epoch each on the same fixed 20 % sample of the training set, chosen by validation macro F1.
All notebooks load the **same** split files and verify their SHA-256 fingerprints (`data/processed/split_manifest.json`) before doing anything.

### 5.4 Evaluation
Accuracy, macro precision, macro recall, **macro F1 (primary)**, per-class scores, confusion matrix, bootstrap 95 % confidence interval of the macro F1, parameters, size on disk, training time, throughput and single-review latency (200 fixed test reviews, batch 1). The test set is used **once** per model; all choices use the validation set. Part B adds McNemar's exact test between the two best models.

### 5.5 Explainability and error analysis
Every model notebook explains six real test reviews with LIME (correct positive and negative, the most confident false positive and false negative, two mixed liked/disliked reviews) with Arabic-safe charts, and analyses errors by rating, length and headline type.

## 6. Results

### 6.1 Final comparison table
Produced by Part B of notebook `05` from `results/evaluation_metrics/*_metrics.json`. **Models not run yet are marked `NOT RUN YET`** — nothing is estimated.

<!-- RESULTS_TABLE_START -->

| Model | Accuracy | Precision (macro) | Recall (macro) | Macro F1 (95% CI) | Parameters | Size (MB) | Training time | Latency median (ms) | Throughput (rev/s) | Device |
|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LogReg (baseline) | 0.8897 | 0.8897 | 0.8897 | 0.8897 (0.8833-0.8954) | 0.5 M | 9.3 | 0.8 min | 1.46 | 3,402 | CPU (x86_64, 1 core(s)) |
| AraBERT v2 | NOT RUN YET | - | - | - | - | - | - | - | - | - |
| MARBERT v2 | NOT RUN YET | - | - | - | - | - | - | - | - | - |
| CAMeLBERT-DA | NOT RUN YET | - | - | - | - | - | - | - | - | - |
| XLM-RoBERTa base | NOT RUN YET | - | - | - | - | - | - | - | - | - |
| Multilingual BERT | NOT RUN YET | - | - | - | - | - | - | - | - | - |

<!-- RESULTS_TABLE_END -->

### 6.2 Baseline results (real, test set)
| Metric | Value |
|---|---|
| Macro F1 (= accuracy; classes are balanced) | **0.8897** (95 % CI 0.8833 – 0.8954) |
| Validation macro F1 | 0.8956 |
| Per class F1 (negative / positive) | 0.8902 / 0.8892 |
| Confusion matrix (rows = true neg/pos) | [[4601, 572], [563, 4555]] |
| Parameters / size / training time | 484,457 / 9.35 MB / 45 s (1 CPU core) |
| Throughput / latency | 3,402 reviews/s · median 1.46 ms, p95 2.30 ms (1 CPU core) |

![Baseline confusion matrix](results/confusion_matrices/tfidf_logreg_confusion_matrix.png)

**What the baseline's errors show** (notebook 00, section 15.3): 1,135 errors (572 false positives, 563 false negatives); error rate by rating — **1: 8.3 % · 2: 12.1 % · 4: 17.6 % · 5: 4.1 %** (borderline ratings are hardest); short reviews are hardest (1–5 words: 16.1 %, 41+ words: 8.6 %); several of the most confident "errors" are **label noise** (e.g. «فندق رائع جدآ» has rating 1).

![Leak-free words](results/visualizations/eda_top_words_logodds_leakfree.png)

### 6.3 Charts of the final comparison
After the model notebooks have been run, Part B writes `results/visualizations/comparison_*.png` (macro F1 with confidence intervals, accuracy, training time, latency, model size, confusion matrices of all models, F1-vs-latency trade-off). **They do not exist yet** because no Transformer has been run.

### 6.4 Explainability examples
The LIME charts are written to `results/visualizations/<model key>_lime_*.png` by each model notebook. **Not generated yet** (notebooks 01–05 not run).

## 7. Repository structure
```
Arabic-Sentiment-Analysis/
├── data/
│   ├── raw/                      (git-ignored; notebook 00 downloads the official ZIP here)
│   ├── processed/                train / validation / test (.csv.gz), id lists, split_manifest.json
│   └── README.md                 download instructions, columns, citation
├── notebooks/
│   ├── 00_Data_Preprocessing_EDA_Baseline.ipynb   (executed)
│   ├── 01_AraBERT_v2.ipynb          02_MARBERT_v2.ipynb          03_CAMeLBERT_DA.ipynb
│   └── 04_XLM_RoBERTa.ipynb         05_Multilingual_BERT.ipynb   (05 also contains Part B)
├── models/                       weights are git-ignored; best_model/ holds the model card and download info
├── results/
│   ├── comparison_table.csv / .md
│   ├── evaluation_metrics/       *_metrics.json, *_test_predictions.csv, grid, leakage audit
│   ├── confusion_matrices/
│   └── visualizations/
├── docs/                         project_report.md · dataset_reference.md · TEAM_WORKFLOW.md · VIVA_QA.md
├── requirements.txt · README.md · .gitignore
```

## 8. Setup and how to run

### 8.1 Run order
`00` → `01`, `02`, `03`, `04`, `05` (these five are independent of each other; each needs only the files created by `00`) → **Part B at the end of `05`, last**, after the results of 01–04 are in `results/`.
Notebook `00` is already executed here; run it again yourselves before the discussion (it is deterministic: you should obtain the same numbers).

### 8.2 Google Colab (recommended for notebooks 01–05)
1. Create a GitHub repository named `Arabic-Sentiment-Analysis` and push this folder to it.
2. Open a notebook in Colab: `https://colab.research.google.com/github/<OWNER>/Arabic-Sentiment-Analysis/blob/main/notebooks/02_MARBERT_v2.ipynb` (replace `<OWNER>`).
3. **Runtime → Change runtime type → T4 GPU.**
4. In the notebook's *Project folders* cell set `GITHUB_REPO_URL` to your repository URL (the notebook clones it and reads `data/processed/`).
5. Notebook 01 only: run `!apt-get -qq install -y default-jre` once (Farasa needs Java).
6. **Runtime → Run all.** Do not use `SMOKE_TEST = True` for the real run.
7. When finished: *File → Save a copy in GitHub* (keeps the outputs visible), download the results ZIP the notebook created, put its `results/` files into the repository and commit them **from your own GitHub account**. Upload the model folder to Drive / Hugging Face and put the link in `models/MODEL_LINKS.md`.

### 8.3 Local installation
```bash
python -m venv .venv && source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks/
```
Notebook 00 needs roughly **3 GB of free RAM** (the baseline's character n-grams are the heavy part) and about 12 minutes on one CPU core; close other heavy programs. Real fine-tuning on a CPU is far too slow; use a GPU. `SMOKE_TEST = True` (2,000/500/500 reviews, 1 epoch) is only a functional check; its outputs go to `results/_smoke/` and must never be reported.

### 8.4 Reproducibility
Seed 42 everywhere; fixed split with SHA-256 manifest; versions printed in every notebook and stored in each result JSON; the dataset ZIP is verified by SHA-256. Timings depend on the hardware (stored in the JSON); do not compare timings measured on different GPUs.

## 9. Saved models
Weights are not in Git (too large). `models/MODEL_LINKS.md` lists where each model is stored, `models/best_model/` holds the model card of the model with the highest **validation** macro F1 (**not selected yet**). The baseline is re-created by notebook 00 in about a minute.

## 10. Limitations
- **No Transformer result exists yet**; conclusions about them must wait for real runs.
- One random seed per model and three learning rates only; differences below the confidence interval are not meaningful (Part B tests this).
- Star ratings are a noisy proxy for sentiment (positive text with rating 2, negative text with rating 4 exist).
- Reviews of the same hotel or guest can fall into different splits (the data has no guest id); near-duplicates («لاشي» vs «لا شي») are not merged.
- Removing the score-label phrase makes our numbers lower than, and not directly comparable with, results computed on the text as distributed.
- Hotel reviews only; dialect coverage is whatever the dataset contains.
- AraBERT v2 preprocessing (Farasa) could not be tested in the build environment.

## 11. Team and dataset variant
**Dataset variant (recorded as required by the course):** HARD *balanced*, **leak-free protocol** (8 score-label openings removed), conflict-aware de-duplication, stratified 80/10/10 split with seed 42, plus the leakage audit. Extra differentiators chosen by the team: _fill in or write "none"_.
**Models:** the five in section 5.3.

| Member | Name (Arabic) | ID | GitHub user | Notebook(s) | Role |
|---|---|---|---|---|---|
| 1 | _fill in_ | _fill in_ | _fill in_ | 00 Data + EDA + Baseline | data acquisition & preprocessing, `docs/dataset_reference.md` |
| 2 | _fill in_ | _fill in_ | _fill in_ | 01 AraBERT v2 | GitHub repository management |
| 3 | _fill in_ | _fill in_ | _fill in_ | 02 MARBERT v2 | documentation (README, report) |
| 4 | _fill in_ | _fill in_ | _fill in_ | 03 CAMeLBERT-DA | explainability review, bonus features |
| 5 | _fill in_ | _fill in_ | _fill in_ | 04 XLM-R and 05 mBERT (+ Part B) | evaluation & visualisation |

## 12. References
- Elnagar, A., Khalifa, Y. S., & Einea, A. (2018). Hotel Arabic-Reviews Dataset Construction for Sentiment Analysis Applications. *Studies in Computational Intelligence* 740, 35–52. Springer.
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL-HLT 2019*, 4171–4186.
- Antoun, W., Baly, F., & Hajj, H. (2020). AraBERT: Transformer-based Model for Arabic Language Understanding. *OSACT4 @ LREC 2020*, 9–15.
- Abdul-Mageed, M., Elmadany, A., & Nagoudi, E. M. B. (2021). ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic. *ACL-IJCNLP 2021*, 7088–7105.
- Inoue, G., Alhafni, B., Baimukan, N., Bouamor, H., & Habash, N. (2021). The Interplay of Variant, Size, and Task Type in Arabic Pre-trained Language Models. *WANLP 2021* (arXiv:2103.06678).
- Conneau, A., et al. (2020). Unsupervised Cross-lingual Representation Learning at Scale. *ACL 2020*, 8440–8451.
- Abdelali, A., Darwish, K., Durrani, N., & Mubarak, H. (2016). Farasa: A Fast and Furious Segmenter for Arabic. *NAACL-HLT 2016 Demonstrations*, 11–16.
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. *KDD 2016*, 1135–1144.
- Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization. *ICLR 2019*.
- Wolf, T., et al. (2020). Transformers: State-of-the-Art Natural Language Processing. *EMNLP 2020 (System Demonstrations)*, 38–45.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825–2830.
- Micikevicius, P., et al. (2018). Mixed Precision Training. *ICLR 2018*.
- Pires, T., Schlinger, E., & Garrette, D. (2019). How Multilingual is Multilingual BERT? *ACL 2019*, 4996–5001.

_Bibliographic details were written from memory of the standard citations; verify page numbers before submission._
