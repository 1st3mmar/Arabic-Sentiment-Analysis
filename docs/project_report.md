# Arabic Sentiment Analysis Using Pretrained Transformer Models

**Course:** DSC 311 — Basic of AI Programming Skills, Fall 2026 · **Track:** NLP · **Idea:** #8 · **Team:** _fill in names and IDs_

> **Status of this report.** The data analysis, preprocessing, leakage audit and baseline (sections 3–5 and 6.1) report **real results executed on the HARD data**. The six Transformer experiments (notebooks 01–05) are implemented and tested but **have not been run yet**; every place that depends on them is marked `NOT RUN YET` and must be completed from the real result files. No number in this report is estimated.

## Abstract
We build a reproducible pipeline that classifies Arabic hotel reviews from the HARD dataset as positive or negative, and compares six fine-tuned Transformers (AraBERT v2, MARBERT v2, CAMeLBERT-DA, XLM-RoBERTa base, multilingual BERT, DistilmBERT) with a TF-IDF + Logistic Regression baseline. Inspecting the data we found that 41.33 % of the reviews start with an automatically generated score label that always corresponds to one star rating, i.e. the input text contains the target. We remove it in our primary ("leak-free") protocol and quantify its effect with an audit: the same baseline scores macro F1 0.9529 with the label phrase and **0.8897** without it. The Transformer results are `NOT RUN YET`.

## 1. Introduction
Sentiment analysis of reviews is a standard NLP task; Arabic adds dialectal variation, rich morphology and optional diacritics. Pretrained Transformers are the usual solution, but papers rarely examine the quality of the benchmark labels and inputs. Our goals: (1) a fair, reproducible comparison of six models and a classical baseline under one fixed protocol; (2) an honest treatment of data-quality problems; (3) error analysis and explanations of predictions.

## 2. Related work (models and data)
- **HARD** (Elnagar, Khalifa & Einea, 2018): Booking.com hotel reviews in MSA and dialects with star ratings.
- **BERT** (Devlin et al., 2019) and **multilingual BERT** (104 languages); **XLM-R** (Conneau et al., 2020), 100 languages with a SentencePiece vocabulary.
- Arabic-specific models: **AraBERT** (Antoun et al., 2020; the v2 checkpoint expects Farasa-segmented text, Abdelali et al., 2016), **MARBERT** (Abdul-Mageed et al., 2021; pre-trained on tweets with dialects), **CAMeLBERT** (Inoue et al., 2021; MSA, dialectal, classical and mixed variants — we use the dialectal one).
- **LIME** (Ribeiro et al., 2016) for local explanations.

## 3. Dataset
Official file `balanced-reviews.zip` (SHA-256 verified): **105,698** reviews, 7 columns (`no, Hotel name, rating, user type, room type, nights, review`), UTF-16 tab-separated; ratings 1: 14,382 · 2: 38,467 · 4: 26,450 · 5: 26,399; perfectly balanced classes (52,849 each) after mapping 1–2 → negative and 4–5 → positive (no rating 3). The dataset's own README is outdated (wrong file names, size and columns) and was not used as a source of facts. Reviews have a median of 16 words (95th percentile 67), so `max_length = 128` tokens truncates only a small minority (the exact rate per tokenizer is measured in each model notebook). Only the review text is used as input.

### 3.1 The structure of a review and the label leakage
A review typically reads `<headline>. <liked comment>. <disliked comment>`. The headline is either typed by the guest (58.67 %, in curly quotes) or one of **eight fixed score labels** (41.33 %, 43,685 reviews): «استثنائي» and «ممتاز» (always rating 5), «رائع», «جيد جداً», «جيد» (always 4), «مخيب للأمل», «ضعيف» (always 2), «ضعيف جداً» (always 1). The correspondence holds in 100 % of the cases. A rule that only reads this phrase and otherwise predicts the majority class has **71.4 %** accuracy. We therefore treat the phrase as **target leakage**.

**Decision.** Primary protocol = text with the phrase removed (on the original string, before diacritics are stripped, because two phrases contain a tanween). The version with the phrase is kept only for the audit.

## 4. Methodology
**Cleaning (conservative):** NFKC; HTML entities/tags, URLs, e-mails removed; diacritics and tatweel removed; letter elongation limited to two; whitespace collapsed. Punctuation, negations, digits, Latin text and emojis are **kept** (the full stop separates liked from disliked comments: in the leak-free text, reviews whose first sentence is exactly «كل شي» are 98 % positive and those starting with «لا شي» only 1.5 % positive). No stop-word removal, stemming or lemmatisation; no Alef/Yaa/Teh-Marbuta unification for Transformer inputs.

**De-duplication before splitting:** key = text after NFKC, without diacritics and punctuation, lower-cased. Removed 25 empty keys, 1,516 rows of texts occurring with both labels and 1,250 extra copies → **102,907** reviews (51,726 negative, 51,181 positive).

**Split:** stratified 80/10/10 with `random_state = 42` → **82,325 / 10,291 / 10,291**; no text or id overlaps between splits; fingerprints in `split_manifest.json` are verified by every notebook.

**Baseline:** TF-IDF + Logistic Regression, staged search on validation macro F1 (feature set, `min_df`, `C`).

**Transformers:** identical for all six — max length 128, dynamic padding, AdamW (weight decay 0.01), linear warm-up (10 %) and decay, batch 16, at most 3 epochs, early stopping on validation macro F1 (patience 1), fp16, gradient clipping 1.0, seed 42; learning rate chosen from {1e-5, 2e-5, 3e-5} by a one-epoch run on a fixed 20 % sample of the training set. Only the model-specific text preparation differs (AraBERT v2: Farasa segmentation).

**Metrics:** accuracy, macro precision/recall/F1 (primary), per-class scores, confusion matrix, bootstrap 95 % confidence interval of macro F1 (1,000 resamples), parameters, size, training time, throughput and single-review latency; McNemar's exact test between the two best models.

## 5. Experimental setup
Baseline run on one CPU core (Python 3.12, scikit-learn 1.9.1). Transformer runs: Google Colab GPU (record the exact GPU in each JSON) — `NOT RUN YET`. Libraries and versions: `requirements.txt`.

## 6. Results

### 6.1 Baseline and leakage audit (real)
| Setting | Val macro F1 | Test macro F1 | Test accuracy |
|---|---|---|---|
| Baseline, text **with** the label phrase | 0.9541 | 0.9529 | 0.9529 |
| Baseline, text **without** it (primary) | 0.8956 | **0.8897** (95 % CI 0.8833–0.8954) | 0.8897 |

Chosen baseline: word 1–3-grams + punctuation tokens + character 2–5-grams + extra Arabic normalisation, `min_df = 2`, `C = 1`; 484,457 parameters, 9.35 MB, training 45 s, throughput 3,402 reviews/s, median latency 1.46 ms (1 CPU core). Per-class F1: negative 0.8902, positive 0.8892; confusion matrix [[4601, 572], [563, 4555]].

Search progression (validation macro F1, C=3): word 1-grams 0.8674 → 1–2-grams 0.8760 → 1–3-grams + punctuation tokens 0.8840 → + normalisation 0.8863 → + character n-grams 0.8939 → + both 0.8955.

**Leakage audit.** On test reviews that originally started with a score label the baseline's accuracy drops from 99.5 % to 83.6 % when the phrase is removed; on reviews with a guest headline it is unchanged (92.5 % vs 92.6 %). The label-phrase reviews are also the shortest (median 12 words vs 20).

**Baseline error analysis.** 1,135 errors (572 false positives, 563 false negatives). Error rate by rating: 1 → 8.3 %, 2 → 12.1 %, 4 → 17.6 %, 5 → 4.1 %; by length: 1–5 words 16.1 %, 41+ words 8.6 %. Several of the most confident mistakes are label noise (e.g. «فندق رائع جدآ» with rating 1).

### 6.2 Transformer results — `NOT RUN YET`
Insert here the table from `results/comparison_table.md`, the charts `results/visualizations/comparison_*.png`, the confusion matrices, the learning-rate search tables and the learning curves of each notebook. **Do not write any number that is not in a result file.**

### 6.3 Statistical comparison — `NOT RUN YET`
McNemar's exact test of the two best models (Part B, section B.3).

### 6.4 Run profiles and bonus features
The model notebooks run with a `full` profile (GPU, all data) or an automatic reduced `cpu_lite` profile (fixed subset of 3,000 / 600 / 1,000 reviews, 2 epochs, max_length 64, frozen embeddings) so that the project can be executed on any computer; the profile is stored with every result and Part B refuses to mix them. Bonus features: a FastAPI service with a live front end (`api/`, `frontend/`) and a dynamic-quantization notebook (`notebooks/06_BONUS_Quantization.ipynb`); see `docs/BONUS.md`. Their Transformer-dependent parts are `NOT RUN YET` on real models.

## 7. Discussion (to be completed from the real results)
Questions to answer once the notebooks have run:
1. Which model is best by validation macro F1, and is its lead over the second one significant (confidence intervals, McNemar)?
2. Trade-offs: accuracy vs size vs training time vs latency (the baseline is ≈ 9 MB and ≈ 1.5 ms per review on one CPU core).
3. Did Arabic-specific or dialect-oriented models beat multilingual ones on this dialect-rich data?
4. How large is the gain over the baseline, given that the baseline already reaches 0.8897?
5. What do LIME and the error analysis reveal (negation, mixed liked/disliked comments, label noise)?
6. How does the leakage change the interpretation of published HARD scores?

## 8. Limitations and threats to validity
Single seed; three learning rates; stars as noisy labels; shared hotels/guests across splits; near-duplicates; one domain; Colab GPU variance makes timings non-portable; AraBERT's Farasa step was not testable in the build environment; Transformer results not available at the time of writing.

## 9. Conclusion
The pipeline, the leak-free protocol and the baseline are complete and reproducible; the discovery that 41 % of HARD reviews contain a rating-derived label changes how scores on this dataset should be read (−6.3 macro-F1 points for a linear baseline). The six-model comparison is ready to run and its write-up must be completed from real results.

## References
See the README (section 12) for the full list: Elnagar et al. (2018); Devlin et al. (2019); Antoun et al. (2020); Abdul-Mageed et al. (2021); Inoue et al. (2021); Conneau et al. (2020); Abdelali et al. (2016); Ribeiro et al. (2016); Loshchilov & Hutter (2019); Wolf et al. (2020); Pedregosa et al. (2011); Micikevicius et al. (2018).
