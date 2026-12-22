# Data folder

| Folder | Content | In Git? |
|---|---|---|
| `raw/` | the official `balanced-reviews.zip` (downloaded automatically by notebook 00) | **No** (git-ignored; 8.5 MB) |
| `processed/` | the train / validation / test files created by notebook 00 + the fingerprint `split_manifest.json` | **Yes** (small: about 8 MB + 1 MB + 1 MB) |

## How to get the raw data

**Automatically (recommended):** run `notebooks/00_Data_Preprocessing_EDA_Baseline.ipynb`; section 3 downloads the file, checks its SHA-256 and stops if it is not the verified file.

**Manually:** download
`https://raw.githubusercontent.com/elnagara/HARD-Arabic-Dataset/master/data/balanced-reviews.zip`
and save it as `data/raw/balanced-reviews.zip`.
- Expected SHA-256: `1939c1ca59ff50bd3887223b153c7fb5c9fd232b405320244c55791bc8b5d448` (8,508,677 bytes)
- Inside the ZIP: `balanced-reviews.txt` (UTF-16, tab-separated, 105,698 rows, 7 columns).
- Do **not** use `balanced-reviews.csv/.tsv` or the numbers in the dataset's GitHub README: that README is outdated (those files return 404).
- Fallback mirror: Hugging Face `Elnagara/hard` (columns `text` + `label` only; same 105,698 rows).

## What is in `processed/`

| File | Rows | Meaning |
|---|---|---|
| `train.csv.gz` | 82,325 | training set (80 %) |
| `validation.csv.gz` | 10,291 | validation set (10 %): all model selection |
| `test.csv.gz` | 10,291 | test set (10 %): final evaluation only |
| `lr_search_subset_ids.csv` | 16,465 ids | fixed 20 % of train used for the learning-rate search |
| `latency_ids.csv` | 200 ids | the same 200 test reviews are used to time single-review inference |
| `split_manifest.json` | - | SHA-256 fingerprints, counts, seed, versions |

Columns: `id, rating, label, has_label_prefix, review_raw, review_nolabel, text_clean, text_clean_with_label`.
`rating` is kept **only for error analysis** and must never be a model input. `text_clean` (the leak-free, conservatively cleaned review) is the model input.
Labels: `0 = negative` (ratings 1-2), `1 = positive` (ratings 4-5).

## Important finding: label leakage inside the review text
41.33 % of the reviews (43,685) start with one of eight fixed score labels («استثنائي»، «ممتاز»، «رائع»، «جيد جداً»، «جيد»، «مخيب للأمل»، «ضعيف»، «ضعيف جداً»); each label always has exactly one rating. This phrase is removed from `text_clean`; the version that still contains it is kept in `text_clean_with_label` for the leakage audit only. See the README and notebook 00 (sections 8 and 16).

## Citation
Elnagar A., Khalifa Y.S., Einea A. (2018) *Hotel Arabic-Reviews Dataset Construction for Sentiment Analysis Applications.* In: Shaalan K., Hassanien A., Tolba F. (eds) *Intelligent Natural Language Processing: Trends and Applications.* Studies in Computational Intelligence, vol 740, pp. 35-52. Springer. https://doi.org/10.1007/978-3-319-67056-0_3
