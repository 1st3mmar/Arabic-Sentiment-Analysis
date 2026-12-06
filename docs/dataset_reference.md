# Dataset reference — HARD (Hotel Arabic-Reviews Dataset), balanced version

## Source
- Authors' repository: https://github.com/elnagara/HARD-Arabic-Dataset (branch `master`). Official file used: `data/balanced-reviews.zip` (8,508,677 bytes, SHA-256 `1939c1ca59ff50bd3887223b153c7fb5c9fd232b405320244c55791bc8b5d448`). It contains `balanced-reviews.txt` (43,480,662 bytes, SHA-256 `86c1ae1b41267262d806275df4c0385b7948b18a685c93212ca858aa8df2ab02`; UTF-16 LE with BOM, CRLF, tab-separated).
- Mirror on Hugging Face: https://huggingface.co/datasets/Elnagara/hard (one `train` split, 105,698 rows, columns `text` and `label`, no metadata). Used only as a fallback.
- **The repository README is outdated.** It mentions `balanced-reviews.csv/.tsv`, 93,700 reviews and columns `rating, sentiment, review_id, hotel_id, user_id, no_nights, review`. Those files return 404 and those columns do not exist in the current file; `data/readme.txt` in the repository says "Use balanced-reviews.zip for the latest balanced dataset". Everything below was measured on the real file by notebook 00.

## Citation
Elnagar A., Khalifa Y.S., Einea A. (2018) *Hotel Arabic-Reviews Dataset Construction for Sentiment Analysis Applications.* In: Shaalan K., Hassanien A., Tolba F. (eds) *Intelligent Natural Language Processing: Trends and Applications.* Studies in Computational Intelligence, vol 740, pp. 35–52. Springer. https://doi.org/10.1007/978-3-319-67056-0_3

## Real schema (7 columns)
| Column | Meaning | Use in this project |
|---|---|---|
| `no` | unique integer id (105,698 distinct) | `id` |
| `Hotel name` | hotel (1,173 distinct) | EDA only |
| `rating` | guest rating, values 1, 2, 4, 5 (no 3) | derives the label; error analysis only; **never a feature** |
| `user type` | traveller type (family, couple, solo, `-`) | EDA only |
| `room type`, `nights` | stay details (`-` placeholders) | EDA only |
| `review` | `<headline>. <liked comment>. <disliked comment>` | **model input** (after removing the leaked label phrase) |

Label: rating 1–2 → negative (0), rating 4–5 → positive (1).

## Statistics measured by notebook 00
- 105,698 reviews: ratings 1 → 14,382 · 2 → 38,467 · 4 → 26,450 · 5 → 26,399; negative 52,849 = positive 52,849.
- No missing or empty reviews; no fully duplicated rows; 1,670 extra copies of identical review text (after trimming spaces) and 8 identical texts that occur with both labels.
- Words per review: mean 24.0, median 16, 95th percentile 67, 99th percentile 120, maximum 614. 3.2 % of reviews have more than 80 words.
- Reviews containing: diacritics 18.2 % (mostly the tanween in «جداً»), Latin letters 2.6 %, digits 12.8 %, emoji-range symbols 0.7 %, letter elongation (3+ identical letters) 3.9 %, HTML entities 0.1 %; no HTML tags and only 2 URLs; 0.06 % without Arabic letters.
- After conflict-aware de-duplication: 102,907 reviews (51,726 negative, 51,181 positive). Split 82,325 / 10,291 / 10,291 (stratified, seed 42).

## Label leakage inside the text
41.33 % of the reviews (43,685) start with one of eight fixed score labels, each tied to exactly one rating (table in the README, section 4). The remaining 58.67 % (62,013) start with a guest-typed headline in curly quotes. Our primary protocol removes the label phrase before any other cleaning; the version that keeps it (`text_clean_with_label`) exists only for the leakage audit.

## Licence, ethics and privacy
- The authors do not state a licence (Hugging Face lists "unknown"). The data is used here for coursework with citation; the repository contains a download script, not the raw file.
- The reviews are public Booking.com texts; the dataset has no names or guest identifiers. We use no personal attributes as model input. Reviews may contain hotel names or personal remarks written by guests; models trained on them should not be used to profile individuals.

## Known limitations of the data
Star ratings are a noisy proxy for sentiment; reviews of the same hotel and, possibly, the same guest appear in several splits; near-duplicate texts are not merged; hotel reviews only.
