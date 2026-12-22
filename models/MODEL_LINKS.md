# Saved models: where the weights live

Model weights are hundreds of MB and **must not be committed to GitHub** (they are git-ignored). After running a notebook, upload the folder `models/<model key>/` to Google Drive (the notebooks copy it automatically on Colab) or to a private Hugging Face Hub repository, and paste the link below.

| Model | Notebook | Folder name | Download link | Uploaded by |
|---|---|---|---|---|
| TF-IDF + Logistic Regression (baseline) | 00 | `tfidf_logreg/` | **included in this repository** (`tfidf_logreg.joblib`, 9.35 MB; re-created by notebook 00 in about a minute) | - |
| AraBERT v2 | 01 | `arabert_v2/` | **NOT UPLOADED YET** (notebook not run yet) | |
| MARBERT v2 | 02 | `marbert_v2/` | **NOT UPLOADED YET** (notebook not run yet) | |
| CAMeLBERT-DA | 03 | `camelbert_da/` | **NOT UPLOADED YET** (notebook not run yet) | |
| XLM-RoBERTa base | 04 | `xlm_roberta_base/` | **NOT UPLOADED YET** (notebook not run yet) | |
| Multilingual BERT | 05 | `mbert/` | **NOT UPLOADED YET** (notebook not run yet) | |
| DistilmBERT | 06 | `distilmbert/` | **NOT UPLOADED YET** (notebook not run yet) | |

Load a saved model later with:
```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
tok = AutoTokenizer.from_pretrained("models/<model key>")
model = AutoModelForSequenceClassification.from_pretrained("models/<model key>")
```
