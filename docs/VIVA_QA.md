# Preparation for the individual discussion (viva)

The instructor will ask each student about **the team's work and their own notebook**. Short model answers are given below; learn the *ideas*, then open your notebook and find the cell where each thing happens. Numbers marked **[real]** come from the executed notebook 00; numbers for the Transformers do **not** exist yet — never quote a Transformer result you have not produced yourselves.

---

## A. Notebook 00 — data, preprocessing, baseline (Member 1; everyone should know the leakage story)

**A1. What does notebook 00 produce?** The cleaned and de-duplicated data, one fixed train/validation/test split saved in `data/processed/` with a SHA-256 manifest, and the TF-IDF + Logistic Regression baseline with its metrics, plus the leakage audit.

**A2. Why do you check the SHA-256 of the downloaded ZIP?** It proves everyone (and the instructor) uses byte-identical data. If GitHub's file changed, the notebook stops instead of silently producing different numbers.

**A3. Why `encoding="utf-16"` and `quoting=csv.QUOTE_NONE`?** The file is UTF-16, not UTF-8. Reviews contain the character `"`; if pandas treated it as a quote it would glue many reviews into one broken row.

**A4. How is the label defined?** Rating 1–2 → negative (0), rating 4–5 → positive (1). This file has no rating 3, so nothing is excluded. The mapping is `0 = negative, 1 = positive` in every notebook.

**A5. What is data leakage and what did you find?** Leakage means the input contains information about the answer that will not exist in real use. 41.33 % of reviews (43,685) start with one of eight fixed score labels («استثنائي، ممتاز، رائع، جيد جداً، جيد، مخيب للأمل، ضعيف، ضعيف جداً»), and each label **always** has exactly one rating. The text already contains the target **[real]**.

**A6. How did you prove it?** Notebook 00 section 8: a cross-table label × rating shows one rating per label (100 % purity), and a rule that only reads this phrase (otherwise guesses the majority class) reaches **71.4 %** accuracy.

**A7. What did you do about it, and why before removing diacritics?** In the primary protocol the phrase is removed with a regular expression on the *original* string. Two labels («جيد جداً»، «ضعيف جداً») contain a tanween diacritic; removing diacritics first would make the match fail.

**A8. How big is the effect?** The identical baseline gets test macro F1 **0.9529** with the phrase and **0.8897** without it: 6.3 points **[real]**. On test reviews that had the phrase, accuracy goes 99.5 % → 83.6 %; on other reviews it stays 92.5 % vs 92.6 %.

**A9. Why keep punctuation and negation words?** The full stop separates the liked from the disliked comment: «كل شي. لا شي» (liked everything, disliked nothing) is positive and «لا شي. كل شي» is negative. Negations (لا، مش، غير…) flip the meaning. Removing them would destroy signal.

**A10. Why no stop-word removal, stemming or Alef/Yaa unification for Transformers?** They were pre-trained on natural, un-normalised Arabic; their tokenizers handle morphology. Removing words or changing letters creates text the model never saw. (We tested spelling normalisation only for the TF-IDF baseline, where it gave a small gain.)

**A11. How did you handle duplicates and why before the split?** Key = text without diacritics/punctuation, lower-cased. Removed 25 empty keys, 1,516 rows of texts that occur with both labels (contradictory), and 1,250 extra copies → 102,907 reviews **[real]**. If the same review were in train and test, the test score would be inflated.

**A12. Why a stratified split with `random_state=42`, done in two steps?** Stratified keeps the class proportions in every split. The seed makes it reproducible. First 80/20, then the 20 % is halved (10/10). Result 82,325 / 10,291 / 10,291, with no overlap **[real]**.

**A13. What does `split_manifest.json` do?** It stores SHA-256 fingerprints of the content and ids of every split. Every model notebook recomputes them and stops if anything differs, which proves that all models use the same data.

**A14. Explain TF-IDF and Logistic Regression.** TF-IDF represents a review by the words/word-pairs it contains, weighted so that frequent-everywhere words count less. Logistic Regression learns one weight per feature and outputs a probability of "positive". `C` controls regularisation (small C = simpler model).

**A15. How did you tune the baseline without touching the test set?** A staged search scored on the **validation** set only: feature sets, `min_df`, then `C`. Chosen: word 1–3-grams + punctuation tokens + character 2–5-grams + Arabic normalisation, `min_df=2`, `C=1` (val 0.8956). The test set was used once afterwards.

**A16. What is macro F1 and why is it primary?** F1 balances precision and recall; *macro* averages the two classes equally, so a model cannot hide a weak class. After de-duplication the classes are no longer exactly equal (51,726 vs 51,181), and the course asks for macro F1.

**A17. What is the bootstrap confidence interval?** We resample the test predictions 1,000 times and compute macro F1 each time; the 2.5th–97.5th percentiles give the interval (0.8833–0.8954 for the baseline). Two models whose intervals overlap strongly are not clearly different.

**A18. What did the baseline's error analysis show?** 1,135 errors (572 FP, 563 FN); highest error for borderline ratings (rating 4: 17.6 %, rating 2: 12.1 %); short reviews are hardest; some confident "errors" are label noise (positive text with rating 1).

**A19. Limitations of notebook 00?** Staged (not full-grid) search; near-duplicates not merged; hotels/guests can appear in several splits; stars are noisy labels.

---

## B. Every model notebook (01–05) — the common skeleton

**B1. What is fine-tuning?** We start from a model already pre-trained on huge text and continue training it on our labelled reviews, with a new small classification layer on top. It needs far less data and time than training from scratch.

**B2. What is the "newly initialised" warning?** The classification head (a linear layer giving 2 scores) is new and random at the start; everything else is pre-trained. The warning is expected.

**B3. What does a tokenizer do and why must it match the model?** It cuts text into sub-word pieces and maps them to integer ids. The ids only make sense for the vocabulary the model was trained with, so we always load the tokenizer of the same checkpoint.

**B4. Why `max_length = 128`?** Attention cost grows with length and most reviews are short (median 16 words). Only a small share is longer; each notebook prints the exact truncation rate for its tokenizer.

**B5. What is dynamic padding and the attention mask?** Each batch is padded only to its longest review, not to 128, which saves computation. The attention mask (1 = real token, 0 = padding) tells the model to ignore padding.

**B6. What makes the comparison fair?** Same split files (checksum-verified), same seed (42), same training budget (≤ 3 epochs, batch 16, same LR grid, same early stopping), same metrics and timing code, fp16 for all. Only the model-specific text preparation differs and is documented.

**B7. Explain AdamW, warm-up, decay and gradient clipping.** AdamW is Adam with correct weight decay (no decay on biases/LayerNorm). The learning rate rises linearly during the first 10 % of steps (stability), then decreases linearly to 0. Clipping the gradient norm to 1.0 prevents rare huge updates.

**B8. What is fp16 mixed precision and the GradScaler?** Most computations use 16-bit numbers (faster, less memory). Tiny gradients could become zero in 16 bits, so the scaler multiplies the loss first and un-scales before the update. We use it for all models for fairness.

**B9. What is the learning-rate search and why only 20 % of the data?** We try 1e-5, 2e-5, 3e-5 for one epoch on the same fixed 20 % sample of train and pick the best validation macro F1. It is a cheap approximation of tuning; the winner is then used for full training. If the winner is at the edge of the grid the true optimum may be outside (a limitation).

**B10. What is early stopping and why reload the best checkpoint?** Training stops if validation macro F1 does not improve for 1 epoch (over-fitting guard). The model after the last epoch may be worse than the best epoch, so we save the best checkpoint and **reload it from disk** before testing (this also proves saving works).

**B11. When is the test set used?** Only in section 14, once, after the model was selected on validation. Nothing is tuned on it.

**B12. What do the confusion matrix, FP and FN mean here?** Rows are true classes, columns predictions. A false positive is a negative review predicted positive; a false negative is the opposite. Reading both shows whether a model is biased towards one class.

**B13. Throughput vs latency; why warm-up and `synchronize`?** Throughput = reviews per second on the whole test set (batch 64); latency = time for one review alone (batch 1). The first GPU calls are slow (initialisation) so we warm up; GPU work is asynchronous, so we synchronise before reading the clock.

**B14. Why do parameter counts differ a lot between models?** Mostly the embedding matrix: XLM-R (≈250k-token vocabulary) and mBERT (≈119k) have much bigger vocabularies than a 30k-token Arabic BERT, although the Transformer layers are the same size.

**B15. How does LIME work and what are its limits?** It removes random words from one review, asks the model for the probability on each modified copy, and fits a simple linear model; the weights show which words push towards positive or negative. It is local, approximate and random (we repeat one example with another seed to check stability).

**B16. What do the learning curves tell you?** If training loss keeps falling while validation loss/F1 stops improving or worsens, the model starts to over-fit; early stopping handles it.

**B17. Why are borderline ratings (2 and 4) harder?** Their reviews mix praise and complaints and sit near the class boundary; some labels are arguably wrong. This is label noise, not only model weakness.

**B18. What did you do if training diverged (NaN)?** The training function detects it and prints a message; the remedy is fp32 for that model (documented and footnoted in the table) or the next lower learning rate. Never hide a failed run.

### Model-specific questions
- **AraBERT v2 (01):** Why Farasa? The v2 checkpoint was pre-trained on text segmented into prefix+stem+suffix; feeding un-segmented text wastes that knowledge. Cost: Java, slow preprocessing (cached), more tokens per review. Fallback only with approval: `bert-base-arabertv02`.
- **MARBERT v2 (02):** Pre-trained on Arabic tweets (dialects + MSA); expected to handle dialectal reviews well; large vocabulary → bigger checkpoint.
- **CAMeLBERT-DA (03):** Dialectal variant of the CAMeLBERT family; its pre-training removed diacritics/kashida, which our cleaning also does. Asks: does the *kind* of Arabic pre-training matter more than size?
- **XLM-R base (04):** Multilingual RoBERTa with a SentencePiece vocabulary; can be unstable when fine-tuning; shows what a strong non-Arabic-specific model achieves.
- **mBERT (05):** Cased multilingual BERT (104 languages, Wikipedia); the classic reference.
- **DistilmBERT (06):** mBERT distilled into 6 layers (Sanh et al., 2019): the small/fast model that shows the accuracy-vs-size-vs-speed trade-off. Notebook 06 also contains **Part B** (the comparison of all models).

---

## C. Team-level questions

**C1. Why HARD, and what is special about your protocol?** Large, real, dialect-rich Arabic reviews. Our variant is the leak-free protocol with conflict-aware de-duplication plus a leakage audit — it measures understanding, not label reading.

**C2. Did the Transformers beat the baseline?** _Answer only from your real result files._ The baseline's test macro F1 is 0.8897 (95 % CI 0.8833–0.8954); compare each model's CI with it.

**C3. How do you choose the best model and how do you know it is really better?** Selection uses the **validation** macro F1. For the test comparison use the confidence intervals and McNemar's exact test between the two best models (Part B, B.3): p < 0.05 means the difference is unlikely to be chance.

**C4. Trade-offs?** Compare macro F1 with parameters, size, training time and latency (e.g. the baseline needs ≈ 9 MB and ≈ 1.5 ms per review on one CPU core). A slightly more accurate model that is 50× slower may not be the right choice for a web service.

**C5. Which models did well on dialects?** _From your results only._ Compare MARBERT/CAMeLBERT-DA with the others and look at the error analysis by headline type and length.

**C6. What if a classmate team uses the same idea?** Our variant is documented in the README (leak-free protocol, our own de-duplication, our own search and analyses); every experiment was run by us.

**C7. How is the project reproducible?** Fixed seeds, checksummed split, printed versions, stored configs in each JSON, pinned `requirements.txt`, official ZIP verified by SHA-256.

**C8. What are the main limitations?** One seed; 3 learning rates; noisy star labels; shared hotels across splits; one domain; Transformer results depend on the GPU/time budget.

**C9. What did *you* personally implement?** Be ready to open your notebook and walk through it cell by cell; your commits (own GitHub account) are part of the grade.

**C10. What would you do next?** Several seeds; a hotel-disjoint split; more learning rates; LoRA or quantisation to cut cost; deploy the best model with FastAPI (bonus); analyse dialect subsets.

---

## D. Run profiles and bonus features

**D1. Why do you have a `cpu_lite` profile and is it fair?** Fine-tuning six BERT models on 82k reviews needs a GPU. So that the project runs on any computer, a reduced profile uses a fixed stratified subset (3,000 train / 600 validation / 1,000 test), 2 epochs and max_length 64. The subset is chosen with seed 42, so it is identical in all six notebooks, and Part B refuses to mix profiles. It also scores the baseline on the same test reviews and trains a baseline on the same 3,000 reviews, so the comparison stays fair. Reduced results are always labelled `cpu_lite`.

**D2. Why freeze the embeddings in `cpu_lite`?** The embedding matrix is the largest part of some models (XLM-R: about two thirds of its parameters). Freezing it saves memory for gradients and Adam states and time, so the run fits on an 8 GB laptop; the same setting is used for all six models.

**D3. What does the AraBERT fallback mean?** If Farasa/Java/`arabert` cannot be used, the notebook switches to `aubmindlab/bert-base-arabertv02` (no segmentation needed), warns, and records a `deviation` in the result file and under the comparison table. It must be mentioned in the report.

**D4. How does the API work and why load the models at start-up?** FastAPI loads every available model once in a `lifespan` hook; requests only run the prediction, so they are fast. `/predict` takes `text` and `model`, validates the input (non-empty, ≤ 2,000 characters, known model) and returns label, confidence and probabilities. Errors are 422/400/503 with a clear reason.

**D5. Why does the API remove the score-label opening?** The models were trained on text without it (leak-free protocol). If a user pastes a Booking-style review that starts with «ممتاز.», we do not let that word decide.

**D6. What is dynamic quantization and what are its limits?** `Linear` layers are converted to int8 (weights quantized once, activations on the fly) and run on the CPU: smaller and often faster, with a small accuracy change that notebook 06 measures on the same test reviews. The embedding matrix stays fp32, so models with a huge vocabulary shrink less than 4×. It is not quantization-aware training and not LoRA.

**D7. How does Live mode work?** The page waits 250 ms after the last keystroke, calls `/predict`, and ignores answers that arrive after a newer request (a sequence number), so the display never shows a stale prediction.
