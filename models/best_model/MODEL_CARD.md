# Best model - model card (to be completed after the experiments)

**Status: NOT SELECTED YET.** The notebooks 01-05 have not been run by the authors of this repository, so no model has been chosen. Fill this card after Part B of notebook 05 (section B.4) names the model with the highest *validation* macro F1.

| Field | Value |
|---|---|
| Model | _fill in_ |
| Base checkpoint (Hugging Face id) | _fill in_ |
| Task | binary sentiment classification of Arabic hotel reviews (0 negative, 1 positive) |
| Training data | HARD balanced, leak-free protocol, 82,325 training reviews |
| Validation macro F1 / test macro F1 (95 % CI) | _from results/comparison_table.csv_ |
| Parameters / size / latency | _from results/comparison_table.csv_ |
| Intended use | course project; research on Arabic sentiment |
| Limitations | trained on hotel reviews only; star ratings are noisy labels; score-label phrases were removed during training, so inputs should not contain them; single training seed |
