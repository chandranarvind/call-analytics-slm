# Results

| File | What it holds |
|---|---|
| `call_model_comparison.csv` | Scores of the four evaluated runs on the 100 adjudicated gold calls: JSON validity, accuracy per field, intent macro-F1, 8-field average, seconds per call on a T4, training minutes |
| `majority_baseline.csv` | A constant predictor (most frequent training value per field) scored with the same scorer; reproduce with `python src/majority_baseline.py` |

**Provenance.** The evaluation notebook (`notebooks/03_train_and_compare_models.ipynb`) writes its scores to `call_model_results.csv` in the Kaggle working directory; that file and the raw model replies were not retained. The numbers in `call_model_comparison.csv` are transcribed from the evaluation run as recorded in the project write-up and the published [model card](https://huggingface.co/chandranarvind/qwen3-1.7b-call-analyst). Per-field values for runs other than A are reported to two decimals; the 8-field averages are as reported (A 0.901, B 0.879, C 0.891). JSON validity was recorded only for Run A. Empty cells mean the value was not recorded or does not apply.

The majority baseline was computed for this repository from `data/train.jsonl` and `data/test.jsonl`; it was not part of the original evaluation run.
