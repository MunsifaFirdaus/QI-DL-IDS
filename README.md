# QR-DL-IDS

Quantum-resilient deep learning intrusion detection on CICIDS2018. This repository contains the code behind the experiments in the accompanying manuscript.

The model is a residual MLP, a CNN with channel attention and a multi-head self-attention branch, fused into one classifier (QR-Attention-CNN-MLP, 933,662 parameters). Flow features are scaled to [0, 1] and expanded with a fixed random projection passed through cosine and sine, which gives 64 extra features on top of the 78 raw ones (142 inputs in total). This encoding is simulated classically. The training partition is oversampled with SMOTE (k = 5, cap 50,000 per class). Validation and test partitions are never resampled.

## Repository layout

| Path | Content |
|---|---|
| `qr_dl_ids.py` | Whole pipeline: loading, preprocessing, encoding, training, evaluation, 5-fold CV, figures, tables |
| `requirements.txt` | Pinned Python dependencies |
| `data/README.md` | How to get and check the dataset |
| `results/` | Everything the script writes |

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For a GPU install `tensorflow[and-cuda]==2.19.0` instead of `tensorflow==2.19.0` and keep the other pins. The results in the manuscript come from Python 3.12, TensorFlow 2.19.0 and one Tesla T4 on Kaggle. The pinned set in `requirements.txt` was installed and the full pipeline was run through once on CPU with a small synthetic CSV to check that it works end to end.

## Data

The dataset is not included. See `data/README.md`, then set:

```
export QRIDS_DATA=/path/to/cic.csv
```

The script reads the first 300,000 rows of the file. These rows are not a random sample of the capture day, so class proportions differ a lot from the full file.

## Run

```
export QRIDS_SEED=42
PYTHONHASHSEED=42 python qr_dl_ids.py 2>&1 | tee results/console.log
```

On one T4 the training step took between 4.3 and 4.9 minutes and the whole script a few minutes more because of the cross-validation and the figures.

| Variable | Default | Meaning |
|---|---|---|
| `QRIDS_DATA` | Kaggle path of `cic.csv` | Path to the CSV |
| `QRIDS_SEED` | 42 | Random seed |
| `QRIDS_OUT` | `results` | Output directory |

The script stops with an error if the CSV is missing. It never falls back to synthetic data.

## Outputs

```
results/
  figures/   class_dist.png, feature_importance.png, qr_ids_results.png, fig1 ... fig12
  tables/    journal_summary.csv, table3_class_composition.csv
  logs/      training_log.csv, run_metadata.json
  model/     best_qr_ids.keras
  predictions.npz
```

All numbered figures are 300 dpi PNG files on a white background, sized for IEEE single and double columns.

`run_metadata.json` records the seed, library versions, the SHA-256 of the data file, split sizes, the configuration, test metrics and per-fold CV scores. `predictions.npz` holds `y_test`, `y_pred`, `y_prob` and `class_names`, so metrics and figures can be recomputed without retraining.

## Reported results

Test partition, 45,000 flows, one run on Kaggle (T4):

| Metric | Value |
|---|---|
| Accuracy | 99.9800 % |
| Weighted F1 | 0.9998 |
| Macro F1 | 0.9878 |
| MCC | 0.9996 |
| ROC-AUC (macro) | 1.0000 |
| Average precision (macro) | 1.0000 |
| 5-fold CV accuracy | 0.9998 ± 0.0001 |
| 5-fold CV AUC | 1.0000 ± 0.0000 |
| 5-fold CV F1 | 0.9998 ± 0.0001 |

Class counts of the 300,000-flow sample (`results/tables/table3_class_composition.csv` is written by the script and is the authoritative version):

| Partition | Total | Benign | FTP-BruteForce | SSH-Bruteforce |
|---|---|---|---|---|
| Training before SMOTE | 224,999 | 596 | 134,432 | 89,971 |
| Training after SMOTE (k = 5, cap 50,000 per class) | 274,403 | 50,000 | 134,432 | 89,971 |
| Validation | 30,001 | 78 | 17,928 | 11,995 |
| Test | 45,000 | 119 | 26,887 | 17,994 |

## Reproducibility

The seed is set for Python, NumPy and TensorFlow, TensorFlow deterministic ops are enabled, and the script uses a single GPU. Mutual information and the cross-validation subsample use their own seeded generators. Small differences in the last decimals are still possible across GPU models, drivers and TensorFlow builds. Two earlier runs of the notebook on two GPUs with XLA, before these settings were added, differed in training time and in one CV fold.

## License

MIT, see `LICENSE`.
