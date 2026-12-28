## In-domain macro-F1 (trained and tested on the same dataset)

| Model | D1 Cyberbullying | D2 HateXplain | D3 Davidson | D4 HatEval | Avg. |
|---|---|---|---|---|---|
| LR | 80.4 | 77.3 | 92.2 | 40.8 | 72.6 |
| SVM | 79.6 | 77.6 | 92.0 | 40.4 | 72.4 |
| RF | 77.7 | 74.2 | 91.7 | 34.5 | 69.6 |
| XGBoost | 78.8 | 76.5 | 92.8 | 40.5 | 72.1 |

## LR: cross-dataset macro-F1 (rows = trained on, columns = tested on)

| Trained on ↓ / Tested on → | D1 Cyberbullying | D2 HateXplain | D3 Davidson | D4 HatEval |
|---|---|---|---|---|
| D1 Cyberbullying | **80.4** | 50.9 | 69.0 | 44.3 |
| D2 HateXplain | 39.9 | **77.3** | 44.1 | 60.8 |
| D3 Davidson | 46.7 | 57.9 | **92.2** | 51.7 |
| D4 HatEval | 34.9 | 46.8 | 64.0 | **40.8** |

## SVM: cross-dataset macro-F1 (rows = trained on, columns = tested on)

| Trained on ↓ / Tested on → | D1 Cyberbullying | D2 HateXplain | D3 Davidson | D4 HatEval |
|---|---|---|---|---|
| D1 Cyberbullying | **79.6** | 49.3 | 67.9 | 41.1 |
| D2 HateXplain | 41.3 | **77.6** | 47.2 | 62.8 |
| D3 Davidson | 52.1 | 54.4 | **92.0** | 50.9 |
| D4 HatEval | 35.2 | 46.9 | 64.6 | **40.4** |

## RF: cross-dataset macro-F1 (rows = trained on, columns = tested on)

| Trained on ↓ / Tested on → | D1 Cyberbullying | D2 HateXplain | D3 Davidson | D4 HatEval |
|---|---|---|---|---|
| D1 Cyberbullying | **77.7** | 43.2 | 60.8 | 37.8 |
| D2 HateXplain | 53.0 | **74.2** | 43.2 | 57.8 |
| D3 Davidson | 41.4 | 57.8 | **91.7** | 50.6 |
| D4 HatEval | 21.7 | 37.8 | 61.9 | **34.5** |

## XGBoost: cross-dataset macro-F1 (rows = trained on, columns = tested on)

| Trained on ↓ / Tested on → | D1 Cyberbullying | D2 HateXplain | D3 Davidson | D4 HatEval |
|---|---|---|---|---|
| D1 Cyberbullying | **78.8** | 53.0 | 67.4 | 44.7 |
| D2 HateXplain | 41.8 | **76.5** | 48.7 | 60.7 |
| D3 Davidson | 35.9 | 59.7 | **92.8** | 51.0 |
| D4 HatEval | 33.6 | 44.2 | 65.4 | **40.5** |

## Generalization gap

| Model | Mean in-domain | Mean cross-dataset | Gap | Cyberbullying → hate (mean) | Hate → cyberbullying (mean) |
|---|---|---|---|---|---|
| LR | 72.6 | 50.9 | 21.7 | 54.7 | 40.5 |
| SVM | 72.4 | 51.1 | 21.3 | 52.8 | 42.9 |
| RF | 69.6 | 47.3 | 22.3 | 47.2 | 38.7 |
| XGBoost | 72.1 | 50.5 | 21.6 | 55.0 | 37.1 |

## Leave-one-dataset-out (macro-F1 on the dataset left out of training)

Best single = best of the 3 single-dataset models that never saw this dataset. All 4 = trained on all datasets including this one (upper bound).

| Model / setting | D1 Cyberbullying | D2 HateXplain | D3 Davidson | D4 HatEval |
|---|---|---|---|---|
| LR (best single → unseen) | 46.7 | 57.9 | 69.0 | 60.8 |
| LR (merged 3 → unseen) | 40.5 | 57.4 | 62.0 | 49.2 |
| LR (all 4, seen) | 78.5 | 72.9 | 86.5 | 39.3 |
| SVM (best single → unseen) | 52.1 | 54.4 | 67.9 | 62.8 |
| SVM (merged 3 → unseen) | 40.5 | 57.4 | 62.3 | 48.5 |
| SVM (all 4, seen) | 78.2 | 72.3 | 87.0 | 39.6 |
| RF (best single → unseen) | 53.0 | 57.8 | 61.9 | 57.8 |
| RF (merged 3 → unseen) | 37.0 | 54.1 | 61.0 | 46.5 |
| RF (all 4, seen) | 79.5 | 71.4 | 89.2 | 37.6 |
| XGBoost (best single → unseen) | 41.8 | 59.7 | 67.4 | 60.7 |
| XGBoost (merged 3 → unseen) | 35.4 | 58.8 | 62.6 | 51.0 |
| XGBoost (all 4, seen) | 77.2 | 73.3 | 89.0 | 42.1 |
