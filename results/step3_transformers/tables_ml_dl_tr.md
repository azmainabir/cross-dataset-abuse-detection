## In-domain macro-F1 (trained and tested on the same dataset)

| Model | D1 Cyberbullying | D2 HateXplain | D3 Davidson | D4 HatEval | Avg. |
|---|---|---|---|---|---|
| LR | 80.4 | 77.3 | 92.2 | 40.8 | 72.6 |
| SVM | 79.6 | 77.6 | 92.0 | 40.4 | 72.4 |
| RF | 77.7 | 74.2 | 91.7 | 34.5 | 69.6 |
| XGBoost | 78.8 | 76.5 | 92.8 | 40.5 | 72.1 |
| CNN | 79.1 ± 0.0 | 77.5 ± 0.1 | 92.7 ± 0.5 | 42.0 ± 2.7 | 72.8 |
| BiLSTM | 78.7 ± 0.2 | 77.2 ± 0.2 | 92.9 ± 0.3 | 39.6 ± 2.4 | 72.1 |
| BiLSTM + attention | 78.2 ± 0.4 | 76.9 ± 1.1 | 92.9 ± 0.1 | 46.8 ± 2.1 | 73.7 |
| RoBERTa | 84.1 ± 0.2 | 79.4 ± 0.6 | 94.3 ± 0.2 | 42.8 ± 1.0 | 75.1 |
| BERTweet | 85.2 ± 0.3 | 80.3 ± 0.4 | 94.9 ± 0.1 | 53.4 ± 1.8 | 78.4 |
| HateBERT | 83.1 ± 0.2 | 78.8 ± 0.6 | 94.0 ± 0.3 | 49.1 ± 1.7 | 76.3 |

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

## CNN: cross-dataset macro-F1 (rows = trained on, columns = tested on)

| Trained on ↓ / Tested on → | D1 Cyberbullying | D2 HateXplain | D3 Davidson | D4 HatEval |
|---|---|---|---|---|
| D1 Cyberbullying | **79.1** | 47.4 | 63.2 | 42.6 |
| D2 HateXplain | 36.3 | **77.5** | 40.2 | 59.9 |
| D3 Davidson | 41.4 | 60.8 | **92.7** | 50.6 |
| D4 HatEval | 35.3 | 49.8 | 72.0 | **42.0** |

## BiLSTM: cross-dataset macro-F1 (rows = trained on, columns = tested on)

| Trained on ↓ / Tested on → | D1 Cyberbullying | D2 HateXplain | D3 Davidson | D4 HatEval |
|---|---|---|---|---|
| D1 Cyberbullying | **78.7** | 51.9 | 64.8 | 43.6 |
| D2 HateXplain | 38.5 | **77.2** | 43.2 | 60.0 |
| D3 Davidson | 39.4 | 61.7 | **92.9** | 50.5 |
| D4 HatEval | 38.2 | 50.9 | 73.3 | **39.6** |

## BiLSTM + attention: cross-dataset macro-F1 (rows = trained on, columns = tested on)

| Trained on ↓ / Tested on → | D1 Cyberbullying | D2 HateXplain | D3 Davidson | D4 HatEval |
|---|---|---|---|---|
| D1 Cyberbullying | **78.2** | 47.6 | 63.5 | 39.9 |
| D2 HateXplain | 35.0 | **76.9** | 40.5 | 58.7 |
| D3 Davidson | 37.9 | 61.7 | **92.9** | 50.4 |
| D4 HatEval | 33.7 | 48.9 | 62.9 | **46.8** |

## RoBERTa: cross-dataset macro-F1 (rows = trained on, columns = tested on)

| Trained on ↓ / Tested on → | D1 Cyberbullying | D2 HateXplain | D3 Davidson | D4 HatEval |
|---|---|---|---|---|
| D1 Cyberbullying | **84.1** | 48.6 | 74.4 | 41.5 |
| D2 HateXplain | 33.9 | **79.4** | 52.7 | 66.8 |
| D3 Davidson | 41.7 | 60.4 | **94.3** | 51.8 |
| D4 HatEval | 32.7 | 54.8 | 72.6 | **42.8** |

## BERTweet: cross-dataset macro-F1 (rows = trained on, columns = tested on)

| Trained on ↓ / Tested on → | D1 Cyberbullying | D2 HateXplain | D3 Davidson | D4 HatEval |
|---|---|---|---|---|
| D1 Cyberbullying | **85.2** | 48.5 | 72.7 | 39.9 |
| D2 HateXplain | 35.8 | **80.3** | 56.4 | 70.3 |
| D3 Davidson | 43.1 | 64.0 | **94.9** | 51.8 |
| D4 HatEval | 31.5 | 55.5 | 63.1 | **53.4** |

## HateBERT: cross-dataset macro-F1 (rows = trained on, columns = tested on)

| Trained on ↓ / Tested on → | D1 Cyberbullying | D2 HateXplain | D3 Davidson | D4 HatEval |
|---|---|---|---|---|
| D1 Cyberbullying | **83.1** | 50.2 | 72.3 | 39.3 |
| D2 HateXplain | 37.7 | **78.8** | 49.7 | 66.8 |
| D3 Davidson | 41.7 | 63.9 | **94.0** | 51.4 |
| D4 HatEval | 32.9 | 55.0 | 65.7 | **49.1** |

## Generalization gap

| Model | Mean in-domain | Mean cross-dataset | Gap | Cyberbullying → hate (mean) | Hate → cyberbullying (mean) |
|---|---|---|---|---|---|
| LR | 72.6 | 50.9 | 21.7 | 54.7 | 40.5 |
| SVM | 72.4 | 51.1 | 21.3 | 52.8 | 42.9 |
| RF | 69.6 | 47.3 | 22.3 | 47.2 | 38.7 |
| XGBoost | 72.1 | 50.5 | 21.6 | 55.0 | 37.1 |
| CNN | 72.8 | 49.9 | 22.9 | 51.0 | 37.6 |
| BiLSTM | 72.1 | 51.3 | 20.7 | 53.4 | 38.7 |
| BiLSTM + attention | 73.7 | 48.4 | 25.3 | 50.3 | 35.5 |
| RoBERTa | 75.1 | 52.7 | 22.5 | 54.9 | 36.1 |
| BERTweet | 78.4 | 52.7 | 25.7 | 53.7 | 36.8 |
| HateBERT | 76.3 | 52.2 | 24.1 | 53.9 | 37.4 |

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
| CNN (best single → unseen) | 41.4 | 60.8 | 72.0 | 59.9 |
| CNN (merged 3 → unseen) | 37.6 ± 1.9 | 57.3 ± 0.4 | 59.3 ± 2.0 | 49.4 ± 1.6 |
| CNN (all 4, seen) | 77.7 ± 0.2 | 72.6 ± 0.7 | 88.3 ± 0.6 | 40.0 ± 0.3 |
| BiLSTM (best single → unseen) | 39.4 | 61.7 | 73.3 | 60.0 |
| BiLSTM (merged 3 → unseen) | 38.8 ± 1.0 | 58.8 ± 1.1 | 63.2 ± 3.5 | 50.6 ± 1.4 |
| BiLSTM (all 4, seen) | 77.8 ± 0.6 | 73.4 ± 0.6 | 88.8 ± 0.5 | 39.2 ± 0.3 |
| BiLSTM + attention (best single → unseen) | 37.9 | 61.7 | 63.5 | 58.7 |
| BiLSTM + attention (merged 3 → unseen) | 37.5 ± 1.5 | 56.7 ± 0.8 | 59.9 ± 2.8 | 50.3 ± 0.9 |
| BiLSTM + attention (all 4, seen) | 77.6 ± 0.9 | 73.7 ± 0.5 | 88.7 ± 0.3 | 39.2 ± 0.8 |
| RoBERTa (best single → unseen) | 41.7 | 60.4 | 74.4 | 66.8 |
| RoBERTa (merged 3 → unseen) | 38.5 ± 0.8 | 57.6 ± 0.1 | 66.7 ± 0.8 | 44.8 ± 0.9 |
| RoBERTa (all 4, seen) | 83.2 ± 0.2 | 78.4 ± 0.4 | 90.3 ± 0.4 | 41.5 ± 0.5 |
| BERTweet (best single → unseen) | 43.1 | 64.0 | 72.7 | 70.3 |
| BERTweet (merged 3 → unseen) | 38.6 ± 0.7 | 59.6 ± 0.6 | 66.3 ± 0.9 | 41.7 ± 0.7 |
| BERTweet (all 4, seen) | 84.4 ± 0.3 | 79.0 ± 0.1 | 91.4 ± 0.3 | 43.2 ± 1.0 |
| HateBERT (best single → unseen) | 41.7 | 63.9 | 72.3 | 66.8 |
| HateBERT (merged 3 → unseen) | 39.2 ± 1.6 | 60.7 ± 0.3 | 64.3 ± 0.3 | 48.2 ± 2.7 |
| HateBERT (all 4, seen) | 82.6 ± 0.3 | 77.8 ± 0.5 | 90.0 ± 0.7 | 40.1 ± 0.8 |
