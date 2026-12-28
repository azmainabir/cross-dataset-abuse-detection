# Significance tests (step 10)

Computed on the saved test predictions; no retraining. Macro-F1 in %.

## 1. Paired tests on the held-out dataset (LODO)

Δ = macro-F1(A) − macro-F1(B), mean over 3 seeds, with a 95% paired-bootstrap interval (2000 resamples of test posts). McNemar: number of seeds (of 3) with p < 0.05 after Holm correction over the 12 tests of each comparison.

| A vs B | Held-out dataset | Δ macro-F1 | 95% CI | McNemar significant seeds |
|---|---|---|---|---|
| Distilled a=0.8 vs BERTweet | Cyberbullying | +9.5 | [+8.9, +10.2] | 3/3 |
| Distilled a=0.8 vs BERTweet | HateXplain | +9.8 | [+7.6, +12.2] | 3/3 |
| Distilled a=0.8 vs BERTweet | Davidson | +8.9 | [+7.6, +10.2] | 3/3 |
| Distilled a=0.8 vs BERTweet | HatEval | +18.4 | [+16.8, +20.2] | 3/3 |
| Distilled a=0.5 vs BERTweet | Cyberbullying | +5.4 | [+4.9, +5.9] | 3/3 |
| Distilled a=0.5 vs BERTweet | HateXplain | +8.8 | [+7.0, +10.7] | 3/3 |
| Distilled a=0.5 vs BERTweet | Davidson | +11.2 | [+10.0, +12.3] | 3/3 |
| Distilled a=0.5 vs BERTweet | HatEval | +17.0 | [+15.3, +18.6] | 3/3 |
| Emotion-MTL vs BERTweet | Cyberbullying | +0.2 | [-0.1, +0.4] | 2/3 |
| Emotion-MTL vs BERTweet | HateXplain | -0.6 | [-1.5, +0.3] | 0/3 |
| Emotion-MTL vs BERTweet | Davidson | +0.6 | [+0.0, +1.2] | 0/3 |
| Emotion-MTL vs BERTweet | HatEval | +0.1 | [-0.5, +0.6] | 0/3 |
| RG-MST vs BERTweet | Cyberbullying | -1.1 | [-1.5, -0.8] | 2/3 |
| RG-MST vs BERTweet | Davidson | +0.9 | [+0.2, +1.7] | 1/3 |
| RG-MST vs BERTweet | HatEval | +1.6 | [+0.9, +2.3] | 1/3 |
| RG-MST vs RG-MST random | Cyberbullying | -1.5 | [-1.8, -1.1] | 3/3 |
| RG-MST vs RG-MST random | Davidson | +0.7 | [-0.0, +1.5] | 1/3 |
| RG-MST vs RG-MST random | HatEval | -1.6 | [-2.2, -0.9] | 1/3 |
| Distilled a=0.8 vs Qwen 0-shot | Cyberbullying | -0.4 | [-1.1, +0.2] | 3/3 |
| Distilled a=0.8 vs Qwen 0-shot | HateXplain | -1.2 | [-2.9, +0.5] | 1/3 |
| Distilled a=0.8 vs Qwen 0-shot | Davidson | +8.0 | [+6.9, +9.0] | 3/3 |
| Distilled a=0.8 vs Qwen 0-shot | HatEval | -4.8 | [-6.1, -3.6] | 3/3 |
| BERTweet vs Qwen 0-shot | Cyberbullying | -10.0 | [-10.8, -9.1] | 3/3 |
| BERTweet vs Qwen 0-shot | HateXplain | -11.0 | [-13.5, -8.6] | 3/3 |
| BERTweet vs Qwen 0-shot | Davidson | -0.9 | [-2.5, +0.7] | 3/3 |
| BERTweet vs Qwen 0-shot | HatEval | -23.2 | [-25.0, -21.4] | 3/3 |

## Friedman test: Cross-dataset (12 off-diagonal cells, mean over seeds)

k = 10 methods, N = 12 blocks. χ² = 28.3, p = 0.00085. Nemenyi critical difference (α = 0.05) = 3.91 ranks.

| Method | Mean rank (1 = best) |
|---|---|
| BERTweet | 4.08 |
| HateBERT | 4.25 |
| RoBERTa | 4.33 |
| LR | 4.67 |
| BiLSTM | 4.75 |
| SVM | 5.08 |
| XGBoost | 5.17 |
| CNN | 6.33 |
| BiLSTM+att | 7.83 |
| RF | 8.50 |

## Friedman test: Unseen dataset (LODO; 4 held-out datasets x 3 seeds)

k = 14 methods, N = 12 blocks. χ² = 93.1, p = 3.6e-14. Nemenyi critical difference (α = 0.05) = 5.73 ranks.

| Method | Mean rank (1 = best) |
|---|---|
| Distilled a=0.8 | 1.83 |
| Qwen 0-shot | 1.83 |
| Distilled a=0.5 | 2.50 |
| HateBERT | 7.08 |
| BiLSTM | 7.42 |
| BERTweet | 8.25 |
| Emotion-MTL | 8.33 |
| SVM | 8.33 |
| XGBoost | 8.67 |
| LR | 8.92 |
| RoBERTa | 8.92 |
| BiLSTM+att | 10.17 |
| CNN | 10.42 |
| RF | 12.33 |

Deterministic methods (ML, LLMs) have one run; in Friedman 2 their score is repeated for each seed block.
