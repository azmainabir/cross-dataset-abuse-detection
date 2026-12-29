# Cross-Dataset Generalization of Cyberbullying and Hate Speech Detection

Code, word lists and results for the paper

> Md. T. Chowdhury, A. T. Abir, H. T. Surovi, and A. C. Chhoton. "Cross-Dataset Generalization of Cyberbullying and Hate Speech Detection: A Comparative Evaluation of Machine Learning, Deep Learning, and LLM." ICEEICT 2027, MIST, Dhaka, Bangladesh.

## Datasets (not redistributed here; download from the original sources)

| ID | Dataset | Source |
|---|---|---|
| D1 | Cyberbullying tweets (Wang et al., 2020) | Kaggle `andrewmvd/cyberbullying-classification` |
| D2 | HateXplain (Mathew et al., 2021) | github.com/hate-alert/HateXplain |
| D3 | Davidson et al. (2017) | github.com/t-davidson/hate-speech-and-offensive-language |
| D4 | HatEval 2019, English (Basile et al., 2019) | SemEval-2019 Task 5 |
| D5 | YouTube cyberbullying (Dadvar et al., 2014) | Kaggle `saurabhshahane/cyberbullying-dataset`, file `youtube_parsed_dataset.csv` (CC BY 4.0) |

D1, D3 and D5 use a stratified 70/10/20 split with seed 42 (see `code/step1_ml.py` and `code/step13_youtube_classical.py`); D2 and D4 keep their official splits. The exact D5 split is in `data_splits/`.

## Contents

- `word_lists/masking_word_lists.txt` — the 89 profanity terms and 100 identity terms used in the masking test (whole-word match, case-insensitive, optional s/es/ed/ing).
- `code/` — scripts for each step: classical models (`step1_ml.py`), CNN/BiLSTM (`step2_dl.py`), transformers (`step3_transformers.py`), zero-shot LLMs (`step6_llm.py`, `step9_llm_robust.py`), masking test (`step8_masking.py`), the second cyberbullying dataset (`step13_*`), and the extra analyses and table scripts used for the paper (`extra_analyses/`, `revision_tables.py`). GPU steps were run on Kaggle (T4); paths starting with `/kaggle/` or `data/` must be changed to your own copies of the data.
- `results/` — result tables (CSV) and the saved test-set predictions (`preds/*.npy`) behind every table and figure in the paper.

## Main results (macro-F1, %)

- Every trained model loses 21–26 points on datasets it was not trained on.
- Transfer between cyberbullying and hate speech depends on the dataset: Twitter D1 → hate 47–55 vs. hate → D1 36–43 macro-F1, a gap that largely disappears in balanced accuracy (class balance); YouTube D5 → hate 32–33 vs. hate → D5 49–51, a gap that remains in balanced accuracy.
- Hiding profanity lowers in-domain BERTweet macro-F1 by 19.0 points, against 0.3 for random words.
- Zero-shot Qwen2.5-7B and OLMo-2-7B beat every merged trained model on unseen data by 6 to 13 points on average.
