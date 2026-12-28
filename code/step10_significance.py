"""Step 10: significance tests on the saved test predictions (CPU, no training).

1. Paired tests on each held-out dataset (LODO), method A vs method B, same test posts:
   - McNemar test (exact binomial) on which posts each method gets right, per seed; Holm correction.
   - Paired bootstrap (2,000 resamples of test posts) of the macro-F1 difference, averaged over seeds,
     giving a 95% confidence interval.
2. Friedman test + Nemenyi critical difference over many models:
   - cross-dataset: 10 trained models x 12 off-diagonal (train, test) cells (mean over seeds);
   - unseen datasets: 14 methods x 12 blocks (4 held-out datasets x 3 seeds).

Run: INPUT_ROOT=/mnt/project-files/datasets python3 step10_significance.py
Writes significance_*.csv and significance_summary.md to OUT_DIR (default results/step10_significance).
"""
import glob
import os
import sys

os.environ.setdefault("INPUT_ROOT", "/mnt/project-files/datasets")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step3_transformers import load_all  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

R = "/mnt/project-files/results"
OUT = os.environ.get("SIG_OUT", os.path.join(R, "step10_significance"))
SEEDS = [42, 43, 44]
NAMES = ["Cyberbullying", "HateXplain", "Davidson", "HatEval"]
N_BOOT = 2000

PRED_DIRS = {  # model prefix -> preds folder
    "lr": "step1_ml", "svm": "step1_ml", "rf": "step1_ml", "xgb": "step1_ml",
    "cnn": "step2_dl", "bilstm": "step2_dl", "bilstm_att": "step2_dl",
    "roberta": "step3_transformers/roberta", "bertweet": "step3_transformers/bertweet",
    "hatebert": "step3_transformers/hatebert", "emotion_mtl": "step5_emotion",
    "rgmst_lam0.5": "step4_rgmst", "rgmst_rand0.5": "step4_rgmst",
    "distill_a0.5": "step7_distill", "distill_a0.8": "step7_distill",
    "qwen_0shot": "step6_llm", "qwen_5shot": "step6_llm",
    "olmo_0shot": "step9_llm_robust",
}
LABEL = {"lr": "LR", "svm": "SVM", "rf": "RF", "xgb": "XGBoost", "cnn": "CNN", "bilstm": "BiLSTM",
         "bilstm_att": "BiLSTM+att", "roberta": "RoBERTa", "bertweet": "BERTweet", "hatebert": "HateBERT",
         "emotion_mtl": "Emotion-MTL", "rgmst_lam0.5": "RG-MST", "rgmst_rand0.5": "RG-MST random",
         "distill_a0.5": "Distilled a=0.5", "distill_a0.8": "Distilled a=0.8",
         "qwen_0shot": "Qwen 0-shot", "qwen_5shot": "Qwen 5-shot", "olmo_0shot": "OLMo-2 0-shot"}


def pred(model, setting, target, seed, train=None):
    """Saved predictions for one run. LLMs have one run (seed 0); ML has seed 42 only."""
    d = os.path.join(R, PRED_DIRS[model], "preds")
    if model.startswith(("qwen", "olmo")):
        pat = f"{model}__no_training__none__{target}__0.npy"
    else:
        tr = train if train else "*"
        pat = f"{model}__{setting}__{tr}__{target}__{seed}.npy"
    hits = [h for h in glob.glob(os.path.join(d, pat)) if not h.endswith("_pyes.npy")]
    if setting == "lodo" and train is None:  # held-out run only: target not among training sets
        hits = [h for h in hits if target not in os.path.basename(h).split("__")[2].split("+")]
    if not hits and seed != 42 and model in ("lr", "svm", "rf", "xgb"):
        return pred(model, setting, target, 42, train)  # deterministic: one seed only
    if len(hits) != 1:
        raise FileNotFoundError(f"{pat}: {len(hits)} files")
    return np.load(hits[0]).astype(int)


def f1(y, p):
    """Binary macro-F1 (same as sklearn's average="macro"), fast enough for bootstrapping."""
    tp = np.sum((p == 1) & (y == 1))
    fp = np.sum((p == 1) & (y == 0))
    fn = np.sum((p == 0) & (y == 1))
    tn = len(y) - tp - fp - fn
    f_pos = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    f_neg = 2 * tn / (2 * tn + fn + fp) if tn + fn + fp else 0.0
    return (f_pos + f_neg) / 2


def mcnemar(y, a, b):
    ra, rb = a == y, b == y
    n01 = int((ra & ~rb).sum())  # A right, B wrong
    n10 = int((~ra & rb).sum())
    p = stats.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


def holm(ps):
    ps = np.asarray(ps)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def boot_diff(y, preds_a, preds_b, rng):
    """95% CI of mean-over-seeds macro-F1(A) - macro-F1(B), resampling test posts."""
    n = len(y)
    obs = np.mean([f1(y, a) for a in preds_a]) - np.mean([f1(y, b) for b in preds_b])
    diffs = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        diffs.append(np.mean([f1(y[i], a[i]) for a in preds_a]) - np.mean([f1(y[i], b[i]) for b in preds_b]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs, lo, hi, float(np.mean(np.array(diffs) <= 0))


def paired_tests(ys):
    rng = np.random.default_rng(0)
    pairs = [("distill_a0.8", "bertweet"), ("distill_a0.5", "bertweet"), ("emotion_mtl", "bertweet"),
             ("rgmst_lam0.5", "bertweet"), ("rgmst_lam0.5", "rgmst_rand0.5"),
             ("distill_a0.8", "qwen_0shot"), ("bertweet", "qwen_0shot")]
    rows = []
    for a, b in pairs:
        for tgt in NAMES:
            if a.startswith("rgmst") and tgt == "HateXplain":
                continue  # RG-MST needs HateXplain in training
            y = ys[tgt]
            pa = [pred(a, "lodo", tgt, s) for s in SEEDS]
            pb = [pred(b, "lodo", tgt, s) for s in SEEDS]
            obs, lo, hi, p_boot = boot_diff(y, pa, pb, rng)
            for s, x, z in zip(SEEDS, pa, pb):
                n01, n10, p = mcnemar(y, x, z)
                rows.append({"A": LABEL[a], "B": LABEL[b], "test_on": tgt, "seed": s,
                             "f1_A": f1(y, x) * 100, "f1_B": f1(y, z) * 100,
                             "A_right_B_wrong": n01, "B_right_A_wrong": n10, "mcnemar_p": p,
                             "boot_diff": obs * 100, "boot_lo": lo * 100, "boot_hi": hi * 100})
            print(f"  {LABEL[a]} vs {LABEL[b]} on {tgt}: diff {obs*100:+.1f} [{lo*100:+.1f}, {hi*100:+.1f}]")
    df = pd.DataFrame(rows)
    df["mcnemar_p_holm"] = df.groupby(["A", "B"])["mcnemar_p"].transform(holm)
    return df


def friedman(table, title):
    """table: rows = blocks, columns = methods (higher is better)."""
    k, n = table.shape[1], table.shape[0]
    chi2, p = stats.friedmanchisquare(*[table[c].values for c in table.columns])
    ranks = table.rank(axis=1, ascending=False).mean().sort_values()
    q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    return {"title": title, "k": k, "N": n, "chi2": chi2, "p": p, "cd": cd, "ranks": ranks}


def main():
    os.makedirs(OUT, exist_ok=True)
    data = load_all()
    ys = {t: data[t]["test"]["y"].values for t in NAMES}

    # sanity check: saved predictions must reproduce the reported macro-F1
    chk = pd.read_csv(os.path.join(R, "step7_distill/results_step7_distill.csv"))
    r = chk[(chk.model == "distill_a0.8") & ~chk.in_training].iloc[0]
    assert abs(f1(ys[r.test_on], pred("distill_a0.8", "lodo", r.test_on, r.seed)) - r.macro_f1) < 1e-6
    b = pd.read_csv(os.path.join(R, "step1_ml/results_step1_ml.csv")).iloc[0]
    assert abs(f1(ys[b.test_on], pred(b.model, b.setting, b.test_on, b.seed, b.train_on)) - b.macro_f1) < 1e-6
    print("predictions line up with the result files")

    print("Paired tests on unseen datasets")
    pt = paired_tests(ys)
    pt.to_csv(os.path.join(OUT, "significance_paired.csv"), index=False)

    # Friedman 1: cross-dataset cells, 10 trained models
    trained = ["lr", "svm", "rf", "xgb", "cnn", "bilstm", "bilstm_att", "roberta", "bertweet", "hatebert"]
    cells = [(s, t) for s in NAMES for t in NAMES if s != t]
    cross = pd.DataFrame({LABEL[m]: [np.mean([f1(ys[t], pred(m, "single", t, sd, s)) for sd in SEEDS]) * 100
                                     for s, t in cells] for m in trained})
    fr1 = friedman(cross, "Cross-dataset (12 off-diagonal cells, mean over seeds)")

    # Friedman 2: unseen dataset in LODO, 14 methods, blocks = held-out dataset x seed
    methods = trained + ["emotion_mtl", "distill_a0.5", "distill_a0.8", "qwen_0shot"]
    blocks = [(t, s) for t in NAMES for s in SEEDS]
    unseen = pd.DataFrame({LABEL[m]: [f1(ys[t], pred(m, "lodo", t, s)) * 100 for t, s in blocks]
                           for m in methods})
    fr2 = friedman(unseen, "Unseen dataset (LODO; 4 held-out datasets x 3 seeds)")

    lines = ["# Significance tests (step 10)", "",
             "Computed on the saved test predictions; no retraining. Macro-F1 in %.", ""]
    lines += ["## 1. Paired tests on the held-out dataset (LODO)", "",
              "Δ = macro-F1(A) − macro-F1(B), mean over 3 seeds, with a 95% paired-bootstrap interval "
              f"({N_BOOT} resamples of test posts). McNemar: number of seeds (of 3) with p < 0.05 "
              "after Holm correction over the 12 tests of each comparison.", "",
              "| A vs B | Held-out dataset | Δ macro-F1 | 95% CI | McNemar significant seeds |",
              "|---|---|---|---|---|"]
    for (a, bb, t), g in pt.groupby(["A", "B", "test_on"], sort=False):
        r0 = g.iloc[0]
        sig = int((g.mcnemar_p_holm < 0.05).sum())
        lines.append(f"| {a} vs {bb} | {t} | {r0.boot_diff:+.1f} | [{r0.boot_lo:+.1f}, {r0.boot_hi:+.1f}] | {sig}/3 |")
    for fr in (fr1, fr2):
        lines += ["", f"## Friedman test: {fr['title']}", "",
                  f"k = {fr['k']} methods, N = {fr['N']} blocks. χ² = {fr['chi2']:.1f}, p = {fr['p']:.2g}. "
                  f"Nemenyi critical difference (α = 0.05) = {fr['cd']:.2f} ranks.", "",
                  "| Method | Mean rank (1 = best) |", "|---|---|"]
        lines += [f"| {m} | {v:.2f} |" for m, v in fr["ranks"].items()]
    lines += ["", "Deterministic methods (ML, LLMs) have one run; in Friedman 2 their score is repeated "
              "for each seed block."]
    open(os.path.join(OUT, "significance_summary.md"), "w").write("\n".join(lines) + "\n")
    cross.assign(cell=[f"{s}->{t}" for s, t in cells]).to_csv(os.path.join(OUT, "friedman_cross.csv"), index=False)
    unseen.assign(block=[f"{t}-{s}" for t, s in blocks]).to_csv(os.path.join(OUT, "friedman_unseen.csv"), index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
