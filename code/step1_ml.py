"""Step 1 (final): classical ML baselines on all 9 training settings.

Models: LR, linear SVM, Random Forest, XGBoost on TF-IDF features (word 1-2 grams + char 2-5 grams).
LR and SVM pick C on the validation set; RF and XGBoost use fixed settings.
Data loading, cleaning and splits are the same as Steps 2-3 (imported from step2_dl.py).

Usage: python step1_ml.py   (INPUT_ROOT = folder with the datasets, OUT_DIR = where results go)
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step2_dl as common  # noqa: E402  same clean(), loaders and splits as the DL notebook

OUT_DIR = os.environ.get("OUT_DIR", ".")
MODELS = os.environ.get("MODELS", "lr,svm,rf,xgb").split(",")
SEED = 42


def featurize(train_texts, other_texts, small=False):
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           max_features=30_000 if small else 100_000)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
                           max_features=30_000 if small else 200_000)
    Xtr = hstack([word.fit_transform(train_texts), char.fit_transform(train_texts)]).tocsr()
    others = [hstack([word.transform(t), char.transform(t)]).tocsr() for t in other_texts]
    return Xtr, others


def fit(name, Xtr, ytr, Xva, yva):
    if name in ("lr", "svm"):
        best = None
        for C in [0.25, 0.5, 1, 2, 4]:
            m = (LogisticRegression(C=C, max_iter=3000, class_weight="balanced") if name == "lr"
                 else LinearSVC(C=C / 4, class_weight="balanced", max_iter=5000))
            m.fit(Xtr, ytr)
            f1 = f1_score(yva, m.predict(Xva), average="macro")
            if best is None or f1 > best[0]:
                best = (f1, m, C)
        return best[1], best[0], f"C={best[2] if name == 'lr' else best[2] / 4}"
    if name == "rf":
        m = RandomForestClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=2,
                                   class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
    else:
        pos = ytr.mean()
        m = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, subsample=0.8,
                          colsample_bytree=0.5, tree_method="hist", n_jobs=-1, random_state=SEED,
                          scale_pos_weight=(1 - pos) / pos, eval_metric="logloss")
    m.fit(Xtr, ytr)
    return m, f1_score(yva, m.predict(Xva), average="macro"), "fixed"


def main():
    data = common.load_all()
    names = list(data)
    for n, d in data.items():
        print(f"{n:14s} train={len(d['train']):6d} val={len(d['validation']):5d} "
              f"test={len(d['test']):5d} abusive={d['train']['y'].mean():.1%}", flush=True)
    os.makedirs(os.path.join(OUT_DIR, "preds"), exist_ok=True)
    res_path = os.path.join(OUT_DIR, "results_step1_ml.csv")
    done = set()
    if os.path.exists(res_path):
        old = pd.read_csv(res_path)
        n_rows = old.groupby(["model", "setting", "train_on"]).size()
        done = set(n_rows[n_rows >= 4].index)
    for setting, train_on in common.runs(names):
        key2 = "+".join(train_on)
        todo = [m for m in MODELS if (m, setting, key2) not in done]
        if not todo:
            continue
        tr = common.merge(data, train_on, "train")
        va = common.merge(data, train_on, "validation")
        tests = [data[t]["test"]["text"] for t in names]
        feats = {}
        for small in sorted({m in ("rf", "xgb") for m in todo}):
            feats[small] = featurize(tr["text"], [va["text"]] + tests, small=small)
        for name in todo:
            t0 = time.time()
            Xtr, others = feats[name in ("rf", "xgb")]
            model, val_f1, info = fit(name, Xtr, tr["y"].values, others[0], va["y"].values)
            rows = []
            for tgt, Xte in zip(names, others[1:]):
                y = data[tgt]["test"]["y"].values
                pred = model.predict(Xte).astype(np.int8)
                np.save(os.path.join(OUT_DIR, "preds", f"{name}__{setting}__{key2}__{tgt}__{SEED}.npy"), pred)
                rows.append({"model": name, "setting": setting, "train_on": key2, "test_on": tgt,
                             "in_training": tgt in train_on, "seed": SEED,
                             "macro_f1": f1_score(y, pred, average="macro"),
                             "accuracy": accuracy_score(y, pred), "val_macro_f1": val_f1,
                             "settings": info, "train_size": len(tr), "minutes": (time.time() - t0) / 60})
            pd.DataFrame(rows).to_csv(res_path, mode="a", header=not os.path.exists(res_path), index=False)
            print(f"{name:4s} {setting:6s} {key2:45s} {(time.time() - t0) / 60:5.1f} min  val F1 {val_f1:.3f}",
                  flush=True)
    print("finished:", res_path)


if __name__ == "__main__":
    main()
