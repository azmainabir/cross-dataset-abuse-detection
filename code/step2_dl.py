"""Step 2: deep learning baselines (CNN, BiLSTM, BiLSTM + attention) with GloVe.

Runs every training setting of the study on the 4 English datasets:
  single  : train on one dataset, test on all 4   (settings A + B, the 4x4 matrix)
  lodo    : train on 3 merged datasets, test on all 4 (setting C; held-out one is the key number)
  all     : train on all 4 merged, test on all 4  (setting D)

Results are appended to results_step2_dl.csv after every training run, so a
restarted notebook skips the runs that are already finished.
Test-set predictions are saved in preds/ for the significance tests later.
"""
import glob
import html
import os
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

INPUT_ROOT = os.environ.get("INPUT_ROOT", "/kaggle/input")
OUT_DIR = os.environ.get("OUT_DIR", "/kaggle/working")
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,43,44").split(",")]
MODELS = os.environ.get("MODELS", "cnn,bilstm,bilstm_att").split(",")
MAX_LEN = 64
MAX_VOCAB = 50_000
EPOCHS = int(os.environ.get("EPOCHS", "10"))
PATIENCE = 2
BATCH = 128
SPLIT_SEED = 42  # fixed data split, same as Step 1; do not change
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- data
def clean(text):
    text = html.unescape(str(text))
    text = re.sub(r"https?://\S+", " <url> ", text)
    text = re.sub(r"@\w+", " <user> ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def find(name):
    hits = glob.glob(os.path.join(INPUT_ROOT, "**", name), recursive=True)
    return sorted(hits)[0] if hits else None


def load_split(prefix, label_col):
    out = {}
    for split in ["train", "validation", "test"]:
        path = find(f"{prefix}_{split}.csv")
        if path is None:
            raise FileNotFoundError(f"{prefix}_{split}.csv not found under {INPUT_ROOT}. "
                                    "Did you add the project datasets as notebook input?")
        df = pd.read_csv(path)
        out[split] = pd.DataFrame({"text": df["text"].map(clean), "y": df[label_col].astype(int)})
    return out


def load_cyberbullying():
    path = find("cyberbullying_tweets.csv")
    if path is None:
        raise FileNotFoundError("cyberbullying_tweets.csv not found. Add the Kaggle dataset "
                                "'andrewmvd/cyberbullying-classification' as notebook input.")
    df = pd.read_csv(path)
    # 1,509 tweets appear with both a bullying and a not-bullying label: drop them, then duplicates
    is_cb = df["cyberbullying_type"] != "not_cyberbullying"
    conflict = is_cb.groupby(df["tweet_text"]).transform("nunique") > 1
    df = df[~conflict].drop_duplicates("tweet_text")
    df = pd.DataFrame({"text": df["tweet_text"].map(clean),
                       "y": (df["cyberbullying_type"] != "not_cyberbullying").astype(int)})
    train, rest = train_test_split(df, test_size=0.3, stratify=df["y"], random_state=SPLIT_SEED)
    val, test = train_test_split(rest, test_size=2 / 3, stratify=rest["y"], random_state=SPLIT_SEED)
    return {"train": train, "validation": val, "test": test}


def load_all():
    return {
        "Cyberbullying": load_cyberbullying(),
        "HateXplain": load_split("hatexplain", "binary_label"),
        "Davidson": load_split("davidson", "binary_label"),
        "HatEval": load_split("hateval", "label"),
    }


def merge(data, names, split):
    return pd.concat([data[n][split] for n in names], ignore_index=True)


# ---------------------------------------------------------------- text -> ids
TOKEN_RE = re.compile(r"<url>|<user>|[a-z0-9']+|[^\sa-z0-9]")


def tokenize(text):
    return TOKEN_RE.findall(text)


def build_vocab(texts):
    counts = Counter(tok for t in texts for tok in tokenize(t))
    itos = ["<pad>", "<unk>"] + [w for w, c in counts.most_common(MAX_VOCAB) if c >= 2]
    return {w: i for i, w in enumerate(itos)}


def encode(texts, vocab):
    ids = np.zeros((len(texts), MAX_LEN), dtype=np.int64)
    for i, t in enumerate(texts):
        toks = [vocab.get(w, 1) for w in tokenize(t)][:MAX_LEN]
        ids[i, :len(toks)] = toks
    return torch.from_numpy(ids)


GLOVE = None


def load_glove():
    """Read GloVe Twitter vectors once (200d preferred, any glove*.txt as fallback)."""
    global GLOVE
    if GLOVE is not None:
        return GLOVE
    path = (find("glove.twitter.27B.200d.txt") or find("glove.twitter.27B.100d.txt")
            or find("glove.twitter*.txt") or find("glove*.txt"))
    if path is None:
        print("[warning] no GloVe file found, using random embeddings")
        GLOVE = ({}, 200)
        return GLOVE
    vecs = {}
    with open(path, encoding="utf8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) > 10:
                vecs[parts[0]] = np.asarray(parts[1:], dtype=np.float32)
    dim = len(next(iter(vecs.values())))
    print(f"GloVe: {len(vecs):,} vectors, dim {dim}, from {path}")
    GLOVE = (vecs, dim)
    return GLOVE


def embedding_matrix(vocab):
    vecs, dim = load_glove()
    rng = np.random.default_rng(0)
    mat = rng.normal(0, 0.1, (len(vocab), dim)).astype(np.float32)
    mat[0] = 0
    glove_alias = {"<user>": "<user>", "<url>": "<url>"}
    hit = 0
    for w, i in vocab.items():
        v = vecs.get(glove_alias.get(w, w))
        if v is not None:
            mat[i] = v
            hit += 1
    return torch.from_numpy(mat), hit / max(len(vocab), 1)


# ---------------------------------------------------------------- models
class KimCNN(nn.Module):
    def __init__(self, emb, n_filters=100, sizes=(3, 4, 5)):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(emb, freeze=False, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb.shape[1], n_filters, k) for k in sizes])
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(n_filters * len(sizes), 2)

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        h = [F.relu(c(e)).max(dim=2).values for c in self.convs]
        return self.out(self.drop(torch.cat(h, dim=1)))


class BiLSTM(nn.Module):
    def __init__(self, emb, hidden=128, attention=False):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(emb, freeze=False, padding_idx=0)
        self.lstm = nn.LSTM(emb.shape[1], hidden, batch_first=True, bidirectional=True)
        self.attention = attention
        if attention:
            self.att = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(2 * hidden, 2)

    def forward(self, x):
        mask = x != 0
        h, _ = self.lstm(self.emb(x))
        if self.attention:
            scores = self.att(h).squeeze(-1).masked_fill(~mask, -1e9)
            pooled = (torch.softmax(scores, dim=1).unsqueeze(-1) * h).sum(1)
        else:
            pooled = h.masked_fill(~mask.unsqueeze(-1), -1e9).max(dim=1).values
        return self.out(self.drop(pooled))


def make_model(name, emb):
    if name == "cnn":
        return KimCNN(emb)
    if name == "bilstm":
        return BiLSTM(emb)
    if name == "bilstm_att":
        return BiLSTM(emb, attention=True)
    raise ValueError(name)


# ---------------------------------------------------------------- train / eval
def predict(model, X):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            out.append(model(X[i:i + 512].to(DEVICE)).argmax(1).cpu())
    return torch.cat(out).numpy()


def train_one(name, train_df, val_df, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    vocab = build_vocab(train_df["text"])
    emb, coverage = embedding_matrix(vocab)
    model = make_model(name, emb).to(DEVICE)
    Xtr, ytr = encode(train_df["text"].tolist(), vocab), torch.tensor(train_df["y"].values)
    Xva, yva = encode(val_df["text"].tolist(), vocab), val_df["y"].values
    counts = np.bincount(ytr.numpy(), minlength=2)
    weight = torch.tensor(len(ytr) / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, bad, epochs_run = -1, None, 0, 0
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            loss = F.cross_entropy(model(Xtr[idx].to(DEVICE)), ytr[idx].to(DEVICE), weight=weight)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        epochs_run = epoch + 1
        f1 = f1_score(yva, predict(model, Xva), average="macro")
        if f1 > best:
            best, bad = f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, vocab, best, epochs_run, coverage


def runs(names):
    out = [("single", [n]) for n in names]
    out += [("lodo", [m for m in names if m != n]) for n in names]
    out.append(("all", list(names)))
    return out


def main():
    print("device:", DEVICE)
    data = load_all()
    names = list(data)
    for n, d in data.items():
        print(f"{n:14s} train={len(d['train']):6d} val={len(d['validation']):5d} "
              f"test={len(d['test']):5d} abusive={d['train']['y'].mean():.1%}")
    res_path = os.path.join(OUT_DIR, "results_step2_dl.csv")
    pred_dir = os.path.join(OUT_DIR, "preds")
    os.makedirs(pred_dir, exist_ok=True)
    done = set()
    if os.path.exists(res_path):
        prev = pd.read_csv(res_path)
        n_rows = prev.groupby(["model", "setting", "train_on", "seed"]).size()
        done = set(n_rows[n_rows >= 4].index)  # a run counts as done only with all 4 test rows
        keep = prev.set_index(["model", "setting", "train_on", "seed"]).index.isin(list(done))
        prev[keep].to_csv(res_path, index=False)  # drop rows of a run that was cut off
        print(f"resuming: {len(done)} training runs already finished")
    plan = [(m, s, tr, seed) for m in MODELS for s, tr in runs(names) for seed in SEEDS]
    print(f"{len(plan)} training runs in total")
    for k, (model_name, setting, train_on, seed) in enumerate(plan, 1):
        key = (model_name, setting, "+".join(train_on), seed)
        if key in done:
            continue
        t0 = time.time()
        model, vocab, val_f1, epochs_run, cov = train_one(
            model_name, merge(data, train_on, "train"), merge(data, train_on, "validation"), seed)
        rows = []
        for tgt in names:
            test = data[tgt]["test"]
            pred = predict(model, encode(test["text"].tolist(), vocab))
            np.save(os.path.join(pred_dir, f"{model_name}__{setting}__{key[2]}__{tgt}__{seed}.npy"),
                    pred.astype(np.int8))
            rows.append({"model": model_name, "setting": setting, "train_on": key[2], "test_on": tgt,
                         "in_training": tgt in train_on, "seed": seed,
                         "macro_f1": f1_score(test["y"], pred, average="macro"),
                         "accuracy": accuracy_score(test["y"], pred), "val_macro_f1": val_f1,
                         "epochs": epochs_run, "glove_coverage": cov,
                         "train_size": sum(len(data[n]["train"]) for n in train_on),
                         "minutes": (time.time() - t0) / 60})
        pd.DataFrame(rows).to_csv(res_path, mode="a", header=not os.path.exists(res_path), index=False)
        print(f"[{k}/{len(plan)}] {model_name} {setting} {key[2]} seed {seed}: "
              f"{(time.time() - t0) / 60:.1f} min, val F1 {val_f1:.3f}")
    print("finished, results in", res_path)


if __name__ == "__main__":
    main()
