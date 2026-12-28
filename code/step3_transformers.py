"""Step 3: fine-tune one transformer (RoBERTa, BERTweet or HateBERT) on every training setting.

Same 9 trainings as Step 2, each tested on all 4 test sets, 3 seeds:
  single : train on one dataset            (settings A + B, the 4x4 matrix)
  lodo   : train on 3 merged datasets      (setting C; the held-out dataset is the key number)
  all    : train on all 4 merged           (setting D)

Results are appended to results_step3_<model>.csv after every training run.
If Kaggle's time limit stops the notebook, add this notebook's previous Output as an
input and run it again: finished runs are read back and skipped.
"""
import glob
import html
import os
import re
import shutil
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

MODEL_KEY = os.environ.get("MODEL_KEY", "bertweet")  # roberta | bertweet | hatebert
HF_NAMES = {"roberta": "roberta-base", "bertweet": "vinai/bertweet-base", "hatebert": "GroNLP/hateBERT"}
INPUT_ROOT = os.environ.get("INPUT_ROOT", "/kaggle/input")
OUT_DIR = os.environ.get("OUT_DIR", "/kaggle/working")
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,43,44").split(",")]
EPOCHS = int(os.environ.get("EPOCHS", "3"))
LR = 2e-5
BATCH = 32
MAX_LEN = 128
SPLIT_SEED = 42                 # fixed data split, same as Steps 1-2; do not change
TIME_BUDGET_H = float(os.environ.get("TIME_BUDGET_H", "11"))  # stop starting new runs after this
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
START = time.time()


# ---------------------------------------------------------------- data (same as Step 2)
def clean(text):
    """Light cleaning for transformers: keep case, normalise users and links."""
    text = html.unescape(str(text))
    user, url = ("@USER", "HTTPURL") if MODEL_KEY == "bertweet" else ("@user", "http")
    text = re.sub(r"https?://\S+", f" {url} ", text)
    text = re.sub(r"@\w+", f" {user} ", text)
    text = re.sub(r"<user>", f" {user} ", text, flags=re.I)
    text = re.sub(r"<url>", f" {url} ", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def find(name, root=None):
    hits = glob.glob(os.path.join(root or INPUT_ROOT, "**", name), recursive=True)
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
    # split on the original row order, exactly as Steps 1-2 do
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


def runs(names):
    out = [("single", [n]) for n in names]
    out += [("lodo", [m for m in names if m != n]) for n in names]
    out.append(("all", list(names)))
    return out


# ---------------------------------------------------------------- model
def load_tokenizer_and_model(seed):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    name = HF_NAMES[MODEL_KEY]
    kwargs = {"normalization": True} if MODEL_KEY == "bertweet" else {}
    tok = AutoTokenizer.from_pretrained(name, use_fast=MODEL_KEY != "bertweet", **kwargs)
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
    return tok, model


def batches(tok, texts, labels, batch, shuffle, gen=None):
    order = torch.randperm(len(texts), generator=gen).tolist() if shuffle else range(len(texts))
    order = list(order)
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        enc = tok([texts[j] for j in idx], truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors="pt")
        y = torch.tensor([labels[j] for j in idx]) if labels is not None else None
        yield enc, y


def predict(model, tok, texts):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
        for enc, _ in batches(tok, texts, None, 128, shuffle=False):
            out.append(model(**{k: v.to(DEVICE) for k, v in enc.items()}).logits.argmax(-1).cpu())
    return torch.cat(out).numpy()


def train_one(train_df, val_df, seed):
    from transformers import get_linear_schedule_with_warmup
    np.random.seed(seed)
    tok, model = load_tokenizer_and_model(seed)
    model.to(DEVICE)
    texts, labels = train_df["text"].tolist(), train_df["y"].tolist()
    counts = np.bincount(labels, minlength=2)
    weight = torch.tensor(len(labels) / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=DEVICE)
    steps = EPOCHS * ((len(texts) + BATCH - 1) // BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch = -1, None, 0
    for epoch in range(EPOCHS):
        model.train()
        for enc, y in batches(tok, texts, labels, BATCH, shuffle=True, gen=gen):
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                logits = model(**{k: v.to(DEVICE) for k, v in enc.items()}).logits
                loss = F.cross_entropy(logits.float(), y.to(DEVICE), weight=weight)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        f1 = f1_score(val_df["y"], predict(model, tok, val_df["text"].tolist()), average="macro")
        print(f"    epoch {epoch + 1}: val macro-F1 {f1:.4f}")
        if f1 > best:
            best, best_epoch = f1, epoch + 1
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, tok, best, best_epoch


# ---------------------------------------------------------------- main loop
def main():
    print("model:", HF_NAMES[MODEL_KEY], "| device:", DEVICE)
    data = load_all()
    names = list(data)
    for n, d in data.items():
        print(f"{n:14s} train={len(d['train']):6d} val={len(d['validation']):5d} "
              f"test={len(d['test']):5d} abusive={d['train']['y'].mean():.1%}")
    res_name = f"results_step3_{MODEL_KEY}.csv"
    res_path = os.path.join(OUT_DIR, res_name)
    pred_dir = os.path.join(OUT_DIR, "preds")
    os.makedirs(pred_dir, exist_ok=True)
    # resume from a previous version's output, if it was added as input
    prev = find(res_name)
    if prev and not os.path.exists(res_path):
        shutil.copy(prev, res_path)
        for p in glob.glob(os.path.join(os.path.dirname(prev), "preds", "*.npy")):
            shutil.copy(p, pred_dir)
        print("copied earlier results from", prev)
    done = set()
    if os.path.exists(res_path):
        old = pd.read_csv(res_path)
        n_rows = old.groupby(["setting", "train_on", "seed"]).size()
        done = set(n_rows[n_rows >= 4].index)  # a run counts as done only with all 4 test rows
        keep = old.set_index(["setting", "train_on", "seed"]).index.isin(list(done))
        old[keep].to_csv(res_path, index=False)  # drop rows of a run that was cut off
        print(f"resuming: {len(done)} training runs already finished")
    plan = [(s, tr, seed) for seed in SEEDS for s, tr in runs(names)]
    print(f"{len(plan)} training runs in total")
    for k, (setting, train_on, seed) in enumerate(plan, 1):
        key = (setting, "+".join(train_on), seed)
        if key in done:
            continue
        if (time.time() - START) / 3600 > TIME_BUDGET_H:
            print(f"Stopping before the time limit. Run the notebook again with this Output added "
                  f"as input to finish the remaining {len(plan) - k + 1} runs.")
            break
        t0 = time.time()
        print(f"[{k}/{len(plan)}] {MODEL_KEY} {setting} {key[1]} seed {seed}")
        model, tok, val_f1, best_epoch = train_one(merge(data, train_on, "train"),
                                                   merge(data, train_on, "validation"), seed)
        rows = []
        for tgt in names:
            test = data[tgt]["test"]
            pred = predict(model, tok, test["text"].tolist())
            np.save(os.path.join(pred_dir, f"{MODEL_KEY}__{setting}__{key[1]}__{tgt}__{seed}.npy"),
                    pred.astype(np.int8))
            rows.append({"model": MODEL_KEY, "setting": setting, "train_on": key[1], "test_on": tgt,
                         "in_training": tgt in train_on, "seed": seed,
                         "macro_f1": f1_score(test["y"], pred, average="macro"),
                         "accuracy": accuracy_score(test["y"], pred), "val_macro_f1": val_f1,
                         "best_epoch": best_epoch,
                         "train_size": sum(len(data[n]["train"]) for n in train_on),
                         "minutes": (time.time() - t0) / 60})
        pd.DataFrame(rows).to_csv(res_path, mode="a", header=not os.path.exists(res_path), index=False)
        print(f"    done in {(time.time() - t0) / 60:.1f} min")
        del model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    print("finished, results in", res_path)


if __name__ == "__main__":
    main()
