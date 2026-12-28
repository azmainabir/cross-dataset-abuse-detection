"""Step 13 (camera-ready, ICEEICT 2027 reviewer #5): a second cyberbullying dataset and a second LLM.

D5 = YouTube cyberbullying corpus (Dadvar et al., 2014), file youtube_parsed_dataset.csv from the
public Kaggle dataset 'saurabhshahane/cyberbullying-dataset' (Elsafoury 2020 collection).
Same 70/10/20 stratified split, seed 42, as D1 (dup texts dropped).

Part A: BERTweet single-source on each of the 5 datasets (D1-D5) x 3 seeds = 15 trainings,
        every model tested on all 5 test sets -> results_step13_bertweet.csv, preds/
Part B: Qwen2.5-7B-Instruct and OLMo-2-7B-Instruct zero-shot on the YouTube test set
        -> results_step13_llm.csv, preds/
Same settings as Steps 3 and 6 (BERTweet: 3 epochs, lr 2e-5, batch 32, max 128 tokens;
LLM: same instruction, Yes/No probability, post cut to 128 tokens).
Resumes like the other notebooks if Kaggle's time limit stops it.
"""
import gc
import glob
import hashlib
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

INPUT_ROOT = os.environ.get("INPUT_ROOT", "/kaggle/input")
OUT_DIR = os.environ.get("OUT_DIR", "/kaggle/working")
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,43,44").split(",")]
PARTS = os.environ.get("PARTS", "A,B").split(",")
EPOCHS, LR, BATCH, MAX_LEN, SPLIT_SEED = 3, 2e-5, 32, 128, 42
TIME_BUDGET_H = float(os.environ.get("TIME_BUDGET_H", "11"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
START = time.time()
NAMES = ["Cyberbullying", "HateXplain", "Davidson", "HatEval", "YouTube"]
LLMS = {"qwen_0shot": "Qwen/Qwen2.5-7B-Instruct", "olmo_0shot": "allenai/OLMo-2-1124-7B-Instruct"}
INSTRUCTION = ("You are a content moderator. Decide whether the social media post below is abusive. "
               "A post is abusive if it is cyberbullying, hate speech, or offensive: it insults, "
               "threatens, harasses or demeans a person or a group. Answer with one word: Yes or No.")


# ---------------------------------------------------------------- data
def clean(text, style):
    """Step 3 cleaning. style='bertweet' -> @USER/HTTPURL, style='llm' -> @user/http."""
    text = html.unescape(str(text))
    user, url = ("@USER", "HTTPURL") if style == "bertweet" else ("@user", "http")
    text = re.sub(r"https?://\S+", f" {url} ", text)
    text = re.sub(r"@\w+", f" {user} ", text)
    text = re.sub(r"<user>", f" {user} ", text, flags=re.I)
    text = re.sub(r"<url>", f" {url} ", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def find(name):
    hits = glob.glob(os.path.join(INPUT_ROOT, "**", name), recursive=True)
    return sorted(hits)[0] if hits else None


def need(name, hint):
    p = find(name)
    if p is None:
        raise FileNotFoundError(f"{name} not found under {INPUT_ROOT}. {hint}")
    return p


def split3(df):
    tr, rest = train_test_split(df, test_size=0.3, stratify=df["y"], random_state=SPLIT_SEED)
    va, te = train_test_split(rest, test_size=2 / 3, stratify=rest["y"], random_state=SPLIT_SEED)
    return {"train": tr, "validation": va, "test": te}


def load_all(style):
    data = {}
    df = pd.read_csv(need("cyberbullying_tweets.csv", "Add your 'cb-datasets' dataset as input."))
    is_cb = df["cyberbullying_type"] != "not_cyberbullying"
    df = df[~(is_cb.groupby(df["tweet_text"]).transform("nunique") > 1)].drop_duplicates("tweet_text")
    data["Cyberbullying"] = split3(pd.DataFrame({"text": df["tweet_text"],
                                                 "y": (df["cyberbullying_type"] != "not_cyberbullying").astype(int)}))
    for name, prefix, col in [("HateXplain", "hatexplain", "binary_label"),
                              ("Davidson", "davidson", "binary_label"), ("HatEval", "hateval", "label")]:
        data[name] = {}
        for s in ["train", "validation", "test"]:
            d = pd.read_csv(need(f"{prefix}_{s}.csv", "Add your 'cb-datasets' dataset as input."))
            data[name][s] = pd.DataFrame({"text": d["text"], "y": d[col].astype(int)})
    yt = pd.read_csv(need("youtube_parsed_dataset.csv",
                          "Add the public Kaggle dataset 'saurabhshahane/cyberbullying-dataset' as input."))
    yt = yt.dropna(subset=["Text"])
    yt = yt[~(yt.groupby("Text")["oh_label"].transform("nunique") > 1)].drop_duplicates("Text")
    data["YouTube"] = split3(pd.DataFrame({"text": yt["Text"].astype(str), "y": yt["oh_label"].astype(int)}))
    for n in data:
        for s in data[n]:
            data[n][s] = data[n][s].assign(text=data[n][s]["text"].map(lambda t: clean(t, style))).reset_index(drop=True)
    te = data["YouTube"]["test"]
    print(f"YouTube split check: test={len(te)} bullying={int(te.y.sum())} "
          f"(expected 693 and 83)", flush=True)
    return data


def merge(data, names, split):
    return pd.concat([data[n][split] for n in names], ignore_index=True)


def resume(res_name):
    res_path = os.path.join(OUT_DIR, res_name)
    pred_dir = os.path.join(OUT_DIR, "preds")
    os.makedirs(pred_dir, exist_ok=True)
    prev = find(res_name)
    if prev and not os.path.exists(res_path):
        shutil.copy(prev, res_path)
        for p in glob.glob(os.path.join(os.path.dirname(prev), "preds", "*.npy")):
            shutil.copy(p, pred_dir)
        print("copied earlier results from", prev)
    return res_path, pred_dir


def out_of_time():
    return (time.time() - START) / 3600 > TIME_BUDGET_H


# ---------------------------------------------------------------- Part A: BERTweet
def load_bertweet(seed):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("vinai/bertweet-base", use_fast=False, normalization=True)
    torch.manual_seed(seed)
    return tok, AutoModelForSequenceClassification.from_pretrained("vinai/bertweet-base", num_labels=2)


def batches(tok, texts, labels, batch, shuffle, gen=None):
    order = list(torch.randperm(len(texts), generator=gen).tolist() if shuffle else range(len(texts)))
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        enc = tok([texts[j] for j in idx], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
        yield enc, (torch.tensor([labels[j] for j in idx]) if labels is not None else None)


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
    tok, model = load_bertweet(seed)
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
        print(f"    epoch {epoch + 1}: val macro-F1 {f1:.4f}", flush=True)
        if f1 > best:
            best, best_epoch = f1, epoch + 1
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, tok, best, best_epoch


def part_a():
    data = load_all("bertweet")
    res_path, pred_dir = resume("results_step13_bertweet.csv")
    done = set()
    if os.path.exists(res_path):
        old = pd.read_csv(res_path)
        n = old.groupby(["train_on", "seed"]).size()
        done = set(n[n >= len(NAMES)].index)
        old[old.set_index(["train_on", "seed"]).index.isin(list(done))].to_csv(res_path, index=False)
        print(f"resuming: {len(done)} trainings already finished")
    plan = [(tr, seed) for seed in SEEDS for tr in NAMES]
    for k, (tr, seed) in enumerate(plan, 1):
        if (tr, seed) in done:
            continue
        if out_of_time():
            print("Stopping before the time limit. Run again with this Output added as input.")
            return False
        t0 = time.time()
        print(f"[{k}/{len(plan)}] bertweet single {tr} seed {seed}", flush=True)
        model, tok, vf, be = train_one(data[tr]["train"], data[tr]["validation"], seed)
        rows = []
        for tgt in NAMES:
            test = data[tgt]["test"]
            pred = predict(model, tok, test["text"].tolist())
            np.save(os.path.join(pred_dir, f"bertweet__single__{tr}__{tgt}__{seed}.npy"), pred.astype(np.int8))
            rows.append({"model": "bertweet", "setting": "single", "train_on": tr, "test_on": tgt,
                         "in_training": tgt == tr, "seed": seed,
                         "macro_f1": f1_score(test["y"], pred, average="macro"),
                         "accuracy": accuracy_score(test["y"], pred), "pred_pos": float(pred.mean()),
                         "val_macro_f1": vf, "best_epoch": be, "minutes": (time.time() - t0) / 60})
        pd.DataFrame(rows).to_csv(res_path, mode="a", header=not os.path.exists(res_path), index=False)
        print(f"    done in {(time.time() - t0) / 60:.1f} min | on YouTube: {rows[-1]['macro_f1']:.3f}", flush=True)
        del model
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    return True


# ---------------------------------------------------------------- Part B: zero-shot LLMs on YouTube
def part_b():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    data = load_all("llm")
    test = data["YouTube"]["test"]
    res_path, pred_dir = resume("results_step13_llm.csv")
    done = set(pd.read_csv(res_path)["model"]) if os.path.exists(res_path) else set()
    for key, hf in LLMS.items():
        if key in done:
            continue
        if out_of_time():
            print("Stopping before the time limit. Run again with this Output added as input.")
            return False
        t0 = time.time()
        print(f"  {key} ({hf}) on YouTube: {len(test)} posts", flush=True)
        tok = AutoTokenizer.from_pretrained(hf)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(hf, torch_dtype=torch.float16, device_map="auto")
        model.eval()
        yes = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ["Yes", " Yes", "yes"]})
        no = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ["No", " No", "no"]})
        prompts = []
        for t in test["text"]:
            short = tok.decode(tok.encode(t, add_special_tokens=False)[:MAX_LEN])
            msgs = [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": f"Post: {short}"}]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        p_yes = []
        dev = model.get_input_embeddings().weight.device
        with torch.no_grad():
            for i in range(0, len(prompts), 16):
                enc = tok(prompts[i:i + 16], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                logits = model(**enc).logits[:, -1, :].float()
                if not torch.isfinite(logits).all():
                    raise RuntimeError("NaN/inf in float16. Try bfloat16 or float32.")
                lp = torch.log_softmax(logits, -1)
                p_yes.append(torch.sigmoid(torch.logsumexp(lp[:, yes], -1) - torch.logsumexp(lp[:, no], -1)).cpu())
        p = torch.cat(p_yes).numpy()
        pred = (p >= 0.5).astype(np.int8)
        np.save(os.path.join(pred_dir, f"{key}__no_training__none__YouTube__0.npy"), pred)
        np.save(os.path.join(pred_dir, f"{key}__no_training__none__YouTube__0__pyes.npy"), p.astype(np.float16))
        row = {"model": key, "setting": "no_training", "train_on": "none", "test_on": "YouTube",
               "macro_f1": f1_score(test["y"], pred, average="macro"), "accuracy": accuracy_score(test["y"], pred),
               "predicted_abusive": float(pred.mean()), "true_abusive": float(test["y"].mean()),
               "minutes": (time.time() - t0) / 60}
        pd.DataFrame([row]).to_csv(res_path, mode="a", header=not os.path.exists(res_path), index=False)
        print(f"    macro-F1 {row['macro_f1']:.3f} in {row['minutes']:.1f} min", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return True


if __name__ == "__main__":
    print("device:", DEVICE, "| GPUs:", torch.cuda.device_count(), "| parts:", PARTS)
    ok = True
    if "B" in PARTS:   # short part first, so its results are safe even if Part A runs out of time
        ok = part_b() and ok
    if "A" in PARTS:
        ok = part_a() and ok
    print("FINISHED ALL" if ok else "NOT FINISHED: run again with this Output added as input")
