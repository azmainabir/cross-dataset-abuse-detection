"""Step 6: LLM without training (Qwen2.5-7B-Instruct), zero-shot and 5-shot, on all 4 test sets.

The model reads each post with the same instruction and must answer Yes (abusive) or No.
We do not generate text: we compare the model's probability of "Yes" and "No" as the first
answer token, which is fast and always gives a valid label.

5-shot: 5 fixed examples from the training split of the dataset being tested (seed 42,
both labels present), the same 5 for every post of that dataset.

Results go to results_step6_llm.csv (model = qwen_0shot / qwen_5shot, setting = "no_training"),
predictions and P(yes) to preds/. Resumes per (mode, dataset) like the other steps.
Needs GPU T4 x2 (the 7B model is split over both GPUs) and Internet on.
"""
import os

os.environ.setdefault("MODEL_KEY", "roberta")  # Step 3 cleaning with @user / http placeholders
from step3_transformers import *  # noqa: F401,F403  STEP3-IMPORT (the notebook pastes Step 3's code above instead)
from step3_transformers import OUT_DIR, START, find, load_all  # noqa: E402
import glob  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

LLM_NAME = os.environ.get("LLM_NAME", "Qwen/Qwen2.5-7B-Instruct")
MODES = os.environ.get("MODES", "0,5").split(",")
POST_TOKENS = 128            # each post (and each example post) is cut to this many tokens
BATCH = {"0": 16, "5": 4}
RES_NAME = "results_step6_llm.csv"
LLM_BUDGET_H = float(os.environ.get("TIME_BUDGET_H", "11"))

INSTRUCTION = ("You are a content moderator. Decide whether the social media post below is abusive. "
               "A post is abusive if it is cyberbullying, hate speech, or offensive: it insults, "
               "threatens, harasses or demeans a person or a group. Answer with one word: Yes or No.")


def load_llm():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LLM_NAME)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(LLM_NAME, torch_dtype=torch.float16,
                                                 device_map="auto" if torch.cuda.is_available() else None)
    if not torch.cuda.is_available():
        model.float()  # CPU test only
    model.eval()
    return tok, model


def answer_ids(tok):
    yes = {tok.encode(w, add_special_tokens=False)[0] for w in ["Yes", " Yes", "yes"]}
    no = {tok.encode(w, add_special_tokens=False)[0] for w in ["No", " No", "no"]}
    return sorted(yes), sorted(no)


def shorten(tok, text):
    ids = tok.encode(text, add_special_tokens=False)[:POST_TOKENS]
    return tok.decode(ids)


def build_prompt(tok, text, shots):
    msgs = [{"role": "system", "content": INSTRUCTION}]
    for s_text, s_y in shots:
        msgs.append({"role": "user", "content": f"Post: {s_text}"})
        msgs.append({"role": "assistant", "content": "Yes" if s_y else "No"})
    msgs.append({"role": "user", "content": f"Post: {text}"})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def pick_shots(tok, train_df, k=5, seed=42):
    rng = np.random.default_rng(seed)
    while True:
        idx = rng.choice(len(train_df), size=k, replace=False)
        ys = train_df["y"].values[idx]
        if 0 < ys.sum() < k:
            return [(shorten(tok, train_df["text"].iat[i]), int(train_df["y"].iat[i])) for i in idx]


@torch.no_grad()
def score(tok, model, prompts, batch, yes, no):
    p_yes = []
    dev = model.get_input_embeddings().weight.device
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        logits = model(**enc).logits[:, -1, :].float()
        if not torch.isfinite(logits).all():
            raise RuntimeError("The model returned NaN/inf in float16. Try bfloat16 or float32.")
        lp = torch.log_softmax(logits, -1)
        y_s = torch.logsumexp(lp[:, yes], -1)
        n_s = torch.logsumexp(lp[:, no], -1)
        p_yes.append(torch.sigmoid(y_s - n_s).cpu())
        if (i // batch) % 100 == 0:
            print(f"      {i + len(prompts[i:i + batch])}/{len(prompts)}  "
                  f"({(time.time() - START) / 3600:.1f} h so far)", flush=True)
    return torch.cat(p_yes).numpy()


def main():
    print("LLM:", LLM_NAME, "| modes:", MODES, "| GPUs:", torch.cuda.device_count())
    data = load_all()
    names = list(data)
    res_path = os.path.join(OUT_DIR, RES_NAME)
    pred_dir = os.path.join(OUT_DIR, "preds")
    os.makedirs(pred_dir, exist_ok=True)
    prev = find(RES_NAME)
    if prev and not os.path.exists(res_path):
        shutil.copy(prev, res_path)
        for p in glob.glob(os.path.join(os.path.dirname(prev), "preds", "*.npy")):
            shutil.copy(p, pred_dir)
        print("copied earlier results from", prev)
    done = set()
    if os.path.exists(res_path):
        done = set(map(tuple, pd.read_csv(res_path)[["model", "test_on"]].values))
        print(f"resuming: {len(done)} (mode, dataset) pairs already finished")
    tok, model = load_llm()
    yes, no = answer_ids(tok)
    for mode in MODES:
        model_name = f"qwen_{mode}shot"
        for tgt in names:
            if (model_name, tgt) in done:
                continue
            if (time.time() - START) / 3600 > LLM_BUDGET_H:
                print("Stopping before the time limit. Run again with this Output added as input.")
                return
            t0 = time.time()
            test = data[tgt]["test"]
            shots = pick_shots(tok, data[tgt]["train"]) if mode == "5" else []
            prompts = [build_prompt(tok, shorten(tok, t), shots) for t in test["text"]]
            print(f"  {model_name} on {tgt}: {len(prompts)} posts")
            p = score(tok, model, prompts, BATCH[mode], yes, no)
            pred = (p >= 0.5).astype(np.int8)
            np.save(os.path.join(pred_dir, f"{model_name}__no_training__none__{tgt}__0.npy"), pred)
            np.save(os.path.join(pred_dir, f"{model_name}__no_training__none__{tgt}__0__pyes.npy"),
                    p.astype(np.float16))
            row = {"model": model_name, "setting": "no_training", "train_on": "none", "test_on": tgt,
                   "in_training": False, "seed": 0,
                   "macro_f1": f1_score(test["y"], pred, average="macro"),
                   "accuracy": accuracy_score(test["y"], pred),
                   "predicted_abusive": float(pred.mean()), "true_abusive": float(test["y"].mean()),
                   "minutes": (time.time() - t0) / 60}
            pd.DataFrame([row]).to_csv(res_path, mode="a", header=not os.path.exists(res_path), index=False)
            print(f"    macro-F1 {row['macro_f1']:.3f}  in {row['minutes']:.1f} min")
    print("finished, results in", res_path)


if __name__ == "__main__":
    main()
