"""Step 9: LLM robustness check (for reviewers).

1. Qwen2.5-7B 5-shot with two other example sets (seeds 43 and 44). Step 6 used seed 42.
   Shows whether the 5-shot result depends on which 5 examples were picked.
2. A second, different open LLM (default OLMo-2-7B-Instruct, fully open, no login needed),
   zero-shot and 5-shot (seed 42), with the same instruction and scoring as Step 6.
   Shows whether "an untrained LLM generalises better" holds beyond Qwen.

Results: results_step9_llm_robust.csv, same columns as Step 6; predictions in preds/.
Needs GPU T4 x2 and Internet on. Resumes per (model, dataset) like Step 6.
"""
import os

os.environ.setdefault("MODEL_KEY", "roberta")
from step3_transformers import *  # noqa: F401,F403  STEP3-IMPORT (the notebook pastes Step 3's code above instead)
from step6_llm import *  # noqa: F401,F403  STEP6-IMPORT (the notebook pastes Step 6's code above instead)
from step3_transformers import OUT_DIR, START, find, load_all  # noqa: E402
from step6_llm import INSTRUCTION, answer_ids, pick_shots, score, shorten  # noqa: E402
import gc  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

QWEN = os.environ.get("QWEN_NAME", "Qwen/Qwen2.5-7B-Instruct")
SECOND = os.environ.get("SECOND_LLMS", "allenai/OLMo-2-1124-7B-Instruct,microsoft/Phi-3.5-mini-instruct").split(",")
ROBUST_RES = "results_step9_llm_robust.csv"
ROBUST_BUDGET_H = float(os.environ.get("TIME_BUDGET_H", "11"))
LLM_BATCH = {0: 16, 5: 4}


def load_named_llm(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch.float16, device_map="auto" if torch.cuda.is_available() else None)
    if not torch.cuda.is_available():
        model.float()  # CPU test only
    model.eval()
    return tok, model


def prompt_for(tok, text, shots):
    """Same chat as Step 6; if a model has no system role, the instruction goes in the first user turn."""
    def msgs(system):
        out = [{"role": "system", "content": INSTRUCTION}] if system else []
        for i, (s_text, s_y) in enumerate(shots):
            pre = "" if system or i else INSTRUCTION + "\n\n"
            out += [{"role": "user", "content": f"{pre}Post: {s_text}"},
                    {"role": "assistant", "content": "Yes" if s_y else "No"}]
        pre = "" if system or shots else INSTRUCTION + "\n\n"
        out.append({"role": "user", "content": f"{pre}Post: {text}"})
        return out
    try:
        return tok.apply_chat_template(msgs(True), tokenize=False, add_generation_prompt=True)
    except Exception:
        return tok.apply_chat_template(msgs(False), tokenize=False, add_generation_prompt=True)


def run_jobs(tok, model, label, jobs, data, res_path, pred_dir, done):
    yes, no = answer_ids(tok)
    for k_shot, shot_seed in jobs:
        model_name = f"{label}_{k_shot}shot" + (f"_s{shot_seed}" if k_shot and shot_seed != 42 else "")
        for tgt, d in data.items():
            if (model_name, tgt) in done:
                continue
            if (time.time() - START) / 3600 > ROBUST_BUDGET_H:
                print("Stopping before the time limit. Run again with this Output added as input.")
                return False
            t0 = time.time()
            test = d["test"]
            shots = pick_shots(tok, d["train"], seed=shot_seed) if k_shot else []
            prompts = [prompt_for(tok, shorten(tok, t), shots) for t in test["text"]]
            print(f"  {model_name} on {tgt}: {len(prompts)} posts")
            p = score(tok, model, prompts, LLM_BATCH[k_shot], yes, no)
            pred = (p >= 0.5).astype(np.int8)
            np.save(os.path.join(pred_dir, f"{model_name}__no_training__none__{tgt}__0.npy"), pred)
            np.save(os.path.join(pred_dir, f"{model_name}__no_training__none__{tgt}__0__pyes.npy"),
                    p.astype(np.float16))
            row = {"model": model_name, "setting": "no_training", "train_on": "none", "test_on": tgt,
                   "in_training": False, "seed": shot_seed if k_shot else 0,
                   "macro_f1": f1_score(test["y"], pred, average="macro"),
                   "accuracy": accuracy_score(test["y"], pred),
                   "predicted_abusive": float(pred.mean()), "true_abusive": float(test["y"].mean()),
                   "minutes": (time.time() - t0) / 60}
            pd.DataFrame([row]).to_csv(res_path, mode="a", header=not os.path.exists(res_path), index=False)
            done.add((model_name, tgt))
            print(f"    macro-F1 {row['macro_f1']:.3f}  in {row['minutes']:.1f} min")
    return True


def main():
    print("LLM robustness | Qwen:", QWEN, "| second LLM candidates:", SECOND)
    data = load_all()
    res_path = os.path.join(OUT_DIR, ROBUST_RES)
    pred_dir = os.path.join(OUT_DIR, "preds")
    os.makedirs(pred_dir, exist_ok=True)
    prev = find(ROBUST_RES)
    if prev and not os.path.exists(res_path):
        shutil.copy(prev, res_path)
        print("copied earlier results from", prev)
    done = set()
    if os.path.exists(res_path):
        done = set(map(tuple, pd.read_csv(res_path)[["model", "test_on"]].values))
        print(f"resuming: {len(done)} (model, dataset) pairs already finished")
    tok, model = load_named_llm(QWEN)
    ok = run_jobs(tok, model, "qwen", [(5, 43), (5, 44)], data, res_path, pred_dir, done)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if not ok:
        return
    for name in SECOND:
        label = name.split("/")[-1].split("-")[0].lower()
        try:
            tok, model = load_named_llm(name)
        except Exception as e:  # e.g. model needs a login, or this transformers version lacks it
            print(f"Could not load {name} ({type(e).__name__}: {e}); trying the next one.")
            continue
        try:
            run_jobs(tok, model, label, [(0, 42), (5, 42)], data, res_path, pred_dir, done)
            break
        except RuntimeError as e:  # e.g. NaN in float16
            print(f"{name} failed ({e}); trying the next one.")
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    print("finished, results in", res_path)


if __name__ == "__main__":
    main()
