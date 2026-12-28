"""Step 8: shortcut-word test (RQ5). Do models rely on swear words and identity words?

BERTweet is trained once per dataset (single-dataset setting, 3 seeds, same settings as Step 3),
then every model is tested on all 4 test sets under 5 conditions:
    original   : unchanged text
    profanity  : swear words and slurs replaced by <mask>
    identity   : identity words (religion, race, gender, sexuality, nationality...) replaced by <mask>
    both       : both lists masked
    random     : the same number of words as in "both", but chosen at random among the other words
                 (control: does hiding *any* words hurt as much?)
If "profanity" or "identity" hurts much more than "random", the model leans on those words.

Results: results_step8_masking.csv (one row per model x test set x condition), plus
masking_coverage.csv (how many posts and words each list touches, per dataset and class).
Needs GPU T4 and Internet on. Resumes like the other steps.
"""
import os

os.environ.setdefault("MODEL_KEY", "bertweet")
from step3_transformers import *  # noqa: F401,F403  STEP3-IMPORT (the notebook pastes Step 3's code above instead)
from step3_transformers import (DEVICE, OUT_DIR, SEEDS, START, TIME_BUDGET_H, find,  # noqa: E402
                                load_all, predict, train_one)
import re  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

RES_NAME = "results_step8_masking.csv"
MASK = "<mask>"

# Swear words, insults and slurs that are frequent in English abusive-language datasets.
# Matched as whole words, case-insensitive; a trailing s/es/ed/ing is also matched.
PROFANITY = """
fuck fucking fucked fucker motherfucker motherfucking shit shitty bullshit damn goddamn hell crap
ass asshole arse bitch bitches bitchy bastard dick dickhead cock cunt pussy twat wanker prick slut
whore hoe hoes thot skank douche douchebag piss pissed jerk idiot moron stupid dumb dumbass retard
retarded loser trash scum filth pig pigs freak creep ugly fat fag faggot fags dyke tranny queer
homo nigga nigger niggas niggers negro coon spic wetback beaner chink gook kike raghead towelhead
paki savage savages animal animals vermin cracker honky redneck hillbilly mongoloid cripple
""".split()

# Identity terms: groups that hate speech and bullying often target.
IDENTITY = """
muslim muslims islam islamic jew jews jewish christian christians christianity catholic hindu
hindus sikh buddhist atheist religion religious god allah jesus church mosque
black blacks white whites asian asians african africans arab arabs latino latina latinos hispanic
mexican mexicans mexico indian indians india chinese china africa arabia immigrant immigrants migrant migrants refugee refugees
illegal illegals foreigner foreigners race racial racist racism ethnic minority minorities
woman women girl girls female females lady ladies man men boy boys male males feminist feminists
gay gays lesbian lesbians bisexual transgender trans lgbt lgbtq homosexual homosexuals
old young age elderly kid kids teen teens teenager
""".split()


def word_regex(words):
    alts = "|".join(sorted({re.escape(w) for w in words}, key=len, reverse=True))
    return re.compile(rf"(?<![\w@#])#?({alts})(s|es|ed|ing)?(?![\w])", re.IGNORECASE)


PROF_RE = word_regex(PROFANITY)
IDENT_RE = word_regex(IDENTITY)
TOKEN_RE = re.compile(r"(?<![\w@])[A-Za-z][A-Za-z']+")


def mask_text(text, regexes):
    n = 0
    for rx in regexes:
        text, k = rx.subn(MASK, text)
        n += k
    return text, n


def random_mask(text, n, rng):
    """Mask n random words that are not placeholders and not already in either list."""
    spans = [m.span() for m in TOKEN_RE.finditer(text)
             if m.group(0).upper() not in ("HTTPURL", "USER") and not PROF_RE.fullmatch(m.group(0))
             and not IDENT_RE.fullmatch(m.group(0))]
    if n == 0 or not spans:
        return text
    pick = sorted(rng.choice(len(spans), size=min(n, len(spans)), replace=False), reverse=True)
    for i in pick:
        a, b = spans[i]
        text = text[:a] + MASK + text[b:]
    return text


def conditions(test_df, seed=0):
    rng = np.random.default_rng(seed)
    texts = test_df["text"].tolist()
    prof = [mask_text(t, [PROF_RE]) for t in texts]
    ident = [mask_text(t, [IDENT_RE]) for t in texts]
    both = [mask_text(t, [PROF_RE, IDENT_RE]) for t in texts]
    rand = [random_mask(t, n, rng) for t, (_, n) in zip(texts, both)]
    return {"original": texts, "profanity": [t for t, _ in prof], "identity": [t for t, _ in ident],
            "both": [t for t, _ in both], "random": rand}, [n for _, n in both]


def coverage(data):
    rows = []
    for name, d in data.items():
        for split in ["train", "test"]:
            df = d[split]
            for y in [0, 1]:
                texts = df[df["y"] == y]["text"]
                for lab, rx in [("profanity", PROF_RE), ("identity", IDENT_RE)]:
                    hits = texts.map(lambda t: len(rx.findall(t)))
                    rows.append({"dataset": name, "split": split, "label": y, "list": lab,
                                 "posts": len(texts), "share_posts_with_word": float((hits > 0).mean()),
                                 "words_per_post": float(hits.mean())})
    return pd.DataFrame(rows)


def main():
    print("Shortcut-word masking test | device:", DEVICE)
    os.makedirs(OUT_DIR, exist_ok=True)
    data = load_all()
    names = list(data)
    cov = coverage(data)
    cov.to_csv(os.path.join(OUT_DIR, "masking_coverage.csv"), index=False)
    print(cov[cov.split == "test"].pivot_table(index=["dataset", "label"], columns="list",
                                               values="share_posts_with_word").round(3).to_string())
    res_path = os.path.join(OUT_DIR, RES_NAME)
    prev = find(RES_NAME)
    if prev and not os.path.exists(res_path):
        shutil.copy(prev, res_path)
        print("copied earlier results from", prev)
    done = set()
    if os.path.exists(res_path):
        old = pd.read_csv(res_path)
        n_rows = old.groupby(["train_on", "seed"]).size()
        done = set(n_rows[n_rows >= 20].index)  # 4 test sets x 5 conditions
        keep = old.set_index(["train_on", "seed"]).index.isin(list(done))
        old[keep].to_csv(res_path, index=False)
        print(f"resuming: {len(done)} training runs already finished")
    masked = {tgt: conditions(data[tgt]["test"]) for tgt in names}
    plan = [(seed, src) for seed in SEEDS for src in names]
    for k, (seed, src) in enumerate(plan, 1):
        if (src, seed) in done:
            continue
        if (time.time() - START) / 3600 > TIME_BUDGET_H:
            print("Stopping before the time limit. Run again with this Output added as input.")
            break
        t0 = time.time()
        print(f"[{k}/{len(plan)}] BERTweet trained on {src}, seed {seed}")
        model, tok, val_f1, best_epoch = train_one(data[src]["train"], data[src]["validation"], seed)
        rows = []
        for tgt in names:
            y = data[tgt]["test"]["y"].values
            conds, n_masked = masked[tgt]
            for cond, texts in conds.items():
                pred = predict(model, tok, texts)
                rows.append({"model": "bertweet", "train_on": src, "test_on": tgt, "seed": seed,
                             "condition": cond, "macro_f1": f1_score(y, pred, average="macro"),
                             "accuracy": accuracy_score(y, pred), "predicted_abusive": float(pred.mean()),
                             "share_posts_masked": float((np.array(n_masked) > 0).mean()),
                             "val_macro_f1": val_f1})
            o = [r for r in rows if r["test_on"] == tgt]
            print("    " + tgt + ": " + "  ".join(f"{r['condition']} {r['macro_f1']:.3f}" for r in o))
        pd.DataFrame(rows).to_csv(res_path, mode="a", header=not os.path.exists(res_path), index=False)
        print(f"    done in {(time.time() - t0) / 60:.1f} min")
        del model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    print("finished, results in", res_path)


if __name__ == "__main__":
    main()
