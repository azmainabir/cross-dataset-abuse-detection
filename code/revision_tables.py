"""Revision tables: bootstrap CIs for D5, two-LLM table, duplicate rescoring, masking check, word lists.
Recorded as run during the revision (Dec 2026). Paths are those of the original run; edit them to your copies of the datasets."""
import re,os,numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
B="."; R=f"{B}/03_results"; OUT="revision_results"; os.makedirs(OUT,exist_ok=True)
def norm(t):
    t=str(t).lower(); t=re.sub(r'@\w+|http\S+|\brt\b|&\w+;','',t); t=re.sub(r'[^a-z0-9 ]',' ',t); return ' '.join(t.split())
# test labels in the same order as the saved predictions
df=pd.read_csv(f"{B}/05_datasets/cyberbullying/cyberbullying_tweets.csv")
is_cb=df.cyberbullying_type!="not_cyberbullying"; conflict=is_cb.groupby(df.tweet_text).transform("nunique")>1
df=df[~conflict].drop_duplicates("tweet_text"); df=pd.DataFrame({"text":df.tweet_text,"y":(df.cyberbullying_type!="not_cyberbullying").astype(int)})
tr,rest=train_test_split(df,test_size=0.3,stratify=df.y,random_state=42); va,te=train_test_split(rest,test_size=2/3,stratify=rest.y,random_state=42)
Y={"Cyberbullying":te.y.values,
   "HateXplain":pd.read_csv(f"{B}/05_datasets/hatexplain/hatexplain_test.csv").binary_label.values,
   "Davidson":pd.read_csv(f"{B}/05_datasets/davidson/davidson_test.csv").binary_label.values,
   "HatEval":pd.read_csv(f"{B}/05_datasets/hateval/hateval_test.csv").label.values,
   "YouTube":pd.read_csv("youtube_splits/youtube_test.csv").label.values}
mf=lambda y,p: f1_score(y,p,average="macro")
cls=pd.read_csv("step13_classical_results.csv")
# ---- Table A: LR/SVM 5x5 with bootstrap 95% CI for every cell that involves YouTube
rng=np.random.default_rng(42); rows=[]
for _,r in cls.iterrows():
    y=Y[r.test_on]; p=np.load(f"step13_preds/{r.model}__single__{r.train_on}__{r.test_on}__42.npy").astype(int)
    f=mf(y,p); assert abs(f-r.macro_f1)<1e-9, (r.model,r.train_on,r.test_on)
    lo=hi=np.nan
    if "YouTube" in (r.train_on,r.test_on):
        bs=[mf(y[i],p[i]) for i in (rng.integers(0,len(y),len(y)) for _ in range(2000))]; lo,hi=np.percentile(bs,[2.5,97.5])
    rows.append(dict(model=r.model,train_on=r.train_on,test_on=r.test_on,macro_f1=round(100*f,1),ci95_low=round(100*lo,1),ci95_high=round(100*hi,1),predicted_bullying_rate=round(p.mean(),3),true_rate=round(y.mean(),3)))
A=pd.DataFrame(rows); A.to_csv(f"{OUT}/tableA_youtube_LR_SVM_with_CI.csv",index=False)
names=["Cyberbullying","HateXplain","Davidson","HatEval","YouTube"]
for m in ["lr","svm"]:
    print(m.upper(),"\n",A[A.model==m].pivot(index="train_on",columns="test_on",values="macro_f1").loc[names,names].to_string())
print(A[(A.model=="lr")&((A.train_on=="YouTube")|(A.test_on=="YouTube"))][["train_on","test_on","macro_f1","ci95_low","ci95_high","predicted_bullying_rate"]].to_string(index=False))
# ---- Table B: two zero-shot LLMs
q=pd.read_csv(f"{R}/step6_llm/results_step6_llm.csv"); o=pd.read_csv(f"{R}/step9_llm_robust/results_step9_llm_robust.csv")
L=pd.concat([q[q.model=="qwen_0shot"],o[o.model=="olmo_0shot"]])
Bt=L.pivot(index="model",columns="test_on",values="macro_f1")[names[:4]].mul(100).round(1); Bt["mean"]=Bt.mean(axis=1).round(1)
Bt.to_csv(f"{OUT}/tableB_two_LLMs_zero_shot.csv"); print(Bt.to_string())
# ---- Table C: near-duplicates (D1 & D3 from the archive script, plus YouTube)
yt={s:pd.read_csv(f"youtube_splits/youtube_{s}.csv") for s in ["train","validation","test"]}
ytr=set(yt["train"].text.map(norm))|set(yt["validation"].text.map(norm)); ytn=yt["test"].text.map(norm)
keep=~ytn.isin(ytr).values; pl=np.load("step13_preds/lr__single__YouTube__YouTube__42.npy").astype(int); yy=Y["YouTube"]
d1all=set(df.text.map(norm)); yt_in_d1=ytn.isin(d1all).sum()
print("YouTube test docs equal to a train/val doc after normalising:",(~keep).sum(),"of",len(yy),"| also in D1:",yt_in_d1)
print("LR YouTube in-domain",round(100*mf(yy,pl),2),"->",round(100*mf(yy[keep],pl[keep]),2) if (~keep).sum() else "(no change)")
C=pd.DataFrame([
 ["D1 test posts matching a D1 train/val post","270 of 8,902","LR D1→D1",80.37,80.79],
 ["D1 test posts matching a D1 train/val post","270 of 8,902","BERTweet D1→D1",85.17,85.39],
 ["D1 test posts also in Davidson (any split)","35","LR D3→D1",46.65,46.53],
 ["D1 test posts also in Davidson (any split)","35","BERTweet D3→D1",43.14,42.98],
 ["Davidson test posts also in D1 (any split)","42","LR D1→D3",69.02,68.97],
 ["Davidson test posts also in D1 (any split)","42","BERTweet D1→D3",72.66,72.68],
 ["YouTube test docs matching a YouTube train/val doc",f"{(~keep).sum()} of {len(yy)}","LR YT→YT",round(100*mf(yy,pl),2),round(100*mf(yy[keep],pl[keep]),2)],
],columns=["overlap","posts removed","model / direction","macro_F1_all","macro_F1_after_removal"])
C["change"]=(C.macro_F1_after_removal-C.macro_F1_all).round(2); C.to_csv(f"{OUT}/tableC_near_duplicates.csv",index=False); print(C.to_string(index=False))
# ---- Table D: masking models vs Table II (in-domain, BERTweet, mean of 3 seeds)
m8=pd.read_csv(f"{R}/step8_masking/results_step8_masking.csv"); b3=pd.read_csv(f"{R}/step3_transformers/bertweet/results_step3_bertweet.csv")
print(b3.columns.tolist())
a=m8.query("condition=='original' and train_on==test_on").groupby("train_on").macro_f1.mean()
bb=b3[b3.train_on==b3.test_on] if "train_on" in b3 else None
bb=bb[bb.get("setting",pd.Series("single",index=bb.index)).astype(str).str.contains("single")] if bb is not None and "setting" in bb else bb
b=bb.groupby("train_on").macro_f1.mean()
D=pd.DataFrame({"TableII_BERTweet":b.mul(100).round(1),"masking_run_BERTweet":a.mul(100).round(1)}).loc[names[:4]]; D["difference"]=(D.masking_run_BERTweet-D.TableII_BERTweet).round(1)
D.to_csv(f"{OUT}/tableD_masking_vs_tableII.csv"); print(D.to_string())
# ---- word lists
ns={}; exec(open(f"{B}/04_code_and_notebooks/step8_masking.py").read().split("PROF_RE")[0].split("PROFANITY =",1)[0].split("\n")[0] if False else "",ns)
src=open(f"{B}/04_code_and_notebooks/step8_masking.py").read()
prof=re.search(r'PROFANITY = """(.*?)"""',src,re.S).group(1).split(); ident=re.search(r'IDENTITY = """(.*?)"""',src,re.S).group(1).split()
with open(f"{OUT}/masking_word_lists.txt","w") as fh:
    fh.write("# Word lists used in the masking experiment (Section on profanity masking).\n# Matched as whole words, case-insensitive, with optional endings s/es/ed/ing. Each match replaced by a mask token.\n\n")
    fh.write(f"## PROFANITY ({len(prof)} words)\n"+"\n".join(prof)+f"\n\n## IDENTITY TERMS ({len(ident)} words)\n"+"\n".join(ident)+"\n")
print("word lists:",len(prof),len(ident))

import numpy as np,pandas as pd
from sklearn.metrics import f1_score
y=pd.read_csv("youtube_splits/youtube_test.csv").label.values
rng=np.random.default_rng(42); out=[]
for m in ["qwen_0shot","olmo_0shot"]:
    p=np.load(f"results/step13_youtube/llm_preds/{m}__no_training__none__YouTube__0.npy").astype(int)
    f=f1_score(y,p,average="macro"); bs=[f1_score(y[i],p[i],average="macro") for i in (rng.integers(0,len(y),len(y)) for _ in range(2000))]
    lo,hi=np.percentile(bs,[2.5,97.5]); out.append(dict(model=m,macro_f1=round(100*f,1),ci95_low=round(100*lo,1),ci95_high=round(100*hi,1),predicted_bullying_rate=round(p.mean(),3)))
L=pd.DataFrame(out); L.to_csv("revision_results/tableE_LLMs_on_YouTube.csv",index=False); print(L.to_string(index=False), len(y))
A=pd.read_csv("revision_results/tableA_youtube_LR_SVM_with_CI.csv")
for m in ["lr","svm"]:
    s=A[A.model==m].set_index(["train_on","test_on"]).macro_f1
    print(m,"hate->YT mean",round(np.mean([s[(h,"YouTube")] for h in ["HateXplain","Davidson","HatEval"]]),1),
          "YT->hate mean",round(np.mean([s[("YouTube",h)] for h in ["HateXplain","Davidson","HatEval"]]),1),
          "D1->hate",round(np.mean([s[("Cyberbullying",h)] for h in ["HateXplain","Davidson","HatEval"]]),1),
          "hate->D1",round(np.mean([s[(h,"Cyberbullying")] for h in ["HateXplain","Davidson","HatEval"]]),1))
print(A[A.model=="svm"][["train_on","test_on","macro_f1","ci95_low","ci95_high"]].query("train_on=='YouTube' and test_on=='YouTube'"))