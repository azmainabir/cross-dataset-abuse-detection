"""Bonferroni-corrected (12 comparisons) bootstrap intervals for BERTweet minus LR on the cross-dataset cells.
Reported result: BERTweet significantly better in 5 cells, worse in 4, not different in 3 (D1->D2 no longer significant).
Run: python 03_bonferroni_intervals.py  (reuses the loaders of 01_...). Recreated script."""
import runpy,pathlib,numpy as np,pandas as pd
here=pathlib.Path(__file__).resolve().parent
src=open(here/"01_bertweet_vs_lr_and_hate_only.py").read().split("rng=np.random.default_rng(0)")[0]
g={"__file__":str(here/"01_bertweet_vs_lr_and_hate_only.py")}; exec(src,g)
NAMES,Y,pr,f1=g["NAMES"],g["Y"],g["pr"],g["f1"]
rng=np.random.default_rng(1); out=[]
for tr in NAMES:
  for te in NAMES:
    if tr==te: continue
    y=Y[te]; lr=pr("lr","step1_ml",tr,te,42); bt=[pr("bertweet","step3_transformers/bertweet",tr,te,s) for s in (42,43,44)]
    n=len(y); b=[]
    for _ in range(4000):
        i=rng.integers(0,n,n); b.append(np.mean([f1(y[i],x[i]) for x in bt])-f1(y[i],lr[i]))
    lo,hi=np.percentile(b,[100*0.05/24,100-100*0.05/24]); out.append((tr,te,round(100*lo,1),round(100*hi,1)))
o=pd.DataFrame(out,columns=["train","test","lo","hi"]); print(o.to_string())
print("better",(o.lo>0).sum(),"worse",(o.hi<0).sum(),"not significant",((o.lo<=0)&(o.hi>=0)).sum())
