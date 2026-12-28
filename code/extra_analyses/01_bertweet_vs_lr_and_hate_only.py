"""BERTweet vs LR paired bootstrap on the 12 cross-dataset cells, and hate-only re-scoring (ICEEICT paper, Sec. V-A and VI).
Run: python 01_bertweet_vs_lr_and_hate_only.py  (needs numpy, pandas, scikit-learn)"""
import glob,os,numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
import pathlib
BASE=pathlib.Path(__file__).resolve().parents[2]  # archive root
D=str(BASE/"05_datasets"); R=str(BASE/"03_results")
OUT=pathlib.Path(__file__).resolve().parent
NAMES=["Cyberbullying","HateXplain","Davidson","HatEval"]
def cb():
    df=pd.read_csv(f"{D}/cyberbullying/cyberbullying_tweets.csv")
    is_cb=df.cyberbullying_type!="not_cyberbullying"
    conflict=is_cb.groupby(df.tweet_text).transform("nunique")>1
    df=df[~conflict].drop_duplicates("tweet_text")
    df=pd.DataFrame({"y":(df.cyberbullying_type!="not_cyberbullying").astype(int),"t":df.cyberbullying_type})
    tr,rest=train_test_split(df,test_size=0.3,stratify=df.y,random_state=42)
    va,te=train_test_split(rest,test_size=2/3,stratify=rest.y,random_state=42); return te
Y={"Cyberbullying":cb().y.values,
   "HateXplain":pd.read_csv(f"{D}/hatexplain/hatexplain_test.csv").binary_label.values,
   "Davidson":pd.read_csv(f"{D}/davidson/davidson_test.csv").binary_label.values,
   "HatEval":pd.read_csv(f"{D}/hateval/hateval_test.csv").label.values}
def f1(y,p):
    tp=((p==1)&(y==1)).sum();fp=((p==1)&(y==0)).sum();fn=((p==0)&(y==1)).sum();tn=len(y)-tp-fp-fn
    return ((2*tp/(2*tp+fp+fn) if tp+fp+fn else 0)+(2*tn/(2*tn+fn+fp) if tn+fn+fp else 0))/2
def pr(model,d,train,target,seed):
    h=glob.glob(f"{R}/{d}/preds/{model}__single__{train}__{target}__{seed}.npy"); assert len(h)==1,(model,train,target,seed,h); return np.load(h[0]).astype(int)
rng=np.random.default_rng(0)
rows=[]
for tr in NAMES:
  for te in NAMES:
    if tr==te: continue
    y=Y[te]; lr=pr("lr","step1_ml",tr,te,42); bt=[pr("bertweet","step3_transformers/bertweet",tr,te,s) for s in (42,43,44)]
    assert len(lr)==len(y)
    diff=np.mean([f1(y,b) for b in bt])-f1(y,lr)
    n=len(y); boots=[]
    for _ in range(1000):
        i=rng.integers(0,n,n); boots.append(np.mean([f1(y[i],b[i]) for b in bt])-f1(y[i],lr[i]))
    lo,hi=np.percentile(boots,[2.5,97.5]); rows.append((tr,te,round(100*diff,1),round(100*lo,1),round(100*hi,1)))
df=pd.DataFrame(rows,columns=["train","test","diff","lo","hi"]); print(df.to_string()); 
print("mean diff",df["diff"].mean().round(1),"sig better",((df.lo>0).sum()),"sig worse",((df.hi<0).sum()),"n.s.",((df.lo<=0)&(df.hi>=0)).sum())
# in-domain diffs
ind=[]
for d in NAMES:
    y=Y[d]; ind.append(np.mean([f1(y,pr("bertweet","step3_transformers/bertweet",d,d,s)) for s in (42,43,44)])-f1(y,pr("lr","step1_ml",d,d,42)))
print("in-domain mean diff",round(100*np.mean(ind),1),[round(100*x,1) for x in ind])
df.to_csv(OUT/"bertweet_vs_lr_cross.csv",index=False)
# hate-only rescoring on D2/D3 targets
hx=pd.read_csv(f"{D}/hatexplain/hatexplain_test.csv"); dv=pd.read_csv(f"{D}/davidson/davidson_test.csv")
alt={"HateXplain":(hx.label=="hatespeech").astype(int).values,"Davidson":(dv.label_name.str.contains("hate")).astype(int).values}
print(dv.label_name.value_counts().to_dict(), hx.label.value_counts().to_dict())
out=[]
for te,yh in alt.items():
  for tr in NAMES:
    if tr==te: continue
    for model,d,seeds in [("bertweet","step3_transformers/bertweet",(42,43,44)),("lr","step1_ml",(42,))]:
      ps=[pr(model,d,tr,te,s) for s in seeds]
      a=np.mean([f1(Y[te],p) for p in ps]); b=np.mean([f1(yh,p) for p in ps])
      out.append((model,tr,te,round(100*a,1),round(100*b,1)))
o=pd.DataFrame(out,columns=["model","train","test","f1_broad","f1_hate_only"]); print(o.to_string()); o.to_csv(OUT/"hate_only.csv",index=False)
