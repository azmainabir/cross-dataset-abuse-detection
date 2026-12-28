"""Leakage check for the ICEEICT paper (Limitations): re-score saved predictions after removing
D1 test posts that near-duplicate a D1 train/val post, and posts shared by D1 and Davidson (D3).
Reported result: changes of at most 0.4 (in-domain D1) and 0.2 (D1/D3 cross cells) macro-F1 points.
Run: python 02_leakage_check.py  (needs numpy, pandas, scikit-learn). Recreated script."""
import re,glob,pathlib,numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
BASE=pathlib.Path(__file__).resolve().parents[2]; D=BASE/"05_datasets"; R=BASE/"03_results"
def norm(t):
    t=str(t).lower(); t=re.sub(r'@\w+|http\S+|\brt\b|&\w+;','',t); t=re.sub(r'[^a-z0-9 ]',' ',t); return ' '.join(t.split())
df=pd.read_csv(D/"cyberbullying/cyberbullying_tweets.csv")
is_cb=df.cyberbullying_type!="not_cyberbullying"; conflict=is_cb.groupby(df.tweet_text).transform("nunique")>1
df=df[~conflict].drop_duplicates("tweet_text")
df=pd.DataFrame({"n":df.tweet_text.map(norm),"y":(df.cyberbullying_type!="not_cyberbullying").astype(int)})
tr,rest=train_test_split(df,test_size=0.3,stratify=df.y,random_state=42); va,te=train_test_split(rest,test_size=2/3,stratify=rest.y,random_state=42)
dv={s:pd.read_csv(D/f"davidson/davidson_{s}.csv") for s in ["train","validation","test"]}
dv_all=set().union(*[set(dv[s].text.map(norm)) for s in dv]); d1_all=set(df.n)
def f1(y,p):
    tp=((p==1)&(y==1)).sum();fp=((p==1)&(y==0)).sum();fn=((p==0)&(y==1)).sum();tn=len(y)-tp-fp-fn
    return ((2*tp/(2*tp+fp+fn) if tp+fp+fn else 0)+(2*tn/(2*tn+fn+fp) if tn+fn+fp else 0))/2
def pr(m,d,train,target,seed): return np.load(glob.glob(str(R/d/"preds"/f"{m}__single__{train}__{target}__{seed}.npy"))[0]).astype(int)
M=[("lr","step1_ml",(42,)),("bertweet","step3_transformers/bertweet",(42,43,44))]
trn=set(tr.n)|set(va.n); keep_in=~te.n.isin(trn).values; keep_d3=~te.n.isin(dv_all).values; y=te.y.values
print("D1 test near-dups of train/val:",(~keep_in).sum(),"of",len(te),"| D1 test texts also in Davidson:",(~keep_d3).sum())
for m,d,ss in M:
    a=np.mean([f1(y,pr(m,d,"Cyberbullying","Cyberbullying",s)) for s in ss]); b=np.mean([f1(y[keep_in],pr(m,d,"Cyberbullying","Cyberbullying",s)[keep_in]) for s in ss])
    print(m,"D1 in-domain",round(100*a,2),"->",round(100*b,2))
    a=np.mean([f1(y,pr(m,d,"Davidson","Cyberbullying",s)) for s in ss]); b=np.mean([f1(y[keep_d3],pr(m,d,"Davidson","Cyberbullying",s)[keep_d3]) for s in ss])
    print(m,"D3->D1",round(100*a,2),"->",round(100*b,2))
dt=dv["test"]; keep=~dt.text.map(norm).isin(d1_all).values; yd=dt.binary_label.values
print("Davidson test items also in D1:",(~keep).sum())
for m,d,ss in M:
    a=np.mean([f1(yd,pr(m,d,"Cyberbullying","Davidson",s)) for s in ss]); b=np.mean([f1(yd[keep],pr(m,d,"Cyberbullying","Davidson",s)[keep]) for s in ss])
    print(m,"D1->D3",round(100*a,2),"->",round(100*b,2))
