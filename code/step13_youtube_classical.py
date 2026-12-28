"""Step 13: LR and SVM trained on each of D1-D5 and tested on all five; profanity coverage of D5.
Recorded as run during the revision (Dec 2026). Paths are those of the original run; edit them to your copies of the datasets."""
import os, re, html, time, numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import train_test_split
A="data"; Y="data/youtube/youtube_parsed_dataset.csv"
SPLIT_SEED=42
def clean(t):  # same as step2_dl.clean (used by Step 1)
    t=html.unescape(str(t)); t=re.sub(r"https?://\S+"," <url> ",t); t=re.sub(r"@\w+"," <user> ",t)
    return re.sub(r"\s+"," ",t).strip().lower()
def split3(df):
    tr,rest=train_test_split(df,test_size=0.3,stratify=df["y"],random_state=SPLIT_SEED)
    va,te=train_test_split(rest,test_size=2/3,stratify=rest["y"],random_state=SPLIT_SEED)
    return {"train":tr,"validation":va,"test":te}
def load_split(prefix,col):
    return {s:pd.DataFrame({"text":(d:=pd.read_csv(f"{A}/{prefix}/{prefix}_{s}.csv"))["text"].map(clean),"y":d[col].astype(int)}) for s in ["train","validation","test"]}
def load_cb():
    df=pd.read_csv(f"{A}/cyberbullying/cyberbullying_tweets.csv"); is_cb=df.cyberbullying_type!="not_cyberbullying"
    conflict=is_cb.groupby(df.tweet_text).transform("nunique")>1; df=df[~conflict].drop_duplicates("tweet_text")
    return split3(pd.DataFrame({"text":df.tweet_text.map(clean),"y":(df.cyberbullying_type!="not_cyberbullying").astype(int)}))
# D5: YouTube (Dadvar et al. 2014; Elsafoury 2020 collection, Kaggle saurabhshahane/cyberbullying-dataset)
yt=pd.read_csv(Y).dropna(subset=["Text"])
conf=yt.groupby("Text").oh_label.transform("nunique")>1
print("YouTube rows",len(yt),"conflicting",int(conf.sum()),"dup texts",int(yt.Text.duplicated().sum()))
yt=yt[~conf].drop_duplicates("Text")
yt_raw=pd.DataFrame({"text":yt.Text.astype(str),"y":yt.oh_label.astype(int)})
D5=split3(yt_raw)
os.makedirs("youtube_splits",exist_ok=True)
for s,d in D5.items(): d.assign(label=d.y)[["text","label"]].to_csv(f"youtube_splits/youtube_{s}.csv",index=False)
D5={s:pd.DataFrame({"text":d.text.map(clean),"y":d.y}) for s,d in D5.items()}
data={"Cyberbullying":load_cb(),"HateXplain":load_split("hatexplain","binary_label"),"Davidson":load_split("davidson","binary_label"),"HatEval":load_split("hateval","label"),"YouTube":D5}
for n,d in data.items(): print(f"{n:13s} train={len(d['train']):6d} val={len(d['validation']):5d} test={len(d['test']):5d} abusive={d['train'].y.mean():.1%}")

def featurize(train_texts, other_texts):  # identical to step1_ml.featurize
    word=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=100_000)
    char=TfidfVectorizer(analyzer="char_wb",ngram_range=(2,5),min_df=3,sublinear_tf=True,max_features=200_000)
    Xtr=hstack([word.fit_transform(train_texts),char.fit_transform(train_texts)]).tocsr()
    return Xtr,[hstack([word.transform(t),char.transform(t)]).tocsr() for t in other_texts]
def fit(name,Xtr,ytr,Xva,yva):  # identical C grid to step1_ml.fit
    best=None
    for C in [0.25,0.5,1,2,4]:
        m=(LogisticRegression(C=C,max_iter=3000,class_weight="balanced") if name=="lr" else LinearSVC(C=C/4,class_weight="balanced",max_iter=5000))
        m.fit(Xtr,ytr); f=f1_score(yva,m.predict(Xva),average="macro")
        if best is None or f>best[0]: best=(f,m)
    return best[1],best[0]
names=list(data); os.makedirs("step13_preds",exist_ok=True); rows=[]
T0=time.time()
for tr in names:
    tests=[data[n]["test"].text for n in names]
    Xtr,others=featurize(data[tr]["train"].text,[data[tr]["validation"].text]+tests)
    for mname in ["lr","svm"]:
        m,vf=fit(mname,Xtr,data[tr]["train"].y.values,others[0],data[tr]["validation"].y.values)
        for n,X in zip(names,others[1:]):
            p=m.predict(X); np.save(f"step13_preds/{mname}__single__{tr}__{n}__42.npy",p.astype(np.int8))
            rows.append({"model":mname,"train_on":tr,"test_on":n,"macro_f1":f1_score(data[n]["test"].y,p,average="macro"),"accuracy":accuracy_score(data[n]["test"].y,p),"pred_pos":p.mean(),"val_f1":vf})
    print(f"{tr} done, {(time.time()-T0)/60:.1f} min",flush=True)
res=pd.DataFrame(rows); res.to_csv("step13_classical_results.csv",index=False)
for mname in ["lr","svm"]:
    print(mname); print((res[res.model==mname].pivot(index="train_on",columns="test_on",values="macro_f1")*100).round(1).loc[names,names].to_string())

src=open("code/step8_masking.py").read()
ns={"re":re}; exec(src[src.index("PROFANITY ="):src.index("TOKEN_RE =")], ns)  # same lists and matching as Step 8
PROF_RE, IDENT_RE = ns["PROF_RE"], ns["IDENT_RE"]
raw = {"Cyberbullying": load_cb(), "YouTube": split3(yt_raw)}  # D1 here only for comparison (lower-cased text is fine: regex is case-insensitive)
cov=[]
for n,d in raw.items():
    te=d["test"]
    for y in [0,1]:
        t=te[te.y==y].text
        cov.append({"dataset":n,"class":"bullying" if y else "normal","n":len(t),
                    "profanity_%":round(100*t.map(lambda s:bool(PROF_RE.search(s))).mean(),1),
                    "identity_%":round(100*t.map(lambda s:bool(IDENT_RE.search(s))).mean(),1),
                    "median_words":int(t.str.split().str.len().median())})
cov=pd.DataFrame(cov); print(cov.to_string(index=False)); cov.to_csv("step13_youtube_coverage.csv",index=False)
# asymmetry summary from the classical runs
hate=["HateXplain","Davidson","HatEval"]
for m in ["lr","svm"]:
    r=res[res.model==m].set_index(["train_on","test_on"]).macro_f1*100
    print(m, "| D1->hate %.1f | hate->D1 %.1f | YouTube->hate %.1f | hate->YouTube %.1f | D1->YouTube %.1f | YouTube->D1 %.1f" % (
        np.mean([r["Cyberbullying",h] for h in hate]), np.mean([r[h,"Cyberbullying"] for h in hate]),
        np.mean([r["YouTube",h] for h in hate]), np.mean([r[h,"YouTube"] for h in hate]),
        r["Cyberbullying","YouTube"], r["YouTube","Cyberbullying"]))
print(res[(res.test_on=="YouTube")][["model","train_on","pred_pos"]].round(3).to_string(index=False))