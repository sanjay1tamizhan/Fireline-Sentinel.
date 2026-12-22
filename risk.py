from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score
import joblib

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"data/raw"
OUT=ROOT/"models"
FEATURES=["fuel_density","moisture","slope_deg","wind_toward_target_ms","distance_m"]

def train_spread_model():
    p=RAW/"core_reference"/"historical_transitions.csv"
    if not p.exists():
        raise FileNotFoundError("Missing core_reference/historical_transitions.csv")
    d=pd.read_csv(p)
    needed=set(FEATURES+["ignited_next_step"])
    if not needed.issubset(d.columns):
        raise ValueError(f"Historical transitions missing {sorted(needed-set(d.columns))}")
    d=d.replace([np.inf,-np.inf],np.nan).dropna(subset=["ignited_next_step"])
    for c in FEATURES: d[c]=d[c].fillna(d[c].median())
    X=d[FEATURES]; y=d["ignited_next_step"].astype(int)
    if y.nunique()<2: raise ValueError("Need both positive and negative labels to train classifier.")
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    model=RandomForestClassifier(n_estimators=120,max_depth=12,min_samples_leaf=3,
                                 class_weight="balanced",random_state=42,n_jobs=-1)
    model.fit(Xtr,ytr)
    pred=model.predict(Xte); prob=model.predict_proba(Xte)[:,1]
    metrics={"test_rows":int(len(yte)),
             "precision":float(precision_score(yte,pred,zero_division=0)),
             "recall":float(recall_score(yte,pred,zero_division=0)),
             "f1":float(f1_score(yte,pred,zero_division=0)),
             "pr_auc":float(average_precision_score(yte,prob))}
    OUT.mkdir(exist_ok=True)
    joblib.dump({"model":model,"features":FEATURES,"metrics":metrics},OUT/"spread_model.joblib")
    return metrics

if __name__=="__main__":
    print(train_spread_model())
