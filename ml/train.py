"""Reproducible chronological ML experiment and deployable model artifact."""
import argparse, hashlib, json, os, platform, time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import sklearn
import xgboost
import shap
import joblib
os.environ["MLFLOW_DISABLE_TELEMETRY"]="true"
os.environ["DO_NOT_TRACK"]="true"
import mlflow
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit, ParameterGrid
from sklearn.metrics import average_precision_score
from sklearn.base import clone
from ml.features import RAW,NUM,FORBIDDEN,load_data,make_pipeline
from ml.evaluate import choose_threshold,metrics,curves

SEED=42
ROOT=Path(__file__).resolve().parents[1]
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")

def tune(name,template,grid,x,y,cv):
    best=None; trials=[]
    for params in ParameterGrid(grid):
        fold_scores=[]
        for tr,va in cv.split(x):
            pipe=clone(template).set_params(**params)
            # Fold-specific positive weighting; do not count validation events.
            if name=="XGBoost":
                pipe.set_params(model__scale_pos_weight=float((y.iloc[tr]==0).sum()/max(1,(y.iloc[tr]==1).sum())))
            pipe.fit(x.iloc[tr],y.iloc[tr])
            fold_scores.append(float(average_precision_score(y.iloc[va],pipe.predict_proba(x.iloc[va])[:,1])))
        run={"params":params,"fold_ap":fold_scores,"mean_cv_ap":float(np.mean(fold_scores)),"std_cv_ap":float(np.std(fold_scores))}
        trials.append(run)
        if best is None or run["mean_cv_ap"]>best["mean_cv_ap"]: best=run
    return best,trials

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=ROOT/"data/ai4i2020.csv")
    parser.add_argument("--out",type=Path,default=ROOT/"artifacts")
    args=parser.parse_args(); out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    reportdir=out/"reports"; reportdir.mkdir(exist_ok=True)
    started=time.perf_counter()
    d,x,y=load_data(args.data)
    n=len(x); a=int(.6*n); b=int(.8*n)
    xt,xv,xh=x.iloc[:a],x.iloc[a:b],x.iloc[b:]
    yt,yv,yh=y.iloc[:a],y.iloc[a:b],y.iloc[b:]
    assert all(z.nunique()==2 for z in [yt,yv,yh]),"Each chronological split requires both classes"
    cv=TimeSeriesSplit(n_splits=4)
    models={
      "Dummy baseline":(make_pipeline(DummyClassifier(strategy="prior")),{}),
      "Logistic Regression":(make_pipeline(LogisticRegression(class_weight="balanced",max_iter=2000,random_state=SEED)),{"model__C":[.1,1.,10.]}),
      "Random Forest":(make_pipeline(RandomForestClassifier(n_estimators=180,class_weight="balanced_subsample",random_state=SEED,n_jobs=2)),{"model__max_depth":[5,12,None],"model__min_samples_leaf":[2,6]}),
      "XGBoost":(make_pipeline(xgboost.XGBClassifier(n_estimators=180,learning_rate=.07,eval_metric="logloss",random_state=SEED,n_jobs=2,tree_method="hist")),{"model__max_depth":[3,5],"model__min_child_weight":[1,5]})
    }
    tracking=out/"mlruns"; tracking.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(tracking.as_uri())
    mlflow.set_experiment("PredictIQ chronological benchmark")
    rows=[]; fitted={}; scores={}; curve_data={}
    for name,(template,grid) in models.items():
        best,trials=tune(name,template,grid,xt,yt,cv)
        pipe=clone(template).set_params(**best["params"])
        if name=="XGBoost": pipe.set_params(model__scale_pos_weight=float((yt==0).sum()/(yt==1).sum()))
        pipe.fit(xt,yt)
        val=pipe.predict_proba(xv)[:,1]; th=choose_threshold(yv,val) if name!="Dummy baseline" else .5
        hold=pipe.predict_proba(xh)[:,1]
        record={"name":name,"cv_average_precision":best["mean_cv_ap"],"cv_std":best["std_cv_ap"],"best_params":best["params"],
                "trials":trials,"validation":metrics(yv,val,th),"test":metrics(yh,hold,th)}
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({"model":name,"seed":SEED,"split":"60/20/20 chronological","cv":"TimeSeriesSplit(4)","weighting":"balanced" if name!="Dummy baseline" else "none",**best["params"]})
            mlflow.log_metrics({"cv_average_precision":best["mean_cv_ap"],"cv_std":best["std_cv_ap"],**{"validation_"+k:float(v) for k,v in record["validation"].items()},**{"test_"+k:float(v) for k,v in record["test"].items()}})
            mlflow.log_dict(trials,"cv_trials.json"); record["mlflow_run_id"]=run.info.run_id
        fitted[name]=pipe; scores[name]=hold; curve_data[name]=curves(yh,hold); rows.append(record)
        print(name,"CV AP",round(best["mean_cv_ap"],4),"test AP",round(record["test"]["average_precision"],4),"test F2",round(record["test"]["f2"],4),flush=True)
    # Selection is based only on training CV. Test scores are not used to pick the winner.
    selected=max((r for r in rows if r["name"]!="Dummy baseline"),key=lambda r:r["cv_average_precision"])
    name=selected["name"]; pipe=fitted[name]
    # SHAP reference set from training only; explain the chosen fitted estimator.
    bg=pipe[:-1].transform(xt.sample(n=min(100,len(xt)),random_state=SEED))
    model=pipe.named_steps["model"]; names=list(pipe.named_steps["prep"].get_feature_names_out())
    from ml.explain import explain_matrix
    sample=xh.sample(n=min(200,len(xh)),random_state=SEED)
    sv,base=explain_matrix(model,bg,pipe[:-1].transform(sample))
    global_shap=sorted([{"feature":str(f),"mean_abs_shap":float(v)} for f,v in zip(names,np.abs(sv).mean(axis=0))],key=lambda a:-a["mean_abs_shap"])
    artifact={"pipeline":pipe,"threshold":selected["test"]["threshold"],"background":bg,"feature_names":names,"model_name":name,
              "raw_features":RAW,"ranges":{k:{"min":float(xt[k].min()),"max":float(xt[k].max()),"q05":float(xt[k].quantile(.05)),"q95":float(xt[k].quantile(.95))} for k in NUM}}
    modelpath=out/"model.joblib"; joblib.dump(artifact,modelpath,compress=3)
    examples=[]
    for label,desc in [(0,"Observed normal record"),(1,"Observed failure record")]:
        i=int(yh[yh==label].index[0]); examples.append({"label":desc,"sensors":x.loc[i].to_dict(),"observed_failure":label})
    def part(a,b):
        return {"rows":int(b-a),"failures":int(y.iloc[a:b].sum()),"prevalence":float(y.iloc[a:b].mean()),"first_udi":int(d.UDI.iloc[a]),"last_udi":int(d.UDI.iloc[b-1])}
    report={"schema_version":1,"created_utc":datetime.now(timezone.utc).isoformat(),"dataset":{"name":"UCI AI4I 2020 Predictive Maintenance Dataset","doi":"10.24432/C5HS5C","url":"https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset","license":"CC BY 4.0","synthetic":True,"sha256":sha(args.data),"rows":n,"failures":int(y.sum()),"prevalence":float(y.mean()),"missing_values":int(d.isna().sum().sum()),"types":{str(k):int(v) for k,v in x.type.value_counts().items()}},
        "splits":{"train":part(0,a),"validation":part(a,b),"test":part(b,n)},"raw_features":RAW,"excluded":FORBIDDEN,"engineered_features":["temperature_gap","shaft_power_w","wear_torque"],"seed":SEED,
        "selection":"Highest mean average precision across four expanding chronological training folds; F2 threshold selected on validation only; holdout evaluated after fitting.",
        "selected_model":name,"models":rows,"global_shap":global_shap,"shap_output":"raw margin (log-odds)" if name in {"XGBoost","Logistic Regression"} else "positive-class probability",
        "shap_method":"XGBoost native exact tree-path-dependent TreeSHAP" if name=="XGBoost" else "SHAP TreeExplainer / LinearExplainer with training reference set",
        "examples":examples,"ranges":artifact["ranges"],"versions":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"scikit-learn":sklearn.__version__,"xgboost":xgboost.__version__,"shap":shap.__version__,"joblib":joblib.__version__,"mlflow":mlflow.__version__},
        "elapsed_seconds":round(time.perf_counter()-started,2),"model_sha256":sha(modelpath)}
    write_json(reportdir/"metrics.json",report); write_json(reportdir/"curves.json",curve_data)
    predictions=pd.DataFrame({"udi":d.UDI.iloc[b:].to_numpy(),"actual":yh.to_numpy(),**{r["name"]:scores[r["name"]] for r in rows}})
    predictions.to_csv(reportdir/"holdout_scores.csv",index=False)
    from ml.plots import make_plots
    make_plots(d,x,y,report,curve_data,reportdir)
    print("Selected:",name,"threshold:",selected["test"]["threshold"],"holdout",selected["test"],flush=True)

if __name__=="__main__":
    main()
