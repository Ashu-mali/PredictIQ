import hashlib, json
import numpy as np
import pandas as pd
import pytest
import joblib
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import average_precision_score
from ml.features import RAW,FORBIDDEN,SensorFeatures,load_data
from ml.evaluate import choose_threshold,metrics
from ml.explain import explain_matrix

def test_real_published_dataset(root,report):
    d,x,y=load_data(root/"data/ai4i2020.csv")
    assert d.shape==(10000,14) and int(y.sum())==339
    assert report["dataset"]["synthetic"] is True
    assert hashlib.sha256((root/"data/ai4i2020.csv").read_bytes()).hexdigest()==report["dataset"]["sha256"]

def test_features_exclude_target_and_identifiers(root):
    d,x,y=load_data(root/"data/ai4i2020.csv")
    assert list(x.columns)==RAW
    assert not set(FORBIDDEN)&set(x.columns)
    enriched=x.assign(TWF=1,RNF=1,UDI=123)
    a=SensorFeatures().transform(x);b=SensorFeatures().transform(enriched)
    pd.testing.assert_frame_equal(a,b)

def test_physical_features(sensor):
    d=SensorFeatures().transform(pd.DataFrame([sensor])).iloc[0]
    assert d.temperature_gap==pytest.approx(sensor["process_temperature"]-sensor["air_temperature"])
    assert d.shaft_power_w==pytest.approx(sensor["rotational_speed"]*sensor["torque"]*2*np.pi/60)
    assert d.wear_torque==pytest.approx(sensor["tool_wear"]*sensor["torque"])

def test_split_and_cv_no_future_overlap(report):
    a,b,c=[report["splits"][k] for k in ["train","validation","test"]]
    assert a["last_udi"]<b["first_udi"]<=b["last_udi"]<c["first_udi"]
    assert [a["rows"],b["rows"],c["rows"]]==[6000,2000,2000]
    assert sum(z["failures"] for z in [a,b,c])==339
    for tr,va in TimeSeriesSplit(n_splits=4).split(np.arange(a["rows"])):
        assert max(tr)<min(va) and max(va)<a["rows"]

def test_threshold_uses_validation_labels():
    y=[0,0,0,1,1,1]; score=[.1,.2,.3,.4,.8,.9]
    assert choose_threshold(y,score)==pytest.approx(.4)
    assert metrics(y,score,.4)["f2"]==1

def test_selection_training_cv(report):
    candidates=[r for r in report["models"] if r["name"]!="Dummy baseline"]
    assert report["selected_model"]==max(candidates,key=lambda m:m["cv_average_precision"])["name"]
    assert all(len(t["fold_ap"])==4 for r in report["models"] for t in r["trials"])

def test_model_hash_and_reproducible_holdout(root,report):
    path=root/"artifacts/model.joblib"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==report["model_sha256"]
    a=joblib.load(path);_,x,y=load_data(root/"data/ai4i2020.csv")
    pred=a["pipeline"].predict_proba(x.iloc[8000:])[:,1]
    selected=next(r for r in report["models"] if r["name"]==report["selected_model"])
    stored=pd.read_csv(root/"artifacts/reports/holdout_scores.csv")
    assert np.allclose(pred,stored[selected["name"]],rtol=1e-6,atol=1e-7)
    assert average_precision_score(y.iloc[8000:],pred)==pytest.approx(selected["test"]["average_precision"])
    actual=metrics(y.iloc[8000:],pred,a["threshold"])
    for k,v in selected["test"].items():assert actual[k]==pytest.approx(v)

def test_threshold_recomputed_only_on_validation(root,report):
    a=joblib.load(root/"artifacts/model.joblib");_,x,y=load_data(root/"data/ai4i2020.csv")
    valid=a["pipeline"].predict_proba(x.iloc[6000:8000])[:,1]
    assert choose_threshold(y.iloc[6000:8000],valid)==pytest.approx(a["threshold"])

def test_shap_additivity(root,report):
    a=joblib.load(root/"artifacts/model.joblib");_,x,_=load_data(root/"data/ai4i2020.csv")
    sample=x.iloc[8100:8108];p=a["pipeline"].predict_proba(sample)[:,1]
    matrix=a["pipeline"][:-1].transform(sample)
    values,base=explain_matrix(a["pipeline"].named_steps["model"],a["background"],matrix)
    assert values.shape==(len(sample),len(a["feature_names"]))
    actual=base+values.sum(axis=1)
    if report["shap_output"]=="raw margin (log-odds)":actual=1/(1+np.exp(-actual))
    assert np.allclose(actual,p,atol=2e-4)

def test_leaderboard_metrics_and_baseline(report):
    assert len(report["models"])==4
    for r in report["models"]:
        m=r["test"]
        assert sum(m[k] for k in ["tn","fp","fn","tp"])==2000
        assert m["tp"]+m["fn"]==39
        assert 0<=m["average_precision"]<=1
        assert len(r["mlflow_run_id"])==32
    dummy=next(r for r in report["models"] if r["name"]=="Dummy baseline")
    assert dummy["test"]["average_precision"]==pytest.approx(39/2000)

def test_mlflow_export_matches_report(root,report):
    runs=json.loads((root/"docs/mlflow_runs.json").read_text())
    assert len(runs)==4
    lookup={r["run_id"]:r for r in runs}
    for model in report["models"]:
        run=lookup[model["mlflow_run_id"]]
        assert run["status"]=="FINISHED"
        assert run["metrics"]["cv_average_precision"]==pytest.approx(model["cv_average_precision"])
        assert run["metrics"]["test_average_precision"]==pytest.approx(model["test"]["average_precision"])
