import io,csv,pytest
from ml.features import RAW

def test_health(client,report):
    r=client.get("/api/v1/health");assert r.status_code==200
    assert r.json()["model"]==report["selected_model"]

def test_report(client,report):
    j=client.get("/api/v1/report").json()
    assert j["model_sha256"]==report["model_sha256"] and len(j["models"])==4

def test_prediction_explanation(client,sensor):
    r=client.post("/api/v1/predict",json=sensor);assert r.status_code==200,r.text
    p=r.json()["predictions"][0]
    assert 0<=p["score"]<=1
    assert p["flagged"]==(p["score"]>=p["threshold"])
    assert len(p["explanation"]["contributions"])==11
    assert p["out_of_training_range"]==[]
    assert p["sensors"]==sensor

@pytest.mark.parametrize("field,value",[("type","Q"),("tool_wear",-1),("air_temperature",500),("rotational_speed",0),("torque","bad"),("process_temperature",float("inf"))])
def test_invalid_fields(client,sensor,field,value):
    sensor[field]=value
    if value==float("inf"):
        import json
        r=client.post("/api/v1/predict",content=json.dumps(sensor).replace("Infinity",'"inf"'),headers={"content-type":"application/json"})
    else:r=client.post("/api/v1/predict",json=sensor)
    assert r.status_code==422,r.text

def test_extra_and_missing(client,sensor):
    assert client.post("/api/v1/predict",json={**sensor,"Machine failure":1}).status_code==422
    del sensor["type"];assert client.post("/api/v1/predict",json=sensor).status_code==422

def test_extrapolation(client,sensor):
    sensor["tool_wear"]=800
    j=client.post("/api/v1/predict",json=sensor).json()["predictions"][0]
    assert any(w["feature"]=="tool_wear" for w in j["out_of_training_range"])

def test_batch_matches_single(client,sensor):
    single=client.post("/api/v1/predict",json=sensor).json()["predictions"][0]
    batch=client.post("/api/v1/batch",json={"records":[sensor,sensor]}).json()["predictions"]
    assert len(batch)==2 and batch[0]["score"]==pytest.approx(single["score"])
    assert batch[1]["score"]==pytest.approx(single["score"]) and "explanation" not in batch[0]

def test_batch_limits(client,sensor):
    assert client.post("/api/v1/batch",json={"records":[]}).status_code==422
    assert client.post("/api/v1/batch",json={"records":[sensor]*201}).status_code==422

def make_csv(record,n=2):
    out=io.StringIO();writer=csv.DictWriter(out,fieldnames=RAW);writer.writeheader()
    for _ in range(n):writer.writerow(record)
    return out.getvalue()

def test_csv(client,sensor):
    r=client.post("/api/v1/batch/csv",json={"csv":make_csv(sensor)})
    assert r.status_code==200 and len(r.json()["predictions"])==2

def test_csv_bad_header(client):
    assert client.post("/api/v1/batch/csv",json={"csv":"a,b\n1,2"}).status_code==422

def test_csv_invalid_row(client,sensor):
    sensor["type"]="Q";r=client.post("/api/v1/batch/csv",json={"csv":make_csv(sensor)})
    assert r.status_code==422 and r.json()["detail"]["row"]==2

def test_csv_row_limit(client,sensor):
    assert client.post("/api/v1/batch/csv",json={"csv":make_csv(sensor,201)}).status_code==413

def test_csv_empty(client):
    assert client.post("/api/v1/batch/csv",json={"csv":",".join(RAW)+"\n"}).status_code==422

def test_csv_template(client):
    r=client.get("/api/v1/template.csv");assert r.status_code==200
    assert r.text.splitlines()[0]==",".join(RAW)
    assert client.post("/api/v1/batch/csv",json={"csv":r.text}).status_code==200

def test_ui_and_static(client):
    assert client.get("/").status_code==200
    assert "PredictIQ" in client.get("/").text
    assert client.get("/static/app.js").status_code==200
    assert client.get("/static/styles.css").status_code==200
    for p in ["class_balance.png","roc.png","precision_recall.png","sensor_distributions.png","shap_importance.png"]:
        r=client.get("/reports/"+p);assert r.status_code==200 and r.content.startswith(b"\x89PNG")
    assert client.get("/reports/model.joblib").status_code==404

def test_curves_and_docs(client):
    assert len(client.get("/api/v1/curves").json())==4
    assert client.get("/openapi.json").status_code==200

def test_malformed_quoted_csv(client):
    r=client.post("/api/v1/batch/csv",json={"csv":",".join(RAW)+'\n"L,300,310,1500,40,100'})
    assert r.status_code==422

def test_malformed_csv_header(client):
    assert client.post("/api/v1/batch/csv",json={"csv":'"unclosed quoted header'}).status_code==422
