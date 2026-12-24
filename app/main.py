import csv, io, logging, os
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import ValidationError
from app.schemas import Sensors,Batch,CsvBatch
from app.service import Predictor
from ml.features import RAW
ROOT=Path(__file__).resolve().parents[1]
ARTIFACTS=Path(os.environ.get("PREDICTIQ_ARTIFACTS",ROOT/"artifacts")).resolve()
logger=logging.getLogger("predictiq")
@asynccontextmanager
async def lifespan(app:FastAPI):
    app.state.predictor=Predictor(ARTIFACTS)
    yield

app=FastAPI(title="PredictIQ — Predictive Maintenance",version="1.0.0",description="Experimental AI4I sensor classification, not a safety-certified maintenance system.",lifespan=lifespan)
def predictor():
    return app.state.predictor
@app.get("/api/v1/health")
def health():
    p=predictor()
    return {"status":"ok","model":p.model_name,"model_sha256":p.report["model_sha256"]}
@app.get("/api/v1/report")
def report():
    return predictor().report
@app.get("/api/v1/curves")
def curves():
    return predictor().curves
@app.post("/api/v1/predict")
def predict(sensors:Sensors):
    return predictor().predict([sensors])
@app.post("/api/v1/batch")
def batch(data:Batch):
    return predictor().predict(data.records,explain=False)
@app.post("/api/v1/batch/csv")
def csv_batch(payload:CsvBatch):
    reader=csv.DictReader(io.StringIO(payload.csv.lstrip("\ufeff")),strict=True)
    records=[]
    try:
        if reader.fieldnames is None or len(reader.fieldnames)!=len(RAW) or set(reader.fieldnames)!=set(RAW):
            raise HTTPException(422,"CSV headers must be exactly: "+", ".join(RAW))
        for i,row in enumerate(reader,start=2):
            if len(records)>=200: raise HTTPException(413,"Maximum 200 data rows per CSV")
            try: records.append(Sensors.model_validate(row))
            except ValidationError as e:
                raise HTTPException(422,detail={"row":i,"errors":[{"field":".".join(map(str,t["loc"])),"message":t["msg"]} for t in e.errors()]}) from e
    except csv.Error as e: raise HTTPException(422,"Invalid CSV") from e
    if not records: raise HTTPException(422,"CSV has no records")
    return predictor().predict(records,explain=False)
@app.get("/api/v1/template.csv")
def template():
    return FileResponse(ROOT/"data/input_template.csv",media_type="text/csv",filename="predictiq_input_template.csv")
# Expose only published reports, never model files or tracking metadata.
app.mount("/reports",StaticFiles(directory=ARTIFACTS/"reports"),name="reports")
app.mount("/static",StaticFiles(directory=ROOT/"static"),name="static")
@app.get("/")
def index():
    return FileResponse(ROOT/"static/index.html")
