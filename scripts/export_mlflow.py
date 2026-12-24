"""Export measured run metadata without machine-local paths or personal environment tags."""
import argparse,json,os
from pathlib import Path
os.environ["MLFLOW_DISABLE_TELEMETRY"]="true"
os.environ["DO_NOT_TRACK"]="true"
from mlflow import MlflowClient
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--tracking",type=Path,default=Path("artifacts/mlruns"))
    p.add_argument("--output",type=Path,default=Path("docs/mlflow_runs.json"))
    args=p.parse_args()
    client=MlflowClient(tracking_uri=args.tracking.resolve().as_uri())
    experiments=client.search_experiments()
    export=[]
    for exp in experiments:
        for run in client.search_runs([exp.experiment_id]):
            export.append({"experiment":exp.name,"run_id":run.info.run_id,"run_name":run.info.run_name,
                           "status":run.info.status,"params":run.data.params,"metrics":run.data.metrics})
    if not export:raise SystemExit("No MLflow runs found")
    args.output.write_text(json.dumps(export,indent=2,allow_nan=False),encoding="utf-8")
    print(f"Exported {len(export)} local MLflow runs.")
if __name__=="__main__":main()
