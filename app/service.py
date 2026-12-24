from pathlib import Path
import hashlib,json,threading,time,uuid
import joblib
import numpy as np
import pandas as pd
from ml.features import RAW,NUM
from ml.explain import make_explainer,explain_with
class Predictor:
    def __init__(self, root:Path):
        self.root=root
        self.report=json.loads((root/"reports/metrics.json").read_text(encoding="utf-8"))
        self.curves=json.loads((root/"reports/curves.json").read_text(encoding="utf-8"))
        path=root/"model.joblib"
        if hashlib.sha256(path.read_bytes()).hexdigest()!=self.report["model_sha256"]:
            raise RuntimeError("Model checksum mismatch. Use the original release or retrain.")
        # Only trusted local release artifacts. Never deserialize uploaded models.
        self.artifact=joblib.load(path)
        if self.artifact["raw_features"]!=RAW: raise RuntimeError("Model input schema mismatch")
        self.pipeline=self.artifact["pipeline"]
        self.threshold=float(self.artifact["threshold"])
        self.model_name=self.artifact["model_name"]
        self.explainer=make_explainer(self.pipeline.named_steps["model"],self.artifact["background"])
        self.lock=threading.Lock()

    def predict(self,records,explain=True):
        start=time.perf_counter()
        data=[r.model_dump() for r in records]
        frame=pd.DataFrame(data,columns=RAW)
        # Serialize access to the explainer and fitted pipeline per process.
        with self.lock:
            scores=self.pipeline.predict_proba(frame)[:,1]
            if explain:
                matrix=self.pipeline[:-1].transform(frame)
                values,base=explain_with(self.explainer,matrix)
        results=[]
        for i,(r,s) in enumerate(zip(data,scores)):
            warnings=[]
            for k in NUM:
                bounds=self.artifact["ranges"][k]
                if not bounds["min"]<=r[k]<=bounds["max"]:
                    warnings.append({"feature":k,"value":r[k],"training_min":bounds["min"],"training_max":bounds["max"]})
            result={"id":str(uuid.uuid4()),"score":float(s),"threshold":self.threshold,"flagged":bool(s>=self.threshold),"model":self.model_name,
                    "out_of_training_range":warnings,"sensors":r}
            if explain:
                result["explanation"]={"base_value":float(base[i]),"output_space":self.report["shap_output"],"contributions":sorted(
                    [{"feature":str(k),"value":float(v)} for k,v in zip(self.artifact["feature_names"],values[i])],key=lambda a:-abs(a["value"]))}
            results.append(result)
        return {"predictions":results,"latency_ms":round((time.perf_counter()-start)*1000,2)}
