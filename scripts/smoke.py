"""Run against a started API: python scripts/smoke.py."""
import json,urllib.request
BASE="http://127.0.0.1:8012"
def request(path,payload=None):
    req=urllib.request.Request(BASE+path,data=None if payload is None else json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=30) as response:return json.loads(response.read())
def main():
    health=request("/api/v1/health");report=request("/api/v1/report");assert health["status"]=="ok"
    for ex in report["examples"]:
        result=request("/api/v1/predict",ex["sensors"])["predictions"][0]
        assert result["flagged"]==(result["score"]>=result["threshold"])
        assert result["explanation"]["contributions"]
        print(ex["label"],"score",round(result["score"],4),"flagged",result["flagged"])
    r=request("/api/v1/batch",{"records":[v["sensors"] for v in report["examples"]]})
    assert len(r["predictions"])==2
    print("PASS: live health, report, 2 explained predictions and batch")
if __name__=="__main__":main()
