from pathlib import Path
import json
import pytest
from fastapi.testclient import TestClient
from app.main import app
ROOT=Path(__file__).resolve().parents[1]
@pytest.fixture(scope="session")
def root():return ROOT
@pytest.fixture(scope="session")
def report(root):return json.loads((root/"artifacts/reports/metrics.json").read_text(encoding="utf-8"))
@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:yield c
@pytest.fixture
def sensor(report):return dict(report["examples"][0]["sensors"])
