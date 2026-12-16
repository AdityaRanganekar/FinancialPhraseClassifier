from pathlib import Path
from types import SimpleNamespace
import sys

from fastapi.testclient import TestClient

import app as app_module


def test_index_health_and_predict_when_model_missing(monkeypatch, tmp_path: Path):
    missing_dir = tmp_path / "missing-model"
    monkeypatch.setattr(app_module, "MODEL_DIR", str(missing_dir))

    with TestClient(app_module.app) as client:
        root_res = client.get("/")
        assert root_res.status_code == 200
        assert "Swagger UI" in root_res.json()["message"]

        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json() == {"status": "ok", "model_loaded": False}

        predict_res = client.post("/predict", json={"text": "Revenue expanded 15%."})
        assert predict_res.status_code == 503
        assert predict_res.json() == {"detail": "Model artifact is not loaded."}


def test_predict_preloads_once_validates_inputs_and_sanitizes_errors(monkeypatch, tmp_path: Path):
    model_dir = tmp_path / "finbert-model"
    model_dir.mkdir()
    monkeypatch.setattr(app_module, "MODEL_DIR", str(model_dir))

    init_count = {"calls": 0}
    should_fail = {"flag": False}

    class StubPredictor:
        def __init__(self, model_path):
            init_count["calls"] += 1
            self.model_path = model_path

        def predict(self, text: str) -> dict:
            if should_fail["flag"]:
                raise RuntimeError("sensitive internal torch state /tmp/secret")
            return {"label": "bullish", "score": 0.923456}

    monkeypatch.setattr(app_module, "PredictionPipeline", StubPredictor)

    with TestClient(app_module.app) as client:
        assert init_count["calls"] == 1
        assert client.get("/health").json() == {"status": "ok", "model_loaded": True}

        res1 = client.post("/predict", json={"text": "Margins beat consensus."})
        res2 = client.post("/predict", json={"text": "Guidance raised for FY26."})
        assert res1.status_code == 200
        assert res2.status_code == 200
        assert res1.json() == {
            "text": "Margins beat consensus.",
            "sentiment": "bullish",
            "confidence": 0.9235,
        }
        # Confirm singleton predictor reused across requests
        assert init_count["calls"] == 1

        # Input length and whitespace validation
        assert client.post("/predict", json={"text": ""}).status_code == 422
        assert client.post("/predict", json={"text": "   \t\n  "}).status_code == 422
        assert client.post("/predict", json={"text": "a" * 2001}).status_code == 422
        assert client.post("/predict", json={"text": "a" * 2000}).status_code == 200

        # Sanitized 500 error without internal tracebacks or input echo
        should_fail["flag"] = True
        err_res = client.post("/predict", json={"text": "Secret client ticker query"})
        assert err_res.status_code == 500
        assert err_res.json() == {"detail": "An internal sentiment prediction error occurred."}
        assert "sensitive internal torch state" not in err_res.text
        assert "Secret client ticker query" not in err_res.text


def test_train_endpoint_auth_method_and_background_execution(monkeypatch, tmp_path: Path):
    model_dir = tmp_path / "finbert-model"
    model_dir.mkdir()
    monkeypatch.setattr(app_module, "MODEL_DIR", str(model_dir))
    monkeypatch.setenv("TRAIN_API_KEY", "super-secret-train-key")

    subproc_calls = []
    init_calls = {"count": 0}

    class StubPredictor:
        def __init__(self, model_path):
            init_calls["count"] += 1

        def predict(self, text: str) -> dict:
            return {"label": "neutral", "score": 0.8}

    def fake_subprocess_run(cmd, check=False):
        subproc_calls.append((cmd, check))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(app_module, "PredictionPipeline", StubPredictor)
    monkeypatch.setattr(app_module.subprocess, "run", fake_subprocess_run)

    with TestClient(app_module.app) as client:
        assert init_calls["count"] == 1

        # GET /train must reject with 405
        assert client.get("/train").status_code == 405

        # Missing or wrong API key -> 401
        assert client.post("/train").status_code == 401
        assert client.post("/train", headers={"X-API-Key": "wrong-key"}).status_code == 401
        assert subproc_calls == []

        # Valid API key -> 200, schedules background pipeline & reloads predictor
        ok_res = client.post("/train", headers={"X-API-Key": "super-secret-train-key"})
        assert ok_res.status_code == 200
        assert "background" in ok_res.json()["message"].lower()
        assert subproc_calls == [([sys.executable, "main.py"], True)]
        assert init_calls["count"] == 2


def test_cors_allows_configured_origin_and_blocks_untrusted(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(app_module, "MODEL_DIR", str(tmp_path / "missing"))

    with TestClient(app_module.app) as client:
        allowed_res = client.options(
            "/predict",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert allowed_res.status_code == 200
        assert allowed_res.headers.get("access-control-allow-origin") == "http://localhost:5173"
        assert allowed_res.headers.get("access-control-allow-credentials") == "true"

        blocked_res = client.options(
            "/predict",
            headers={
                "Origin": "https://untrusted.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert "access-control-allow-origin" not in blocked_res.headers
