import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import src.components.model_evaluation as eval_module
import src.pipeline.prediction as pred_module
from src.components.model_evaluation import ModelEvaluation
from src.entity import ModelEvaluationConfig
from src.pipeline.prediction import PredictionPipeline


def test_prediction_pipeline_enforces_truncation_and_returns_top_result(monkeypatch):
    captured = {}

    def fake_classifier(text, **kwargs):
        captured["text"] = text
        captured["kwargs"] = kwargs
        return [{"label": "bullish", "score": 0.912345}]

    def fake_pipeline_factory(task, model, tokenizer):
        captured["task"] = task
        captured["model"] = model
        captured["tokenizer"] = tokenizer
        return fake_classifier

    monkeypatch.setattr(pred_module, "pipeline", fake_pipeline_factory)

    pipe = PredictionPipeline(model_path="custom/model-dir")
    result = pipe.predict("Revenue surged 25% YoY.")

    assert captured["task"] == "text-classification"
    assert captured["model"] == "custom/model-dir"
    assert captured["tokenizer"] == "custom/model-dir"
    assert captured["kwargs"] == {"truncation": True, "max_length": 512}
    assert result == {"label": "bullish", "score": 0.912345}


def _setup_fake_evaluation_dependencies(monkeypatch):
    class FakeTrainer:
        def __init__(self, **kwargs):
            self.eval_dataset = kwargs["eval_dataset"]

        def predict(self, dataset):
            # 4 samples across 3 classes: 3 correct, 1 wrong -> acc=0.75
            logits = np.array(
                [
                    [5.0, 0.1, 0.1],  # pred 0 == label 0
                    [0.1, 5.0, 0.1],  # pred 1 == label 1
                    [0.1, 0.1, 5.0],  # pred 2 == label 2
                    [5.0, 0.1, 0.1],  # pred 0 != label 2
                ]
            )
            labels = np.array([0, 1, 2, 2])
            return SimpleNamespace(predictions=logits, label_ids=labels)

    monkeypatch.setattr(eval_module, "load_from_disk", lambda path: {"validation": ["s1", "s2", "s3", "s4"]})
    monkeypatch.setattr(eval_module.AutoTokenizer, "from_pretrained", lambda path: "fake-tokenizer")
    monkeypatch.setattr(
        eval_module.AutoModelForSequenceClassification, "from_pretrained", lambda path: "fake-model"
    )
    monkeypatch.setattr(eval_module, "TrainingArguments", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(eval_module, "Trainer", FakeTrainer)


def _setup_fake_mlflow(monkeypatch, default_tracking_uri: str):
    calls = {
        "set_tracking_uri": [],
        "set_registry_uri": [],
        "log_params": [],
        "log_metrics": [],
        "log_model": [],
    }

    class FakeRun:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

    fake_mlflow = SimpleNamespace(
        get_tracking_uri=lambda: default_tracking_uri,
        set_tracking_uri=lambda uri: calls["set_tracking_uri"].append(uri),
        set_registry_uri=lambda uri: calls["set_registry_uri"].append(uri),
        start_run=lambda: FakeRun(),
        log_params=lambda params: calls["log_params"].append(params),
        log_metrics=lambda metrics: calls["log_metrics"].append(metrics),
        transformers=SimpleNamespace(
            log_model=lambda **kwargs: calls["log_model"].append(kwargs)
        ),
    )
    monkeypatch.setattr(eval_module, "mlflow", fake_mlflow)
    return calls


def test_model_evaluation_skips_registration_on_local_sqlite_default(monkeypatch, tmp_path: Path):
    _setup_fake_evaluation_dependencies(monkeypatch)
    calls = _setup_fake_mlflow(monkeypatch, default_tracking_uri="sqlite:///local/mlflow.db")

    metrics_file = tmp_path / "metrics.json"
    config = ModelEvaluationConfig(
        root_dir=tmp_path,
        data_path=tmp_path / "data",
        model_path=tmp_path / "model",
        tokenizer_path=tmp_path / "model",
        metric_file_name=metrics_file,
        mlflow_uri="",
        all_params={"num_train_epochs": 3},
    )

    ModelEvaluation(config).evaluate_and_log()

    saved = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert saved["accuracy"] == pytest.approx(0.75)
    # Macro F1 for labels [0,1,2,2] vs preds [0,1,2,0]:
    # class 0 F1=2/3, class 1 F1=1.0, class 2 F1=2/3 -> macro avg = 7/9
    assert saved["f1_score"] == pytest.approx(7.0 / 9.0)

    assert calls["set_tracking_uri"] == []
    assert calls["set_registry_uri"] == []
    assert calls["log_params"] == [{"num_train_epochs": 3}]
    assert len(calls["log_model"]) == 1
    assert "registered_model_name" not in calls["log_model"][0]


def test_model_evaluation_registers_model_when_remote_uri_provided(monkeypatch, tmp_path: Path):
    _setup_fake_evaluation_dependencies(monkeypatch)
    calls = _setup_fake_mlflow(monkeypatch, default_tracking_uri="sqlite:///local/mlflow.db")

    metrics_file = tmp_path / "metrics.json"
    remote_uri = "https://dagshub.com/example/FinancialPhraseClassifier.mlflow"
    config = ModelEvaluationConfig(
        root_dir=tmp_path,
        data_path=tmp_path / "data",
        model_path=tmp_path / "model",
        tokenizer_path=tmp_path / "model",
        metric_file_name=metrics_file,
        mlflow_uri=remote_uri,
        all_params={"learning_rate": 2e-5},
    )

    ModelEvaluation(config).evaluate_and_log()

    assert calls["set_tracking_uri"] == [remote_uri]
    assert calls["set_registry_uri"] == [remote_uri]
    assert len(calls["log_model"]) == 1
    assert calls["log_model"][0]["registered_model_name"] == "FinBERT_Sentiment_Model"
    assert calls["log_model"][0]["task"] == "text-classification"
