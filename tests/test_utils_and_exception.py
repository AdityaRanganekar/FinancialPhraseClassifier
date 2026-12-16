import importlib
import json
import logging
from pathlib import Path
import sys

import pytest

import src.logger.logger as logger_module
from src.exception.exception import PhraserException
from src.utils.common import read_yaml, save_json


def test_phraser_exception_captures_active_traceback():
    with pytest.raises(PhraserException) as exc_info:
        try:
            1 / 0
        except ZeroDivisionError as err:
            raise PhraserException(err, sys) from err

    err_text = str(exc_info.value)
    assert exc_info.value.lineno is not None
    assert exc_info.value.file_name.endswith("test_utils_and_exception.py")
    assert "division by zero" in err_text


def test_phraser_exception_outside_except_block_does_not_crash():
    err = PhraserException("manual error outside except", sys)
    assert err.lineno is None
    assert err.file_name == "unknown"
    assert "manual error outside except" in str(err)


def test_read_yaml_and_save_json(tmp_path: Path):
    yaml_path = tmp_path / "sample.yaml"
    yaml_path.write_text("section:\n  learning_rate: 0.00002\n  epochs: 3\n", encoding="utf-8")

    loaded = read_yaml(yaml_path)
    assert loaded.section.epochs == 3
    assert loaded.section.learning_rate == pytest.approx(2e-5)

    empty_yaml = tmp_path / "empty.yaml"
    empty_yaml.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="yaml file is empty"):
        read_yaml(empty_yaml)

    nested_json = tmp_path / "nested" / "metrics.json"
    save_json(nested_json, {"accuracy": 0.8781})
    assert json.loads(nested_json.read_text(encoding="utf-8")) == {"accuracy": 0.8781}


def test_logger_stdout_only_by_default_without_creating_logs(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ENABLE_FILE_LOGGING", raising=False)

    reloaded = importlib.reload(logger_module)
    handler_types = [type(h) for h in reloaded.logger.handlers]

    assert logging.StreamHandler in handler_types
    assert logging.FileHandler not in handler_types
    assert not (tmp_path / "logs").exists()


def test_logger_creates_file_handler_only_when_enabled(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ENABLE_FILE_LOGGING", "true")

    reloaded = importlib.reload(logger_module)
    try:
        handler_types = [type(h) for h in reloaded.logger.handlers]
        assert logging.StreamHandler in handler_types
        assert logging.FileHandler in handler_types
        reloaded.logger.info("file logging check")
        log_files = list((tmp_path / "logs").glob("*.log"))
        assert len(log_files) == 1
        assert "file logging check" in log_files[0].read_text(encoding="utf-8")
    finally:
        monkeypatch.delenv("ENABLE_FILE_LOGGING", raising=False)
        importlib.reload(logger_module)
