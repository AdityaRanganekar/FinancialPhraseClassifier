import logging
import os
import sys
from datetime import datetime

LOG_FORMAT = "[ %(asctime)s ] %(lineno)d %(name)s - %(levelname)s - %(message)s"
_TRUTHY_VALUES = {"1", "true", "yes"}


def _is_file_logging_enabled() -> bool:
    return os.environ.get("ENABLE_FILE_LOGGING", "").strip().lower() in _TRUTHY_VALUES


def configure_logger() -> logging.Logger:
    """Configure stdout-first logging; gate file output behind ENABLE_FILE_LOGGING."""
    finbert_logger = logging.getLogger("FinBERTLogger")
    finbert_logger.setLevel(logging.INFO)

    for handler in list(finbert_logger.handlers):
        handler.close()
        finbert_logger.removeHandler(handler)

    formatter = logging.Formatter(LOG_FORMAT)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    finbert_logger.addHandler(stream_handler)

    if _is_file_logging_enabled():
        logs_path = os.path.join(os.getcwd(), "logs")
        os.makedirs(logs_path, exist_ok=True)
        log_file = f"{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}.log"
        file_handler = logging.FileHandler(os.path.join(logs_path, log_file))
        file_handler.setFormatter(formatter)
        finbert_logger.addHandler(file_handler)

    return finbert_logger


logger = configure_logger()
