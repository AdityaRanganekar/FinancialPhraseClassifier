import json
from pathlib import Path

from box import ConfigBox
from box.exceptions import BoxValueError
from ensure import ensure_annotations
import yaml

from src.logger.logger import logger


@ensure_annotations
def read_yaml(path_to_yaml: Path) -> ConfigBox:
    with open(path_to_yaml) as yaml_file:
        content = yaml.safe_load(yaml_file)
    if content is None:
        raise ValueError("yaml file is empty")
    try:
        box_content = ConfigBox(content)
    except BoxValueError as exc:
        raise ValueError("yaml file is empty") from exc
    logger.info(f"yaml file: {path_to_yaml} loaded successfully")
    return box_content


@ensure_annotations
def save_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=4)
    logger.info(f"json file saved at: {path}")
