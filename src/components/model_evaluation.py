from urllib.parse import urlparse
import mlflow
import numpy as np
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
from src.entity import ModelEvaluationConfig
from src.logger.logger import logger
from src.utils.common import save_json

_REMOTE_MLFLOW_SCHEMES = {"http", "https", "databricks"}


class ModelEvaluation:
    def __init__(self, config: ModelEvaluationConfig):
        self.config = config

    def evaluate_and_log(self):
        logger.info("Loading dataset and model for evaluation...")
        dataset = load_from_disk(self.config.data_path)
        tokenizer = AutoTokenizer.from_pretrained(self.config.tokenizer_path)
        model = AutoModelForSequenceClassification.from_pretrained(self.config.model_path)

        training_args = TrainingArguments(
            output_dir=self.config.root_dir,
            per_device_eval_batch_size=16,
            use_cpu=True,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            processing_class=tokenizer,
            eval_dataset=dataset["validation"],
        )

        logger.info("Running evaluation on validation set...")
        predictions = trainer.predict(dataset["validation"])
        preds = np.argmax(predictions.predictions, axis=-1)
        labels = predictions.label_ids

        eval_metrics = {
            "accuracy": float(accuracy_score(labels, preds)),
            "f1_score": float(f1_score(labels, preds, average="macro")),
        }

        save_json(path=self.config.metric_file_name, data=eval_metrics)

        # Gate remote MLflow registration strictly on an explicit remote tracking URI
        # because MLflow 3.x defaults local tracking URIs to sqlite:///.../mlflow.db
        mlflow_uri = (self.config.mlflow_uri or "").strip()
        scheme = urlparse(mlflow_uri).scheme.lower()
        is_remote = bool(mlflow_uri) and scheme in _REMOTE_MLFLOW_SCHEMES

        if is_remote:
            mlflow.set_tracking_uri(mlflow_uri)
            mlflow.set_registry_uri(mlflow_uri)

        with mlflow.start_run():
            mlflow.log_params(dict(self.config.all_params))
            mlflow.log_metrics(eval_metrics)

            if is_remote:
                mlflow.transformers.log_model(
                    transformers_model={"model": model, "tokenizer": tokenizer},
                    name="model",
                    task="text-classification",
                    registered_model_name="FinBERT_Sentiment_Model",
                )
            else:
                mlflow.transformers.log_model(
                    transformers_model={"model": model, "tokenizer": tokenizer},
                    name="model",
                )

        if is_remote:
            logger.info("Metrics and model successfully logged to remote MLflow registry.")
        else:
            logger.info("Metrics and model successfully logged locally via MLflow.")
