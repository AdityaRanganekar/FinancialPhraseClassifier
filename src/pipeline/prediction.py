import os
from transformers import pipeline


class PredictionPipeline:
    def __init__(self, model_path: str | None = None):
        self.model_path = model_path or os.path.join("artifacts", "model_trainer", "finbert-model")
        self.classifier = pipeline(
            "text-classification",
            model=self.model_path,
            tokenizer=self.model_path,
        )

    def predict(self, text: str) -> dict:
        # Enforce BERT's 512-token ceiling to avoid tensor shape errors on long strings
        prediction = self.classifier(text, truncation=True, max_length=512)[0]
        return prediction
