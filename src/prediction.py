"""Load saved artifacts and provide validated, local-only inference."""
from dataclasses import dataclass
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .preprocessing import validate_customer_context, validate_feedback_text

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


@dataclass
class PredictionResult:
    label: str
    confidence: float | None


class FeedbackPredictor:
    def __init__(self, models_dir: Path = MODELS):
        self.sentiment = joblib.load(models_dir / "sentiment_pipeline.pkl")
        self.complaint = joblib.load(models_dir / "complaint_pipeline.pkl")
        self.priority = joblib.load(models_dir / "priority_pipeline.pkl")

    @staticmethod
    def _predict(pipeline, frame) -> PredictionResult:
        label = str(pipeline.predict(frame)[0])
        confidence = None
        if hasattr(pipeline, "predict_proba"):
            confidence = float(np.max(pipeline.predict_proba(frame)[0]))
        return PredictionResult(label, confidence)

    def analyze(self, feedback_text, channel="Website", customer_type="New", order_value=0.0, days_as_customer=0):
        text = validate_feedback_text(feedback_text)
        channel, customer_type, order_value, days_as_customer = validate_customer_context(
            channel, customer_type, order_value, days_as_customer
        )
        text_frame = pd.Series([text])
        priority_frame = pd.DataFrame([{
            "feedback_text": text, "channel": channel, "customer_type": customer_type,
            "order_value": order_value, "days_as_customer": days_as_customer,
        }])
        return {
            "sentiment": self._predict(self.sentiment, text_frame),
            "complaint_type": self._predict(self.complaint, text_frame),
            "priority": self._predict(self.priority, priority_frame),
        }

