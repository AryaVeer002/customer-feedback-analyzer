from src.prediction import FeedbackPredictor
import pytest


@pytest.fixture(scope="module")
def predictor():
    return FeedbackPredictor()


def test_prediction_returns_valid_labels(predictor):
    result = predictor.analyze("The parcel was late and I need help", "Email", "Returning", 99.0, 100)
    assert result["sentiment"].label in {"Positive", "Neutral", "Negative"}
    assert result["priority"].label in {"Low", "Medium", "High"}
    assert result["complaint_type"].label


def test_short_and_long_feedback_are_accepted(predictor):
    assert predictor.analyze("bad")["priority"].label in {"Low", "Medium", "High"}
    assert predictor.analyze("Delayed delivery. " * 300)["sentiment"].label in {"Positive", "Neutral", "Negative"}

