from pathlib import Path
import pandas as pd
from src.train_models import load_data
from src.prediction import MODELS


def test_data_loads_with_expected_schema():
    data = load_data()
    assert data.shape == (30000, 9)
    assert data.feedback_id.is_unique


def test_saved_model_artifacts_exist():
    for name in ["sentiment_pipeline.pkl", "complaint_pipeline.pkl", "priority_pipeline.pkl", "priority_ann.keras"]:
        assert (MODELS / name).is_file()

