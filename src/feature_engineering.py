"""Feature constructors shared by priority training and inference."""
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .preprocessing import clean_text

TEXT_COLUMN = "feedback_text"
STRUCTURED_COLUMNS = ["channel", "customer_type", "order_value", "days_as_customer"]
CATEGORICAL_COLUMNS = ["channel", "customer_type"]
NUMERIC_COLUMNS = ["order_value", "days_as_customer"]


def text_vectorizer(max_features: int = 5000) -> TfidfVectorizer:
    return TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2),
                           min_df=2, max_features=max_features, sublinear_tf=True)


def make_structured_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
        ("numeric", Pipeline([("scale", StandardScaler())]), NUMERIC_COLUMNS),
    ])


def make_combined_preprocessor(max_features: int = 5000) -> ColumnTransformer:
    return ColumnTransformer([
        ("text", text_vectorizer(max_features), TEXT_COLUMN),
        ("structured", make_structured_preprocessor(), STRUCTURED_COLUMNS),
    ])

