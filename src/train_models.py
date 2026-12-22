"""Reproducible end-to-end training command for the capstone project.

Run from the repository root: ``.venv\\Scripts\\python -m src.train_models``.
"""
from pathlib import Path
import json
import random
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from .evaluation import evaluate_classifier, save_metrics
from .feature_engineering import (NUMERIC_COLUMNS, STRUCTURED_COLUMNS,
                                  make_combined_preprocessor, make_structured_preprocessor,
                                  text_vectorizer)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "customer_feedback.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
SEED = 42


def set_seed():
    random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)


def load_data():
    df = pd.read_csv(DATA)
    required = {"feedback_id", "feedback_text", "sentiment", "complaint_type", "priority", *STRUCTURED_COLUMNS}
    missing = required - set(df.columns)
    if missing or df.empty or df["feedback_text"].isna().any():
        raise ValueError(f"Dataset validation failed; missing columns: {sorted(missing)}")
    return df


def grouped_split(df, target):
    splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    train_idx, test_idx = next(splitter.split(df, df[target], groups=df["feedback_text"]))
    return df.iloc[train_idx], df.iloc[test_idx]


def generate_eda_figures(df):
    """Persist compact EDA figures without modifying the source dataset."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, column in zip(axes, ["sentiment", "complaint_type", "priority"]):
        sns.countplot(data=df, x=column, order=df[column].value_counts().index, ax=ax)
        ax.set_title(f"{column.replace('_', ' ').title()} distribution")
        ax.tick_params(axis="x", rotation=35)
    fig.tight_layout(); fig.savefig(FIGURES / "label_distributions.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, column in zip(axes, NUMERIC_COLUMNS):
        sns.boxplot(x=df[column], ax=ax); ax.set_title(f"{column} outliers")
    fig.tight_layout(); fig.savefig(FIGURES / "numeric_outliers.png", dpi=160); plt.close(fig)


def train_text_task(df, target, filename, friendly_name):
    train, test = grouped_split(df, target)
    # Hyperparameter search satisfies the tuning requirement while keeping repeated text groups together.
    cv = GroupShuffleSplit(n_splits=3, test_size=.2, random_state=SEED)
    base = Pipeline([("tfidf", text_vectorizer()), ("model", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED))])
    search = GridSearchCV(base, {"tfidf__ngram_range": [(1, 1), (1, 2)], "model__C": [0.5, 1.0, 2.0]},
                          scoring="f1_macro", cv=cv, n_jobs=-1, refit=True)
    search.fit(train["feedback_text"], train[target], groups=train["feedback_text"])
    candidates = {
        "multinomial_nb": Pipeline([("tfidf", text_vectorizer()), ("model", MultinomialNB())]),
        "linear_svm": Pipeline([("tfidf", text_vectorizer()), ("model", LinearSVC(C=1.0))]),
        "tuned_logistic_regression": search.best_estimator_,
    }
    scores = {}
    for name, model in candidates.items():
        if name != "tuned_logistic_regression": model.fit(train["feedback_text"], train[target])
        scores[name] = float(accuracy_score(test[target], model.predict(test["feedback_text"])))
    best_name = max(scores, key=scores.get)
    best = candidates[best_name]
    joblib.dump(best, MODELS / filename)
    metrics = evaluate_classifier(friendly_name, test[target], best.predict(test["feedback_text"]), sorted(df[target].unique()), FIGURES)
    metrics.update({"split": "GroupShuffleSplit by feedback_text (20% test)", "model_selection": scores,
                    "selected_model": best_name, "grid_search_best_params": search.best_params_})
    return metrics


def priority_experiments(df):
    train, test = train_test_split(df, test_size=.2, random_state=SEED, stratify=df["priority"])
    labels = sorted(df.priority.unique())
    specs = {
        "text_only": (Pipeline([("tfidf", text_vectorizer()), ("model", LogisticRegression(max_iter=1200, class_weight="balanced", random_state=SEED))]), ["feedback_text"]),
        "structured_only": (Pipeline([("features", make_structured_preprocessor()), ("model", LogisticRegression(max_iter=1200, class_weight="balanced", random_state=SEED))]), STRUCTURED_COLUMNS),
        "combined": (Pipeline([("features", make_combined_preprocessor()), ("model", LogisticRegression(max_iter=1200, class_weight="balanced", random_state=SEED))]), ["feedback_text", *STRUCTURED_COLUMNS]),
    }
    result, fitted = {}, {}
    for name, (model, columns) in specs.items():
        train_input = train.feedback_text if columns == ["feedback_text"] else train[columns]
        test_input = test.feedback_text if columns == ["feedback_text"] else test[columns]
        model.fit(train_input, train.priority)
        prediction = model.predict(test_input)
        result[name] = evaluate_classifier(f"priority_{name}", test.priority, prediction, labels, FIGURES)
        fitted[name] = model
    joblib.dump(fitted["combined"], MODELS / "priority_pipeline.pkl")
    # Group-held-out measurement explicitly quantifies the much harder unseen-text case.
    grouped_train, grouped_test = grouped_split(df, "priority")
    grouped_model = specs["combined"][0]
    grouped_model.fit(grouped_train[["feedback_text", *STRUCTURED_COLUMNS]], grouped_train.priority)
    result["combined_group_held_out_accuracy"] = round(float(accuracy_score(grouped_test.priority, grouped_model.predict(grouped_test[["feedback_text", *STRUCTURED_COLUMNS]]))), 4)
    return train, test, result


def train_ann(train, test):
    """Train ANN on reduced TF-IDF plus structured variables; save feature artifacts."""
    text = text_vectorizer(3000)
    svd = TruncatedSVD(n_components=100, random_state=SEED)
    structured = make_structured_preprocessor()
    train_text = svd.fit_transform(text.fit_transform(train.feedback_text))
    test_text = svd.transform(text.transform(test.feedback_text))
    train_struct = structured.fit_transform(train[STRUCTURED_COLUMNS])
    test_struct = structured.transform(test[STRUCTURED_COLUMNS])
    x_train = np.hstack([train_text, np.asarray(train_struct)])
    x_test = np.hstack([test_text, np.asarray(test_struct)])
    encoder = LabelEncoder(); y_train = encoder.fit_transform(train.priority); y_test = encoder.transform(test.priority)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(x_train.shape[1],)),
        tf.keras.layers.Dense(96, activation="relu"), tf.keras.layers.Dropout(.25),
        tf.keras.layers.Dense(48, activation="relu"), tf.keras.layers.Dropout(.15),
        tf.keras.layers.Dense(len(encoder.classes_), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    early = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    history = model.fit(x_train, y_train, validation_split=.15, epochs=30, batch_size=128, callbacks=[early], verbose=0)
    pred = encoder.inverse_transform(model.predict(x_test, verbose=0).argmax(axis=1))
    model.save(MODELS / "priority_ann.keras")
    joblib.dump({"tfidf": text, "svd": svd, "structured": structured, "label_encoder": encoder}, MODELS / "priority_ann_features.pkl")
    metrics = evaluate_classifier("priority_ann", test.priority, pred, list(encoder.classes_), FIGURES)
    metrics.update({"epochs_trained": len(history.history["loss"]), "representation": "TF-IDF (3000 max features) -> SVD(100) + scaled/encoded structured features"})
    return metrics


def write_report(df, metrics):
    conflict_count = int((df.groupby("feedback_text").priority.nunique() > 1).sum())
    text = f"""# Evaluation Report

Generated by `python -m src.train_models` using a fixed random seed ({SEED}). Results below are test-set results from the saved run, not estimates or targets.

## Dataset validation

- Rows: {len(df):,}; columns: {len(df.columns)}; missing values: {int(df.isna().sum().sum())}.
- Unique feedback texts: {df.feedback_text.nunique():,}; repeated text rows: {len(df) - df.feedback_text.nunique():,}.
- Priority conflicts: {conflict_count:,} distinct feedback texts map to more than one priority. This is inherent label ambiguity, not cleaned away.

## Metrics

```json
{json.dumps(metrics, indent=2)}
```

## Interpretation and limitations

Sentiment and complaint results use group-held-out feedback text, preventing identical messages in train and test. Priority's primary comparison uses a stratified row split because its structured fields may legitimately distinguish duplicate text; this can still be optimistic when duplicate wording crosses partitions. The separately reported combined group-held-out score measures unseen feedback wording and should be preferred for that use case. Priority labels conflict for identical text, so no text-only model can reliably resolve every row. Confidence represents model probability, not certainty or business urgency.
"""
    (REPORTS / "evaluation_report.md").write_text(text, encoding="utf-8")


def main():
    set_seed(); MODELS.mkdir(exist_ok=True); FIGURES.mkdir(parents=True, exist_ok=True)
    df = load_data()
    generate_eda_figures(df)
    metrics = {
        "sentiment": train_text_task(df, "sentiment", "sentiment_pipeline.pkl", "sentiment"),
        "complaint_type": train_text_task(df, "complaint_type", "complaint_pipeline.pkl", "complaint_type"),
    }
    priority_train, priority_test, priority = priority_experiments(df)
    metrics["priority"] = priority
    metrics["priority_ann"] = train_ann(priority_train, priority_test)
    save_metrics(metrics, REPORTS / "metrics.json")
    write_report(df, metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

