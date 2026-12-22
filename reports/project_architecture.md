# Project Architecture

```mermaid
flowchart LR
  CSV[data/customer_feedback.csv] --> V[load_data validation]
  V --> T[train_models.py]
  T --> S[TF-IDF text pipelines]
  T --> P[Combined priority pipeline]
  T --> A[TF-IDF -> SVD + structured ANN]
  S --> M[models/*.pkl]
  P --> M
  A --> K[priority_ann.keras]
  M --> I[prediction.py]
  I --> UI[app.py Streamlit]
  T --> R[reports/ metrics and figures]
```

## Training flow

1. `load_data` checks required schema and non-empty text.
2. Text cleaning lowercases and collapses whitespace. It avoids aggressive stopword removal or stemming because complaint wording can be meaningful.
3. TF-IDF converts uni/bi-grams to sparse weighted features. For priority, categorical fields are one-hot encoded and numeric fields scaled.
4. Sentiment and complaint fit group-held-out pipelines. Priority compares three logistic-regression pipelines. The ANN consumes reduced TF-IDF plus structured vectors.
5. Metrics and matrices are written to `reports`; selected artifacts are serialized with joblib/Keras.

## Inference flow

```mermaid
sequenceDiagram
  participant U as User
  participant UI as Streamlit
  participant FP as FeedbackPredictor
  participant M as Saved pipelines
  U->>UI: feedback and optional context
  UI->>FP: analyze(...)
  FP->>FP: validate and clean input
  FP->>M: predict / predict_proba
  M-->>FP: labels and probabilities
  FP-->>UI: three PredictionResult objects
  UI-->>U: sentiment, complaint, priority, confidence
```

## Module map

- `preprocessing.py`: conservative text and context validation.
- `feature_engineering.py`: shared TF-IDF, encoder, scaler, and combined transformer definitions.
- `train_models.py`: reproducible orchestration and persistence.
- `evaluation.py`: metric and figure generation.
- `prediction.py`: local artifact loader and one-message inference façade.
- `app.py`: presentation only; it does not train a model.

