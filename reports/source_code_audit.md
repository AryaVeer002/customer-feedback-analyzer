# Source Code Audit

## Scope and result

Audited `app.py`, all `src/` modules, tests, notebooks, requirements, model artifacts, reports, and README on 2026-12-22. The project is modular, Windows-compatible, and uses local serialized models. No training/inference preprocessing mismatch or target-feature leakage was found.

## Module review

| Component | Purpose | Finding |
|---|---|---|
| `app.py` | Streamlit form and result display | Loads a cached predictor; values are not hard-coded. Added a safe catch-all UI message after expected validation errors. |
| `preprocessing.py` | Text and customer-context validation | `clean_text` lowercases and normalizes whitespace, deliberately retaining punctuation and terms. Added non-negative, finite numeric validation. |
| `feature_engineering.py` | Reusable TF-IDF/structured transformers | The same constructors are used by training. Combined features are text, channel, customer type, order value, and tenure. |
| `train_models.py` | Validation, fitting, evaluation, persistence | Paths use `pathlib`; fixed seed 42. Removed unused imports during this audit. |
| `prediction.py` | Artifact loading and inference | Loads model pipelines once per predictor and uses pipeline `predict_proba` where available. |
| `evaluation.py` | Metrics and confusion matrices | Computes accuracy, macro F1, full classification report, and labelled matrices. |

## Data-leakage review

- `feedback_id` is required for data validation but never passed to a transformer or estimator.
- Sentiment and complaint use `GroupShuffleSplit(groups=feedback_text)`, so exact feedback text cannot occur in both partitions.
- Each TF-IDF, one-hot encoder, scaler, SVD, and label encoder is fitted only on the corresponding training partition. Test data is transformed with fitted objects.
- Priority uses a stratified row split for the primary text/structured comparison, then separately measures a group-held-out combined model. The row split may contain matching feedback wording in both partitions; this is disclosed rather than hidden.
- ANN early stopping uses a random validation fraction inside its training partition. It does not touch the outer test set, but duplicate texts can cross its internal train/validation boundary; this is a minor model-selection optimism risk.

## Improvements made

1. Removed unused `RandomForestClassifier`, `StratifiedKFold`, and unused feature imports.
2. Added `validate_customer_context` for empty categorical fields, non-finite values, and negative order/tenure values.
3. Added short/long inference and invalid-context tests; the suite now has seven tests.
4. Added a generic Streamlit error message while preserving specific user-correctable messages.

## Recommendations

- Replace ambiguous priority labels with an auditable business rubric before production use.
- Use group-aware validation for the ANN's inner validation set if tuning the ANN further.
- Expand tests to mock Streamlit widgets and assert the visible error/result messages in a browser-capable CI environment.
- The notebooks are lightweight launch/learning notebooks; use the reusable module as the canonical executable workflow.

