# Application Testing

## Automated and direct inference tests

| Case | Expected outcome | Actual outcome | Status |
|---|---|---|---|
| `python -m pytest -q` | All checks pass | 7 passed | Pass |
| Model loading | Saved `.pkl` files load without training | `FeedbackPredictor()` loaded all three pipelines | Pass |
| Empty feedback | Clear validation error | `Feedback text cannot be empty.` | Pass |
| Short feedback (`bad`) | Three labels and probabilities | All labels returned | Pass |
| Normal delivery complaint | Three labels and probabilities | Negative, Packaging, Low returned | Pass |
| Long feedback (250 repetitions) | No failure | All labels returned | Pass |
| Invalid order value | Clear validation error | Negative/invalid values rejected | Pass |
| Local launch | Streamlit starts | Uvicorn reported local URL on port 8509 | Pass |

## Interface verification

The app uses a `st.form`, text area, select boxes, non-negative numeric controls, an Analyze button, three result columns, and per-model probability confidence. The confidence is the maximum class probability returned by each saved probabilistic pipeline; it is not an operational certainty score. The application does not load or invoke the ANN because the selected production priority artifact is the combined logistic-regression pipeline.

A browser automation session could not reach `http://localhost:8509` because its browser environment is network-isolated (`ERR_CONNECTION_TIMED_OUT`), despite the server successfully starting in the project environment. Therefore, a physical browser click-through was not claimed. Direct predictor integration tests exercised the same application inference path, and local launch was verified.

## Final status

No application bug was found. For a final on-machine demonstration, run the command in the README and submit one feedback entry manually in the local browser.

