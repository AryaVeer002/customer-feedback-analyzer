# AI-Powered Customer Feedback Analyzer

This capstone project predicts customer-feedback sentiment, complaint type, and priority from 30,000 labelled support records. It uses local scikit-learn pipelines for the Streamlit application and includes a TensorFlow/Keras priority ANN for comparison.

## Dataset

`data/customer_feedback.csv` contains 30,000 rows with feedback text, three labels, channel, customer type, order value, and customer tenure. `feedback_id` is deliberately excluded from all models. The data has 2,154 unique feedback messages; duplicated text is preserved. Priority is intrinsically ambiguous: the same text has multiple priority labels for 2,093 messages. See the evaluation report before interpreting priority confidence.

## Architecture

```
data/                 source CSV
src/                  preprocessing, features, training, evaluation, inference
models/               saved pipelines, ANN, and ANN feature artifacts
reports/              metrics, analysis report, and confusion matrices
tests/                automated checks
app.py                Streamlit UI
```

## Models

- Sentiment and complaint type: TF-IDF word/bi-gram pipelines, with a group-aware split by feedback text and a tuned logistic-regression candidate.
- Priority: text-only, structured-only, and combined text-plus-structured logistic-regression models are compared. The combined pipeline is used for app inference.
- Priority ANN: TF-IDF reduced with TruncatedSVD, concatenated with encoded/scaled customer fields, then passed to a feed-forward Keras network with early stopping.

Actual metrics and selected algorithms are generated in `reports/evaluation_report.md` and `reports/metrics.json` after training. No metric is hard-coded in this README.

## Install and train

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.train_models
python -m pytest -q
```

## Run the app

Train once, then run:

```powershell
streamlit run app.py
```

Enter the feedback and optional customer context, then select **Analyze feedback**. All predictions come from the saved model artifacts; inference never retrains.

## Evaluation approach and limitations

Sentiment and complaint evaluation holds entire feedback-text groups out of test data, preventing exact-message leakage. The priority comparison uses a stratified row split so that customer context can be tested, and also reports a stricter group-held-out result for previously unseen wording. Since priority labels conflict for identical messages, model confidence is not a reliable operational urgency score. This dataset should not be the sole basis for consequential routing without human review and more consistent labels.

## Screenshots

Run the Streamlit app locally to capture deployment-specific screenshots. Confusion matrices from the latest training run are saved under `reports/figures/`.

