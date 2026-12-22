# Final Project Readiness Checklist

| Requirement | Verification | Result | Status |
|---|---|---|---|
| Original dataset | Read-only inspection | 30,000 rows, preserved | Complete |
| Modular source | Source-code audit | Six focused modules plus app | Complete |
| NLP notebooks | File inspection | Five notebooks present | Complete |
| ANN | Artifact and source inspection | `priority_ann.keras`, features, training function | Complete |
| Saved traditional models | Artifact load | Three `.pkl` pipelines load | Complete |
| Evaluation | Recreated splits and saved report | Reported metrics reproduced | Complete |
| Tests | `python -m pytest -q` | 7 passed | Complete |
| App launch | Streamlit local server | Started successfully on port 8509 | Complete |
| README/requirements | File inspection | Present with Windows commands | Complete |
| GUI click-through | Browser isolated from local server | No browser form submission captured | Partially verified |

## Demonstration command

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

## Remaining limitations

Priority has conflicting labels for 2,093 unique feedback messages and only modest predictive quality. Perfect sentiment/complaint scores are likely template-dataset-specific. The final evaluator should manually submit one example through the locally opened browser; the application server itself has been verified, but the automated browser environment could not access its loopback address.

