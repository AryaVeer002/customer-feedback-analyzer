"""Evaluation helpers that persist auditable metrics and figures."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def evaluate_classifier(name, y_true, y_pred, labels, figures_dir: Path):
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "classification_report": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
    }
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set(xlabel="Predicted", ylabel="Actual", title=f"{name} confusion matrix")
    fig.tight_layout()
    fig.savefig(figures_dir / f"{name.lower().replace(' ', '_')}_confusion_matrix.png", dpi=160)
    plt.close(fig)
    return metrics


def save_metrics(metrics, path: Path):
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

