"""Metrics and confusion matrix plot."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             cohen_kappa_score, f1_score)

from .config import RESULTS, STAGES


def report(y_true, y_pred, name):
    labels = list(range(len(STAGES)))
    scores = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels,
                                   average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
    }
    print(name, scores)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}_metrics.json").write_text(json.dumps(scores, indent=2))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=labels, display_labels=STAGES,
        normalize="true", values_format=".2f", cmap="Blues")
    plt.title(name)
    plt.tight_layout()
    plt.savefig(RESULTS / f"{name}_confusion.png", dpi=150)
    plt.close()
    return scores
