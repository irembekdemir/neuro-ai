"""Random Forest on band powers, subject-wise 5-fold cross-validation."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict

from .config import DATA_FILE, SEED
from .evaluate import report
from .features import band_powers


def main():
    data = np.load(DATA_FILE)
    model = RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                   class_weight="balanced",
                                   random_state=SEED, n_jobs=-1)
    pred = cross_val_predict(model, band_powers(data["X"]), data["y"],
                             groups=data["groups"], cv=GroupKFold(5))
    report(data["y"], pred, "baseline_rf")


if __name__ == "__main__":
    main()
