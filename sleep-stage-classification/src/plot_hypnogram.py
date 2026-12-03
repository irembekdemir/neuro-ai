"""Plot the expert hypnogram of one subject."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import DATA_FILE, EPOCH_SEC, RESULTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=int, default=0)
    subject = parser.parse_args().subject

    data = np.load(DATA_FILE)
    y = data["y"][data["groups"] == subject]
    position = np.array([4, 2, 1, 0, 3])  # W, N1, N2, N3, REM
    hours = np.arange(len(y)) * EPOCH_SEC / 3600

    RESULTS.mkdir(exist_ok=True)
    plt.figure(figsize=(12, 4))
    plt.step(hours, position[y], where="post")
    plt.yticks([4, 3, 2, 1, 0], ["W", "REM", "N1", "N2", "N3"])
    plt.xlabel("Hours")
    plt.title(f"Hypnogram, subject {subject}")
    plt.tight_layout()
    plt.savefig(RESULTS / "hypnogram.png", dpi=150)


if __name__ == "__main__":
    main()
