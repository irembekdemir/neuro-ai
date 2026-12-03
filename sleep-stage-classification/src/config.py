"""Shared settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "epochs.npz"
RESULTS = ROOT / "results"

SFREQ = 100
EPOCH_SEC = 30
CHANNEL = "EEG Fpz-Cz"
STAGES = ["W", "N1", "N2", "N3", "REM"]
SEED = 42
