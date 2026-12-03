"""Download Sleep-EDF, cut it into 30 s epochs, save one .npz file."""
import argparse

import mne
import numpy as np
from mne.datasets.sleep_physionet.age import fetch_data

from .config import CHANNEL, DATA_FILE, EPOCH_SEC

EVENT_ID = {
    "Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2,
    "Sleep stage 3": 3, "Sleep stage 4": 3, "Sleep stage R": 4,
}


def load_night(psg_file, hyp_file):
    raw = mne.io.read_raw_edf(psg_file, preload=True, verbose="error")
    ann = mne.read_annotations(hyp_file)

    # keep 30 min of wake before and after sleep
    sleep = [a for a in ann if a["description"][-1] in "1234R"]
    start = max(sleep[0]["onset"] - 30 * 60, 0)
    stop = sleep[-1]["onset"] + sleep[-1]["duration"] + 30 * 60
    ann.crop(start, stop)
    raw.set_annotations(ann, emit_warning=False)

    events, _ = mne.events_from_annotations(
        raw, event_id=EVENT_ID, chunk_duration=EPOCH_SEC, verbose="error")
    epochs = mne.Epochs(
        raw, events, tmin=0, tmax=EPOCH_SEC - 1 / raw.info["sfreq"],
        picks=[CHANNEL], baseline=None, preload=True, verbose="error")
    X = epochs.get_data()[:, 0, :] * 1e6  # volts -> microvolts
    return X.astype(np.float32), epochs.events[:, 2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", type=int, default=20)
    n = parser.parse_args().subjects

    X, y, groups = [], [], []
    for subject in range(n):
        # some subject ids / nights do not exist in the dataset
        try:
            files = fetch_data(subjects=[subject], recording=[1])
        except ValueError as err:
            print(f"subject {subject} skipped: {err}")
            continue
        for psg, hyp in files:
            data, labels = load_night(psg, hyp)
            X.append(data)
            y.append(labels)
            groups.append(np.full(len(labels), subject))

    DATA_FILE.parent.mkdir(exist_ok=True)
    np.savez_compressed(DATA_FILE, X=np.concatenate(X),
                        y=np.concatenate(y), groups=np.concatenate(groups))
    print("saved", DATA_FILE)


if __name__ == "__main__":
    main()
