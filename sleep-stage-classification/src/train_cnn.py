"""Train the CNN with a subject-wise train / validation / test split."""
import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import DATA_FILE, RESULTS, SEED
from .evaluate import report
from .model import SleepCNN

EPOCHS = 20


def split(idx, groups, test_size):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=SEED)
    a, b = next(gss.split(idx, groups=groups[idx]))
    return idx[a], idx[b]


def predict(model, X, device):
    model.eval()
    with torch.no_grad():
        out = [model(b.to(device)).argmax(1).cpu() for b in X.split(256)]
    return torch.cat(out).numpy()


def main():
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.load(DATA_FILE)
    X, y, groups = data["X"], data["y"], data["groups"]

    # normalise each epoch on its own, so nothing leaks between subjects
    X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-6)
    X = torch.from_numpy(X).unsqueeze(1)
    Y = torch.from_numpy(y).long()

    train_val, test = split(np.arange(len(y)), groups, 0.2)
    train, val = split(train_val, groups, 0.2)

    counts = np.bincount(y[train], minlength=5)
    weights = torch.tensor(np.sqrt(counts.sum() / np.maximum(counts, 1)),
                           dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    model = SleepCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(X[train], Y[train]),
                        batch_size=64, shuffle=True)

    RESULTS.mkdir(exist_ok=True)
    best, best_file = -1.0, RESULTS / "cnn.pt"
    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb.to(device)), yb.to(device)).backward()
            opt.step()
        score = f1_score(y[val], predict(model, X[val], device),
                         average="macro")
        print(f"epoch {epoch + 1}: val macro-F1 {score:.3f}")
        if score > best:
            best = score
            torch.save(model.state_dict(), best_file)

    model.load_state_dict(torch.load(best_file, map_location=device))
    report(y[test], predict(model, X[test], device), "cnn")


if __name__ == "__main__":
    main()
