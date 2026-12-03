"""Small 1D CNN on the raw signal."""
from torch import nn


def block(c_in, c_out, kernel, stride=1):
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel, stride=stride, padding=kernel // 2),
        nn.BatchNorm1d(c_out), nn.ReLU(), nn.MaxPool1d(4))


class SleepCNN(nn.Module):
    def __init__(self, n_classes=5):
        super().__init__()
        self.net = nn.Sequential(
            block(1, 32, 51, stride=5),
            block(32, 64, 9),
            block(64, 128, 9),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Dropout(0.5), nn.Linear(128, n_classes))

    def forward(self, x):  # (batch, 1, 3000)
        return self.net(x)
