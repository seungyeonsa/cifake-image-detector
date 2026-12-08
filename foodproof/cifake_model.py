"""Small RGB classifier used for the CIFAKE real-vs-generated experiment."""
from torch import nn


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(b), nn.ReLU(inplace=True))
        self.features = nn.Sequential(
            block(3, 32), block(32, 32), nn.MaxPool2d(2),
            block(32, 64), block(64, 64), nn.MaxPool2d(2),
            block(64, 128), block(128, 128), nn.MaxPool2d(2),
            nn.Dropout2d(.1), block(128, 192), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(192, 128),
                                   nn.ReLU(inplace=True), nn.Dropout(.25),
                                   nn.Linear(128, 2))

    def forward(self, x):
        return self.head(self.features(x))
