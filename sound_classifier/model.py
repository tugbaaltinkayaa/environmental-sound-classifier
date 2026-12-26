"""A compact VGG-style CNN for log-mel spectrograms."""
import torch
from torch import nn


def conv_block(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
        nn.MaxPool2d(2),
    )


class SoundCNN(nn.Module):
    def __init__(self, n_classes: int = 50, width: int = 32, mean: float = 0.0, std: float = 1.0):
        super().__init__()
        # Training-set statistics are stored with the weights.
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("std", torch.tensor(float(std)))
        w = width
        self.features = nn.Sequential(
            conv_block(1, w), conv_block(w, 2 * w), conv_block(2 * w, 4 * w), conv_block(4 * w, 8 * w)
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(8 * w, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features((x - self.mean) / self.std)
        h = h.mean(dim=2)                       # average over frequency
        h = h.mean(dim=-1) + h.amax(dim=-1)     # average + max over time
        return self.head(h)
