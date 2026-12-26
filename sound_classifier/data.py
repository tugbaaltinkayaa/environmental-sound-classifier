"""ESC-50 metadata, feature caching and augmentation."""
import csv
from pathlib import Path

import numpy as np
import torch

from .audio import load_audio, log_mel


def read_metadata(root: Path) -> list[dict]:
    with open(root / "meta" / "esc50.csv", newline="") as f:
        return list(csv.DictReader(f))


def class_names(rows: list[dict]) -> list[str]:
    """Class names ordered by ESC-50 target id."""
    mapping = {int(r["target"]): r["category"] for r in rows}
    return [mapping[i] for i in sorted(mapping)]


def load_features(root: Path, cache: Path):
    """Return (features, labels, folds, class names); features are cached on disk."""
    rows = read_metadata(root)
    if cache.exists():
        x = np.load(cache)
    else:
        print(f"Extracting spectrograms for {len(rows)} clips...")
        x = np.stack([log_mel(load_audio(root / "audio" / r["filename"])) for r in rows])
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, x)
    y = np.array([int(r["target"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    return torch.from_numpy(x).unsqueeze(1), torch.from_numpy(y), folds, class_names(rows)


def augment(x: torch.Tensor, max_freq: int = 10, max_time: int = 30) -> torch.Tensor:
    """Random circular time shift, gain and SpecAugment masking. x: (B, 1, mels, frames)."""
    x = x.clone()
    _, _, mels, frames = x.shape
    for i in range(len(x)):
        x[i] = torch.roll(x[i], int(torch.randint(frames, (1,))), dims=-1)
        x[i] += torch.empty(1).uniform_(-6.0, 6.0)
        fill = x[i].mean()
        f = int(torch.randint(max_freq + 1, (1,)))
        f0 = int(torch.randint(mels - f + 1, (1,)))
        x[i, :, f0:f0 + f, :] = fill
        t = int(torch.randint(max_time + 1, (1,)))
        t0 = int(torch.randint(frames - t + 1, (1,)))
        x[i, :, :, t0:t0 + t] = fill
    return x


def mixup(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.2):
    """Blend pairs of examples; returns (x, y_a, y_b, lambda)."""
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(len(x))
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam
