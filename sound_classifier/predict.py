"""Classify an audio file.  python -m sound_classifier.predict my_sound.wav"""
import argparse
from pathlib import Path

import numpy as np
import torch

from .audio import CLIP_SECONDS, SAMPLE_RATE, load_audio, log_mel
from .model import SoundCNN

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent.parent / "models" / "fold5.pt"


def load_model(path: Path = DEFAULT_CHECKPOINT):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = SoundCNN(len(ckpt["classes"]), ckpt["width"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt["classes"]


def windows(y: np.ndarray) -> list[np.ndarray]:
    """Split long audio into 5 s windows with 50% overlap."""
    size = SAMPLE_RATE * CLIP_SECONDS
    if len(y) <= size:
        return [y]
    starts = list(range(0, len(y) - size + 1, size // 2))
    if starts[-1] != len(y) - size:
        starts.append(len(y) - size)
    return [y[s:s + size] for s in starts]


@torch.no_grad()
def classify(y: np.ndarray, model, classes, top_k: int = 5) -> list[tuple[str, float]]:
    x = torch.from_numpy(np.stack([log_mel(w) for w in windows(y)])).unsqueeze(1)
    probs = model(x).softmax(1).mean(0)
    values, indices = probs.topk(top_k)
    return [(classes[i], float(v)) for v, i in zip(values, indices.tolist())]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audio")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    a = p.parse_args()
    model, classes = load_model(a.checkpoint)
    for name, prob in classify(load_audio(a.audio), model, classes):
        print(f"{name:20s} {prob:6.1%}")


if __name__ == "__main__":
    main()
