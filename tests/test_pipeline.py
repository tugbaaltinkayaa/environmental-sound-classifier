"""Fast tests on synthetic audio; the dataset is not needed."""
import numpy as np
import torch

from sound_classifier.audio import CLIP_SECONDS, N_MELS, SAMPLE_RATE, fix_length, log_mel
from sound_classifier.data import augment, mixup
from sound_classifier.model import SoundCNN
from sound_classifier.predict import classify, windows

SIZE = SAMPLE_RATE * CLIP_SECONDS


def tone(seconds):
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def test_fix_length():
    assert len(fix_length(tone(1))) == SIZE
    assert len(fix_length(tone(9))) == SIZE


def test_log_mel_shape():
    spec = log_mel(tone(5))
    assert spec.shape[0] == N_MELS and np.isfinite(spec).all()


def test_augment_and_mixup_keep_shape():
    x = torch.randn(4, 1, N_MELS, 216)
    original = x.clone()
    assert augment(x).shape == x.shape
    assert torch.equal(x, original)
    assert mixup(x, torch.arange(4))[0].shape == x.shape


def test_model_output_shape():
    assert SoundCNN(50, width=8)(torch.randn(2, 1, N_MELS, 216)).shape == (2, 50)


def test_long_audio_is_windowed():
    parts = windows(tone(12))
    assert len(parts) > 1 and all(len(p) == SIZE for p in parts)


def test_classify_returns_sorted_probabilities():
    model = SoundCNN(10, width=8).eval()
    out = classify(tone(3), model, [str(i) for i in range(10)])
    probs = [p for _, p in out]
    assert len(out) == 5 and probs == sorted(probs, reverse=True)
