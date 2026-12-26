"""Audio loading and log-mel spectrogram extraction."""
import librosa
import numpy as np

SAMPLE_RATE = 22050
CLIP_SECONDS = 5
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 64


def fix_length(y: np.ndarray, length: int = SAMPLE_RATE * CLIP_SECONDS) -> np.ndarray:
    """Trim or zero-pad a waveform to a fixed number of samples."""
    return y[:length] if len(y) >= length else np.pad(y, (0, length - len(y)))


def log_mel(y: np.ndarray) -> np.ndarray:
    """Waveform -> log-mel spectrogram in dB, shape (N_MELS, frames)."""
    mel = librosa.feature.melspectrogram(
        y=fix_length(y), sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    return librosa.power_to_db(mel, ref=1.0, top_db=80.0).astype(np.float32)


def load_audio(path: str) -> np.ndarray:
    """Load any audio file as mono at SAMPLE_RATE."""
    y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return y
