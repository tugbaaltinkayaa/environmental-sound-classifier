"""Web demo: upload or record a sound.  python app.py"""
import gradio as gr
import librosa
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sound_classifier.audio import SAMPLE_RATE, load_audio, log_mel
from sound_classifier.predict import classify, load_model

model, classes = load_model()


def run(path):
    if path is None:
        return None, None
    y = load_audio(path)
    fig, ax = plt.subplots(figsize=(8, 3))
    img = librosa.display.specshow(log_mel(y), sr=SAMPLE_RATE, x_axis="time", y_axis="mel", ax=ax)
    fig.colorbar(img, ax=ax, format="%+.0f dB")
    ax.set_title("Log-mel spectrogram (first 5 s)")
    fig.tight_layout()
    plt.close(fig)
    return {n: float(np.round(p, 4)) for n, p in classify(y, model, classes)}, fig


demo = gr.Interface(
    fn=run,
    inputs=gr.Audio(sources=["upload", "microphone"], type="filepath"),
    outputs=[gr.Label(num_top_classes=5, label="Prediction"), gr.Plot(label="Spectrogram")],
    title="Environmental Sound Classifier",
    description="CNN trained on the 50 classes of ESC-50. It always picks one of those classes.",
)

if __name__ == "__main__":
    demo.launch()
