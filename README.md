# Environmental Sound Classifier

Recognise 50 everyday sounds (siren, dog bark, rain, chainsaw, ...) with a small CNN trained on log-mel spectrograms of [ESC-50](https://github.com/karolpiczak/ESC-50). Built with PyTorch and librosa, with a Gradio web demo.

## Results

|Test set|Top-1 accuracy|Top-5 accuracy|
|-|-|-|
|ESC-50 fold 5 (400 clips)|**83.7%**|**96.2%**|

Trained from scratch (no pretrained weights) on folds 1-4 for 50 epochs, seed 42. The test fold was evaluated once, after training.
This is a **single-fold** result. The usual ESC-50 protocol averages all 5 folds, so do not compare it directly with 5-fold numbers.

!\[Confusion matrix](assets/confusion\_matrix.png)

Weakest classes on fold 5 (8 clips each): pig and fireworks (25% recall), airplane and helicopter (38%), washing machine (50%).

## How it works

1. Audio is converted to 22.05 kHz mono and fixed to 5 seconds.
2. A 64-band log-mel spectrogram is computed (FFT 1024, hop 512).
3. A VGG-style CNN (4 blocks, about 1.2M parameters) classifies it.
4. Augmentation: random time shift, random gain, SpecAugment masking and mixup.
5. Longer recordings are split into overlapping 5 s windows and the probabilities are averaged.

## Quick start

```bash
\*\*git clone https://github.com/tugbaaltinkayaa/environmental-sound-classifier.git\*\*
cd environmental-sound-classifier
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\\\Scripts\\\\activate
pip install -r requirements.txt
```

Trained weights are included, so you can try it without downloading the dataset:

```bash
python -m sound\\\_classifier.predict path/to/sound.wav
python app.py                    # web demo at http://127.0.0.1:7860
```

## Training

```bash
python scripts/download\\\_data.py                  # about 600 MB
python -m sound\\\_classifier.train --test-fold 5   # about 50 min on 2 CPU cores
python scripts/make\\\_report.py                    # metrics and confusion matrix
```

For the full 5-fold cross-validation, run `train` with `--test-fold 1` to `5` and then `make\\\_report.py`.

## Tests

```bash
pytest
```

## Project layout

```
sound\\\_classifier/   audio features, data, model, training, inference
scripts/            dataset download and report
tests/              tests on synthetic audio
models/             trained weights and metrics
app.py              Gradio demo
```

## Limitations

* It always answers with one of the 50 ESC-50 classes, even for unrelated sounds.
* Accuracy on your own microphone recordings will probably be lower than on ESC-50.
* ESC-50 is small (40 clips per class).

## Next steps

* Report 5-fold cross-validation.
* Try transfer learning from an AudioSet model.
* Add an "unknown sound" threshold.

## Dataset and license

The code is MIT licensed. ESC-50 (K. J. Piczak, *ESC: Dataset for Environmental Sound Classification*, ACM Multimedia 2015) is released under **CC BY-NC**, so treat the included weights as **non-commercial** too. No audio is stored in this repository.

