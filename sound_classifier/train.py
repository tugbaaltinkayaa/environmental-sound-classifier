"""Train on four ESC-50 folds and evaluate on the held-out fold.

python -m sound_classifier.train --data data/ESC-50 --test-fold 5
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import augment, load_features, mixup
from .model import SoundCNN


@torch.no_grad()
def predict_all(model, x, batch=64):
    model.eval()
    return torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/ESC-50"))
    p.add_argument("--test-fold", type=int, default=5, choices=range(1, 6))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("models"))
    a = p.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    x, y, folds, names = load_features(a.data, Path("data/logmel.npy"))
    train = torch.from_numpy(folds != a.test_fold)
    xtr, ytr, xte, yte = x[train], y[train], x[~train], y[~train]

    model = SoundCNN(len(names), a.width, xtr.mean(), xtr.std()).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    steps = len(xtr) // a.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps)
    history = []

    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        order = torch.randperm(len(xtr))
        for s in range(steps):
            idx = order[s * a.batch_size:(s + 1) * a.batch_size]
            xb, ya, yb, lam = mixup(augment(xtr[idx]), ytr[idx])
            out = model(xb.to(device))
            loss = lam * F.cross_entropy(out, ya.to(device), label_smoothing=0.05) + (
                1 - lam) * F.cross_entropy(out, yb.to(device), label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        history.append({"epoch": epoch, "loss": total / steps})
        print(f"epoch {epoch:3d}  loss {total / steps:.3f}  {time.time() - t0:.0f}s", flush=True)

    # The test fold is evaluated only once, after training: no model selection on it.
    logits = predict_all(model, xte.to(device)).cpu()
    pred = logits.argmax(1)
    top1 = (pred == yte).float().mean().item()
    top5 = (logits.topk(5).indices == yte[:, None]).any(1).float().mean().item()
    confusion = np.zeros((len(names), len(names)), dtype=int)
    for t, q in zip(yte.tolist(), pred.tolist()):
        confusion[t, q] += 1

    a.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "classes": names, "width": a.width},
               a.out / f"fold{a.test_fold}.pt")
    result = {"test_fold": a.test_fold, "epochs": a.epochs, "seed": a.seed,
              "top1": top1, "top5": top5, "history": history,
              "confusion": confusion.tolist(), "classes": names}
    (a.out / f"fold{a.test_fold}.json").write_text(json.dumps(result))
    print(f"fold {a.test_fold}: top-1 {top1:.4f}  top-5 {top5:.4f}")


if __name__ == "__main__":
    main()
