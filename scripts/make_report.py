"""Summarise models/fold*.json and draw the figures used in the README."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent.parent
results = [json.loads(p.read_text()) for p in sorted((root / "models").glob("fold*.json"))]
top1 = np.array([r["top1"] for r in results])
top5 = np.array([r["top5"] for r in results])
for r in results:
    print(f"fold {r['test_fold']}: top-1 {r['top1']:.1%}  top-5 {r['top5']:.1%}")
print(f"mean over {len(results)} fold(s): top-1 {top1.mean():.1%} (std {top1.std():.1%}), top-5 {top5.mean():.1%}")

assets = root / "assets"
assets.mkdir(exist_ok=True)
names = results[0]["classes"]
cm = sum(np.array(r["confusion"]) for r in results)
fig, ax = plt.subplots(figsize=(12, 11))
ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
ax.set_yticks(range(len(names)), names, fontsize=7)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title("Confusion matrix (row-normalised)")
fig.tight_layout()
fig.savefig(assets / "confusion_matrix.png", dpi=130)

recall = cm.diagonal() / cm.sum(1)
order = np.argsort(recall)
print("hardest:", [(names[i], round(float(recall[i]), 2)) for i in order[:5]])
print("easiest:", [(names[i], round(float(recall[i]), 2)) for i in order[-5:]])
