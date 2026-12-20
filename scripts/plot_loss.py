"""Plot training and validation loss from a run's log.csv.

Usage:
    python scripts/plot_loss.py --run results/small
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--run", required=True, help="folder containing log.csv")
args = p.parse_args()

run = Path(args.run)
with open(run / "log.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

steps = [int(r["step"]) for r in rows]
train = [float(r["train_loss"]) for r in rows]
val = [float(r["val_loss"]) for r in rows]

plt.figure(figsize=(7, 4.5))
plt.plot(steps, train, marker="o", label="train loss")
plt.plot(steps, val, marker="o", label="validation loss")
plt.xlabel("training step")
plt.ylabel("loss (lower is better)")
plt.title(f"Training curve: {run.name}")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
out = run / "loss_curve.png"
plt.savefig(out, dpi=150)
print(f"Saved {out}")
