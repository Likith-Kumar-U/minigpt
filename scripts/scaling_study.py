"""Summarise and plot the scaling study (validation loss against model size).

Usage:
    python scripts/scaling_study.py
    python scripts/scaling_study.py --runs tiny small medium
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from minigpt.scaling import read_log, summarize_run

sys.stdout.reconfigure(errors="replace")

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="*", default=None, help="run names; default: every run that has a log")
p.add_argument("--config_dir", default="configs")
p.add_argument("--results_dir", default="results")
args = p.parse_args()

results = Path(args.results_dir)
names = args.runs or sorted(
    d.name for d in results.iterdir()
    if (d / "log.csv").exists() and (Path(args.config_dir) / f"{d.name}.yaml").exists() and d.name != "debug"
)
if not names:
    sys.exit("No finished runs found. Train at least one model first.")

summaries = sorted((summarize_run(n, Path(args.config_dir) / f"{n}.yaml", results) for n in names),
                   key=lambda s: s["params"])

out_dir = results / "scaling"
out_dir.mkdir(parents=True, exist_ok=True)

with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
    w.writeheader()
    w.writerows(summaries)

print("| Run | Layers | Embedding | Parameters | Best val loss | Perplexity |")
print("|---|---|---|---|---|---|")
for s in summaries:
    print(f"| {s['run']} | {s['n_layer']} | {s['n_embd']} | {s['params'] / 1e6:.1f}M | "
          f"{s['best_val_loss']:.3f} | {s['perplexity']:.2f} |")

# Plot 1: best validation loss against parameter count (log scale on x)
plt.figure(figsize=(6.5, 4.5))
xs = [s["params"] for s in summaries]
ys = [s["best_val_loss"] for s in summaries]
plt.plot(xs, ys, marker="o")
for s in summaries:
    plt.annotate(f"{s['run']}\n{s['best_val_loss']:.3f}", (s["params"], s["best_val_loss"]),
                 textcoords="offset points", xytext=(6, 6), fontsize=9)
plt.xscale("log")
plt.xlabel("parameters (log scale)")
plt.ylabel("best validation loss")
plt.title("Validation loss against model size\n(same data, same training steps)")
plt.margins(x=0.12, y=0.2)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(out_dir / "loss_vs_params.png", dpi=150)

# Plot 2: validation-loss curves of all runs together
plt.figure(figsize=(7, 4.5))
for s in summaries:
    rows = read_log(results / s["run"] / "log.csv")
    plt.plot([r["step"] for r in rows], [r["val_loss"] for r in rows],
             label=f"{s['run']} ({s['params'] / 1e6:.1f}M)")
plt.ylim(top=5)  # hide the huge step-0 loss so the interesting part is visible
plt.xlabel("training step")
plt.ylabel("validation loss")
plt.title("Validation loss during training")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(out_dir / "loss_curves.png", dpi=150)

print(f"\nSaved summary.csv, loss_vs_params.png and loss_curves.png in {out_dir}")
