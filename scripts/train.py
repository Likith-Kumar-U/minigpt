"""Train MiniGPT.

Usage:
    python scripts/train.py --config configs/debug.yaml
    python scripts/train.py --config configs/small.yaml --resume
"""
import argparse
import sys

from minigpt.train import load_config, train

sys.stdout.reconfigure(errors="replace")  # never crash on unusual characters in samples

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--resume", action="store_true", help="continue from out_dir/last.pt")
p.add_argument("--max_steps", type=int, default=None, help="override max_steps from the config")
p.add_argument("--out_dir", default=None, help="override out_dir from the config")
args = p.parse_args()

model_cfg, train_cfg = load_config(args.config)
if args.max_steps is not None:
    train_cfg.max_steps = args.max_steps
if args.out_dir is not None:
    train_cfg.out_dir = args.out_dir
train(model_cfg, train_cfg, resume=args.resume)
