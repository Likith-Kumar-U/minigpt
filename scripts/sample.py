"""Generate text from a trained checkpoint.

Usage:
    python scripts/sample.py --checkpoint results/small/best.pt --prompt "Once upon a time"
"""
import argparse
import sys
from pathlib import Path

import torch

from minigpt.generate import generate
from minigpt.model import GPT, GPTConfig
from minigpt.tokenizer import MiniTokenizer

sys.stdout.reconfigure(errors="replace")

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--prompt", default="Once upon a time")
p.add_argument("--max_new_tokens", type=int, default=150)
p.add_argument("--temperature", type=float, default=0.8)
p.add_argument("--top_k", type=int, default=40)
p.add_argument("--num_samples", type=int, default=3)
p.add_argument("--tokenizer", default=None, help="defaults to tokenizer.json next to the checkpoint")
args = p.parse_args()

ckpt_path = Path(args.checkpoint)
tok = MiniTokenizer(args.tokenizer or ckpt_path.parent / "tokenizer.json")
ckpt = torch.load(ckpt_path, map_location="cpu")
model = GPT(GPTConfig(**ckpt["model_cfg"]))
model.load_state_dict(ckpt["model"])
model.eval()
print(f"Loaded {ckpt_path} (trained for {ckpt['step']} steps, best val loss {ckpt['best_val']:.3f})\n")

for i in range(args.num_samples):
    ids = torch.tensor([tok.encode(args.prompt)])
    out = generate(model, ids, args.max_new_tokens, args.temperature, args.top_k, eos_id=tok.eot_id)
    print(f"--- sample {i + 1} ---")
    print(tok.decode(out[0].tolist(), skip_special_tokens=True), "\n")
