"""Build the model with our real tokenizer settings and run it on a real batch.

Usage:
    python scripts/check_model.py
"""
import math

import torch

from minigpt.data import get_batch, load_tokens
from minigpt.model import GPT, GPTConfig
from minigpt.tokenizer import MiniTokenizer

tok = MiniTokenizer("artifacts/tokenizer.json")
cfg = GPTConfig(vocab_size=tok.vocab_size)
model = GPT(cfg)
print(f"Parameters: {model.num_params():,}")

data = load_tokens("data/val.bin")
x, y = get_batch(data, batch_size=8, block_size=cfg.block_size)
x, y = torch.from_numpy(x), torch.from_numpy(y)

with torch.no_grad():
    logits, loss = model(x, y)

print(f"Input shape:  {tuple(x.shape)}   (batch, tokens)")
print(f"Output shape: {tuple(logits.shape)}   (batch, tokens, vocab)")
print(f"Loss before training: {loss.item():.3f}")
print(f"Pure guessing would give ln({tok.vocab_size}) = {math.log(tok.vocab_size):.3f}")
