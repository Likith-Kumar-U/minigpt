"""Text generation: repeatedly predict the next token and append it."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from minigpt.model import GPT


@torch.no_grad()
def generate(
    model: GPT,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    eos_id: int | None = None,
) -> torch.Tensor:
    """Extend `idx` (shape (1, T), token ids) by up to `max_new_tokens` tokens.

    temperature: below 1 makes the choice safer, above 1 more random. 0 means always pick the top token.
    top_k:       only the k most likely tokens are allowed to be chosen.
    eos_id:      stop as soon as this token (end of story) is generated.
    """
    model.eval()
    for _ in range(max_new_tokens):
        # The model can only read block_size tokens, so keep the most recent ones.
        context = idx[:, -model.cfg.block_size :]
        logits, _ = model(context)
        logits = logits[:, -1, :]  # scores for the next token only

        if temperature == 0:
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k is not None:
                kth_best = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
                logits = logits.masked_fill(logits < kth_best, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # random pick, weighted by probability

        idx = torch.cat([idx, next_id], dim=1)
        if eos_id is not None and next_id.item() == eos_id:
            break
    return idx
