"""The GPT model, written from scratch in PyTorch.

Data flow for one forward pass (B = batch size, T = sequence length, C = embedding size):

  token ids (B, T)
    -> token embedding + position embedding        (B, T, C)
    -> N x transformer block                        (B, T, C)
         each block = attention (tokens look at earlier tokens) + MLP (per-token processing)
    -> final layer norm                             (B, T, C)
    -> output layer                                 (B, T, vocab_size)  = a score for every possible next token
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 4096   # number of distinct tokens (from our tokenizer)
    block_size: int = 256    # maximum sequence length the model can read
    n_layer: int = 6         # number of transformer blocks stacked
    n_head: int = 6          # number of attention heads per block
    n_embd: int = 384        # size of the vector that represents each token
    dropout: float = 0.0     # fraction of values randomly zeroed during training (regularisation)
    bias: bool = False       # whether linear layers have a bias term


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal mask.

    Every token creates three vectors: a query ("what am I looking for?"),
    a key ("what do I contain?") and a value ("what do I pass on if chosen?").
    A token's attention weights over earlier tokens come from comparing its
    query with their keys; the output is the weighted sum of their values.
    The causal mask blocks attention to later tokens, so the model cannot
    peek at the answer it is trying to predict.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)  # makes q, k, v in one step
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)     # mixes the heads back together
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        # Lower-triangular matrix of ones: position i may look at positions <= i.
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.n_embd, dim=2)
        head_dim = C // self.n_head
        # (B, T, C) -> (B, n_head, T, head_dim): each head works on its own slice
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)

        # How strongly each token's query matches each token's key: (B, n_head, T, T)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
        scores = scores.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))  # hide the future
        weights = F.softmax(scores, dim=-1)  # each row now sums to 1
        weights = self.attn_dropout(weights)

        out = weights @ v                                   # weighted sum of values
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # glue heads back together
        return self.resid_dropout(self.proj(out))


class MLP(nn.Module):
    """Feed-forward network applied to each token independently: expand 4x, GELU, shrink back."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """One transformer block. Layer norm first, and a residual connection (x + ...) around each part."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)  # token id -> vector
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)  # position -> vector
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # Weight tying: the output layer reuses the token embedding matrix.
        # It saves parameters and usually improves small models.
        self.lm_head.weight = self.wte.weight

        self.apply(self._init_weights)
        # Scale down the layers that write into the residual stream so values
        # do not grow as more blocks are stacked.
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        """Total parameters. The tied embedding / output matrix is counted once."""
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """idx: token ids (B, T). Returns (logits (B, T, vocab_size), loss or None)."""
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence length {T} exceeds block_size {self.cfg.block_size}"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))

        loss = None
        if targets is not None:
            # Cross-entropy: how much probability did the model give the true next token?
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
