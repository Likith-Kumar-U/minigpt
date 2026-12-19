"""Tokenizer: turns text into token ids (numbers) and back.

We use byte-level BPE (byte-pair encoding):
  1. Start with single bytes as the basic tokens (so any text can be encoded).
  2. Repeatedly merge the most frequent neighbouring pair into a new token.
  3. Stop when the vocabulary reaches the size we asked for.
Common words end up as one token; rare words are split into pieces.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from tokenizers import ByteLevelBPETokenizer, Tokenizer

# Special token placed between stories so the model learns where one ends.
EOT_TOKEN = "<|endoftext|>"


def train_tokenizer(
    texts: Iterable[str],
    vocab_size: int = 4096,
    save_path: str | Path = "artifacts/tokenizer.json",
) -> Path:
    """Learn the merge rules from `texts` and save the tokenizer to a JSON file."""
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(
        texts,
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[EOT_TOKEN],
        show_progress=True,
    )
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    bpe.save(str(save_path))
    return save_path


class MiniTokenizer:
    """Loads a trained tokenizer file and exposes simple encode/decode methods."""

    def __init__(self, path: str | Path = "artifacts/tokenizer.json"):
        self._tok = Tokenizer.from_file(str(path))
        self.eot_id: int = self._tok.token_to_id(EOT_TOKEN)

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self._tok.encode_batch(texts)]

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens)
