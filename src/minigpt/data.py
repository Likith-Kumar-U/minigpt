"""Data pipeline: stories -> token ids on disk -> random training batches."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from minigpt.tokenizer import MiniTokenizer

# Token ids are stored as unsigned 16-bit integers (2 bytes each).
# That works for vocabularies smaller than 65,536 and keeps files small.
TOKEN_DTYPE = np.uint16


def encode_stories_to_bin(
    stories: Iterable[str],
    tokenizer: MiniTokenizer,
    out_path: str | Path,
    chunk_size: int = 1000,
) -> int:
    """Tokenize stories and write all ids to one binary file.

    An end-of-text token is added after every story. Returns the token count.
    """
    assert tokenizer.vocab_size < np.iinfo(TOKEN_DTYPE).max, "vocab too large for uint16"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    chunk: list[str] = []

    def flush(f) -> int:
        ids: list[int] = []
        for story_ids in tokenizer.encode_batch(chunk):
            ids.extend(story_ids)
            ids.append(tokenizer.eot_id)
        np.asarray(ids, dtype=TOKEN_DTYPE).tofile(f)
        return len(ids)

    with open(out_path, "wb") as f:
        for story in stories:
            chunk.append(story)
            if len(chunk) >= chunk_size:
                total += flush(f)
                chunk = []
        if chunk:
            total += flush(f)
    return total


def load_tokens(path: str | Path) -> np.ndarray:
    """Open the token file without loading it all into memory (memory-mapped)."""
    return np.memmap(path, dtype=TOKEN_DTYPE, mode="r")


def get_batch(
    data: np.ndarray,
    batch_size: int,
    block_size: int,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a random batch of (inputs, targets).

    inputs  x: `block_size` consecutive tokens
    targets y: the same tokens shifted forward by one, so y[i] is the token
               that follows x[i]. This is exactly "predict the next token".
    Both have shape (batch_size, block_size).
    """
    rng = rng or np.random.default_rng()
    starts = rng.integers(0, len(data) - block_size, size=batch_size)
    x = np.stack([data[s : s + block_size] for s in starts]).astype(np.int64)
    y = np.stack([data[s + 1 : s + 1 + block_size] for s in starts]).astype(np.int64)
    return x, y
