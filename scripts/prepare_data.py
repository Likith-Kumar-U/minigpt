"""Download TinyStories, train the tokenizer, and write train/val token files.

Usage:
    python scripts/prepare_data.py --max_stories 200000
"""
import argparse
from itertools import islice
from pathlib import Path

from datasets import load_dataset

from minigpt.data import encode_stories_to_bin
from minigpt.tokenizer import MiniTokenizer, train_tokenizer


def take_stories(split: str, n: int) -> list[str]:
    # streaming=True reads stories one by one instead of downloading everything
    ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    return [row["text"] for row in islice(ds, n)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--max_stories", type=int, default=200_000)
    p.add_argument("--val_stories", type=int, default=5_000)
    p.add_argument("--vocab_size", type=int, default=4096)
    p.add_argument("--out_dir", default="data")
    p.add_argument("--tokenizer_path", default="artifacts/tokenizer.json")
    p.add_argument("--reuse_tokenizer", action="store_true",
                   help="use the existing tokenizer file instead of training a new one")
    args = p.parse_args()

    print(f"Loading {args.max_stories} training stories...")
    train = take_stories("train", args.max_stories)
    print(f"Loading {args.val_stories} validation stories...")
    val = take_stories("validation", args.val_stories)

    if args.reuse_tokenizer and Path(args.tokenizer_path).exists():
        print(f"Reusing the existing tokenizer at {args.tokenizer_path}")
    else:
        print("Training tokenizer...")
        train_tokenizer(train, vocab_size=args.vocab_size, save_path=args.tokenizer_path)
    tok = MiniTokenizer(args.tokenizer_path)

    out = Path(args.out_dir)
    n_train = encode_stories_to_bin(train, tok, out / "train.bin")
    n_val = encode_stories_to_bin(val, tok, out / "val.bin")
    print(f"Done. train tokens: {n_train:,} | val tokens: {n_val:,}")

    sample = train[0][:200]
    ids = tok.encode(sample)
    print("\nSample text:   ", sample)
    print("First 20 ids:  ", ids[:20])
    print("Decoded back:  ", tok.decode(ids))


if __name__ == "__main__":
    main()
