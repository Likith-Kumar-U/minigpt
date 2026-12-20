"""Helpers for the scaling study: read finished runs and summarise them."""
from __future__ import annotations

import csv
import math
from pathlib import Path

from minigpt.model import GPT
from minigpt.tokenizer import MiniTokenizer
from minigpt.train import load_config


def read_log(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [
            {
                "step": int(r["step"]),
                "train_loss": float(r["train_loss"]),
                "val_loss": float(r["val_loss"]),
            }
            for r in csv.DictReader(f)
        ]


def summarize_run(name: str, config_path: str | Path, results_dir: str | Path = "results") -> dict:
    """Parameter count (from the config) and loss numbers (from the log) for one finished run."""
    run_dir = Path(results_dir) / name
    model_cfg, _ = load_config(config_path)
    model_cfg.vocab_size = MiniTokenizer(run_dir / "tokenizer.json").vocab_size
    params = GPT(model_cfg).num_params()

    rows = read_log(run_dir / "log.csv")
    best_val = min(r["val_loss"] for r in rows)
    return {
        "run": name,
        "n_layer": model_cfg.n_layer,
        "n_embd": model_cfg.n_embd,
        "params": params,
        "steps": rows[-1]["step"],
        "final_train_loss": rows[-1]["train_loss"],
        "best_val_loss": best_val,
        "perplexity": math.exp(best_val),
    }
