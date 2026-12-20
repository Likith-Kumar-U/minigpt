"""Training loop: show the model text, measure its error, adjust its weights, repeat."""
from __future__ import annotations

import contextlib
import csv
import math
import shutil
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
import yaml

from minigpt.data import get_batch, load_tokens
from minigpt.generate import generate
from minigpt.model import GPT, GPTConfig
from minigpt.tokenizer import MiniTokenizer


@dataclass
class TrainConfig:
    data_dir: str = "data"
    tokenizer_path: str = "artifacts/tokenizer.json"
    out_dir: str = "results/small"
    batch_size: int = 32            # sequences per step
    grad_accum_steps: int = 1       # accumulate gradients over this many mini-batches
    max_steps: int = 5000           # total weight updates
    eval_interval: int = 250        # evaluate and checkpoint every this many steps
    eval_iters: int = 50            # batches used to estimate the loss
    log_interval: int = 50          # print progress every this many steps
    learning_rate: float = 0.0006   # peak step size
    min_lr: float = 0.00006         # step size at the end of training
    warmup_steps: int = 200         # steps spent ramping the learning rate up
    weight_decay: float = 0.1       # gentle pull of weights towards zero
    grad_clip: float = 1.0          # largest allowed gradient norm
    seed: int = 1337
    device: str = "auto"            # "auto", "cpu" or "cuda"
    sample_prompt: str = "Once upon a time"
    sample_tokens: int = 100


def load_config(path: str | Path) -> tuple[GPTConfig, TrainConfig]:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    model_cfg = GPTConfig(**raw.get("model", {}))
    train_cfg = TrainConfig(**raw.get("train", {}))
    for cfg in (model_cfg, train_cfg):  # YAML may read values like 6e-4 as text; force numbers
        for fld in fields(cfg):
            if fld.type == "float":
                setattr(cfg, fld.name, float(getattr(cfg, fld.name)))
    return model_cfg, train_cfg


def get_lr(step: int, cfg: TrainConfig) -> float:
    """Learning-rate schedule: linear warm-up, then cosine decay down to min_lr."""
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / cfg.warmup_steps
    if step >= cfg.max_steps:
        return cfg.min_lr
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))  # goes from 1 down to 0
    return cfg.min_lr + cosine * (cfg.learning_rate - cfg.min_lr)


def make_optimizer(model: GPT, cfg: TrainConfig) -> torch.optim.AdamW:
    # Weight decay applies to weight matrices only, not to biases or LayerNorm scales.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.learning_rate, betas=(0.9, 0.95))


def pick_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def to_tensors(batch: tuple[np.ndarray, np.ndarray], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = batch
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


@torch.no_grad()
def estimate_loss(model, data, cfg, block_size, device, ctx) -> dict[str, float]:
    """Average loss on training and validation data. Uses the same batches every time so
    results are comparable between evaluations."""
    model.eval()
    out = {}
    for split, arr in data.items():
        rng = np.random.default_rng(0)
        losses = []
        for _ in range(cfg.eval_iters):
            x, y = to_tensors(get_batch(arr, cfg.batch_size, block_size, rng), device)
            with ctx:
                _, loss = model(x, y)
            losses.append(loss.item())
        out[split] = float(np.mean(losses))
    model.train()
    return out


def make_sample(model: GPT, tok: MiniTokenizer, cfg: TrainConfig, device: str) -> str:
    ids = torch.tensor([tok.encode(cfg.sample_prompt)], device=device)
    out = generate(model, ids, cfg.sample_tokens, temperature=0.8, top_k=40, eos_id=tok.eot_id)
    model.train()
    return tok.decode(out[0].tolist(), skip_special_tokens=True)


def train(model_cfg: GPTConfig, cfg: TrainConfig, resume: bool = False) -> Path:
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    use_amp = device == "cuda"  # mixed precision: faster maths on GPUs
    ctx = torch.autocast("cuda", dtype=torch.float16) if use_amp else contextlib.nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = MiniTokenizer(cfg.tokenizer_path)
    shutil.copy(cfg.tokenizer_path, out_dir / "tokenizer.json")  # keep the tokenizer with its checkpoints
    model_cfg.vocab_size = tok.vocab_size

    data = {
        "train": load_tokens(Path(cfg.data_dir) / "train.bin"),
        "val": load_tokens(Path(cfg.data_dir) / "val.bin"),
    }
    model = GPT(model_cfg).to(device)
    optimizer = make_optimizer(model, cfg)

    step, best_val = 0, float("inf")
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    log_path = out_dir / "log.csv"

    if resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        step, best_val = ckpt["step"], ckpt["best_val"]
        print(f"Resumed from step {step}")
    else:
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["step", "tokens_seen", "train_loss", "val_loss", "lr", "elapsed_sec"])
        (out_dir / "samples.txt").write_text("", encoding="utf-8")

    tokens_per_step = cfg.batch_size * cfg.grad_accum_steps * model_cfg.block_size
    print(f"Device: {device} | parameters: {model.num_params():,} | tokens per step: {tokens_per_step:,}")
    t0 = time.time()

    def save_checkpoint(path: Path, completed_steps: int) -> None:
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "step": completed_steps,
                "best_val": best_val,
                "model_cfg": asdict(model_cfg),
                "train_cfg": asdict(cfg),
            },
            path,
        )

    def evaluate_and_log(completed_steps: int) -> None:
        nonlocal best_val
        losses = estimate_loss(model, data, cfg, model_cfg.block_size, device, ctx)
        lr = get_lr(completed_steps, cfg)
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [completed_steps, completed_steps * tokens_per_step,
                 f"{losses['train']:.4f}", f"{losses['val']:.4f}", f"{lr:.6f}", f"{time.time() - t0:.1f}"]
            )
        print(f"step {completed_steps:>6} | train loss {losses['train']:.3f} | val loss {losses['val']:.3f}")
        text = make_sample(model, tok, cfg, device)
        print("   sample:", text.replace("\n", " "))
        with open(out_dir / "samples.txt", "a", encoding="utf-8") as f:
            f.write(f"--- step {completed_steps} (val loss {losses['val']:.3f}) ---\n{text}\n\n")
        if completed_steps > 0:
            if losses["val"] < best_val:
                best_val = losses["val"]
                save_checkpoint(best_path, completed_steps)
            save_checkpoint(last_path, completed_steps)

    if step == 0:
        evaluate_and_log(0)  # loss before any training

    model.train()
    rng = np.random.default_rng(cfg.seed + step)
    t_log = time.time()
    while step < cfg.max_steps:
        lr = get_lr(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        for _ in range(cfg.grad_accum_steps):
            x, y = to_tensors(get_batch(data["train"], cfg.batch_size, model_cfg.block_size, rng), device)
            with ctx:
                _, loss = model(x, y)
                loss = loss / cfg.grad_accum_steps
            scaler.scale(loss).backward()   # compute how each weight should change

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)  # avoid huge, unstable updates
        scaler.step(optimizer)              # change the weights
        scaler.update()
        step += 1

        if step % cfg.log_interval == 0:
            speed = cfg.log_interval * tokens_per_step / (time.time() - t_log)
            print(f"step {step:>6} | loss {loss.item() * cfg.grad_accum_steps:.3f} | lr {lr:.2e} | {speed:,.0f} tokens/s")
            t_log = time.time()
        if step % cfg.eval_interval == 0 or step == cfg.max_steps:
            evaluate_and_log(step)
            t_log = time.time()

    print(f"Done. Best validation loss: {best_val:.3f}. Results are in {out_dir}")
    return out_dir
