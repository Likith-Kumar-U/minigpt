import csv

import pytest
import torch

from minigpt.data import encode_stories_to_bin
from minigpt.model import GPTConfig
from minigpt.tokenizer import MiniTokenizer, train_tokenizer
from minigpt.train import TrainConfig, get_lr, load_config, train

STORIES = [
    "Once upon a time there was a little girl named Lily.",
    "Lily loved to play with her red ball in the garden.",
    "One day the ball rolled away and Lily was sad.",
] * 40


def test_learning_rate_schedule():
    cfg = TrainConfig(learning_rate=0.001, min_lr=0.0001, warmup_steps=10, max_steps=100)
    assert get_lr(0, cfg) < get_lr(5, cfg) < get_lr(9, cfg)       # warming up
    assert get_lr(9, cfg) == pytest.approx(0.001)                  # reaches the peak
    assert get_lr(10, cfg) == pytest.approx(0.001)
    decaying = [get_lr(s, cfg) for s in range(10, 100)]
    assert all(a >= b for a, b in zip(decaying, decaying[1:]))     # then only goes down
    assert get_lr(100, cfg) == pytest.approx(0.0001)               # ends at min_lr


def test_load_config_turns_text_numbers_into_floats(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("model:\n  n_layer: 2\ntrain:\n  learning_rate: 6e-4\n", encoding="utf-8")
    _, train_cfg = load_config(path)
    assert isinstance(train_cfg.learning_rate, float)
    assert train_cfg.learning_rate == pytest.approx(0.0006)


@pytest.fixture()
def setup(tmp_path):
    tok_path = train_tokenizer(STORIES, vocab_size=300, save_path=tmp_path / "tok.json")
    tok = MiniTokenizer(tok_path)
    encode_stories_to_bin(STORIES, tok, tmp_path / "train.bin")
    encode_stories_to_bin(STORIES[:30], tok, tmp_path / "val.bin")
    model_cfg = GPTConfig(block_size=32, n_layer=2, n_head=2, n_embd=32)
    cfg = TrainConfig(
        data_dir=str(tmp_path), tokenizer_path=str(tok_path), out_dir=str(tmp_path / "run"),
        batch_size=8, max_steps=30, eval_interval=15, eval_iters=2, log_interval=10,
        learning_rate=0.003, min_lr=0.0003, warmup_steps=5, sample_tokens=5, device="cpu",
    )
    return model_cfg, cfg


def read_log(out_dir):
    with open(out_dir / "log.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_training_runs_and_loss_goes_down(setup):
    model_cfg, cfg = setup
    out = train(model_cfg, cfg)
    rows = read_log(out)
    assert [int(r["step"]) for r in rows] == [0, 15, 30]
    assert float(rows[-1]["val_loss"]) < float(rows[0]["val_loss"])
    for name in ["best.pt", "last.pt", "tokenizer.json", "samples.txt"]:
        assert (out / name).exists()


def test_resume_continues_where_it_stopped(setup):
    model_cfg, cfg = setup
    cfg.max_steps = 15
    out = train(model_cfg, cfg)
    cfg.max_steps = 30
    train(GPTConfig(block_size=32, n_layer=2, n_head=2, n_embd=32), cfg, resume=True)
    assert [int(r["step"]) for r in read_log(out)] == [0, 15, 30]
    assert torch.load(out / "last.pt")["step"] == 30
