import csv
import math

from minigpt.model import GPT
from minigpt.scaling import read_log, summarize_run
from minigpt.tokenizer import MiniTokenizer, train_tokenizer
from minigpt.train import load_config

CORPUS = ["Once upon a time there was a little girl named Lily."] * 60


def test_summarize_run_reads_params_and_best_loss(tmp_path):
    run = tmp_path / "results" / "demo"
    run.mkdir(parents=True)
    train_tokenizer(CORPUS, vocab_size=300, save_path=run / "tokenizer.json")
    with open(run / "log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "tokens_seen", "train_loss", "val_loss", "lr", "elapsed_sec"])
        w.writerow([0, 0, 5.0, 5.1, 0.0006, 0])
        w.writerow([100, 1000, 3.0, 3.2, 0.0006, 10])
        w.writerow([200, 2000, 2.9, 3.3, 0.0001, 20])  # validation got worse: best must be step 100
    cfg_path = tmp_path / "demo.yaml"
    cfg_path.write_text("model:\n  n_layer: 1\n  n_head: 2\n  n_embd: 16\n  block_size: 16\ntrain: {}\n",
                        encoding="utf-8")

    s = summarize_run("demo", cfg_path, tmp_path / "results")

    model_cfg, _ = load_config(cfg_path)
    model_cfg.vocab_size = MiniTokenizer(run / "tokenizer.json").vocab_size
    assert s["params"] == GPT(model_cfg).num_params()
    assert s["best_val_loss"] == 3.2
    assert s["steps"] == 200
    assert math.isclose(s["perplexity"], math.exp(3.2))
    assert len(read_log(run / "log.csv")) == 3
