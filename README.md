# MiniGPT

A GPT-style language model built **from scratch in PyTorch**: tokenizer, data pipeline, transformer, training loop, and text generation, with LoRA fine-tuning experiments planned. Every component is written by hand and covered by tests.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Likith-Kumar-U/minigpt/blob/main/notebooks/train_colab.ipynb)

## Results

A 12.3M-parameter model trained for 5,000 steps (about 41M tokens) on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), on a single free Colab T4 GPU.

| Metric | Value |
|---|---|
| Parameters | 12,292,992 |
| Loss before training | 8.35 (random guessing is ln 4096 = 8.32) |
| Best validation loss | **1.922** (perplexity ≈ 6.8) |
| Training steps | 5,000 (32 sequences of 256 tokens per step) |

![Training curve](results/small/loss_curve.png)

The model learned grammar, dialogue, character names and the usual shape of a short story. A sample, generated with temperature 0.8 and top-k 40:

> Once upon a time, there was a little girl named Lily. She loved to read books and often asked her mommy if they could read them together. "Sure, I can," said her mommy. She read the new books and read them a book with a beautiful picture.
>
> The next day, Lily went to the library and saw a book about animals. She couldn't wait to read it. While they were reading, they heard a noise in the living room.

More samples, from step 0 to step 5,000, are in [`results/small/samples.txt`](results/small/samples.txt).

**Limitations:** at this size the model still makes meaning errors ("put them in a neat stroke") and its stories lose logical thread. Scaling experiments are the next step.

## What is implemented

- **Byte-level BPE tokenizer** trained on the data (4,096-token vocabulary), with an end-of-story token.
- **Data pipeline:** tokenised stories stored as a memory-mapped binary file, with random next-token batches.
- **GPT model:** token and position embeddings, multi-head causal self-attention (written explicitly, no library attention), MLP blocks with pre-LayerNorm and residual connections, tied input and output embeddings.
- **Training loop:** AdamW with weight decay on matrices only, linear warm-up plus cosine learning-rate decay, gradient clipping, mixed precision on GPU, periodic evaluation, best and last checkpoints, resume support, CSV logging.
- **Generation:** temperature and top-k sampling.
- **Tests (23):** tokenizer round trips, data batches, attention causality (the model cannot see future tokens), initial loss near ln(vocab), overfitting a single batch, learning-rate schedule, end-to-end training, and resume.

## Quickstart

```bash
git clone https://github.com/Likith-Kumar-U/minigpt.git
cd minigpt
python -m venv .venv
source .venv/Scripts/activate     # Windows (Git Bash); on Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

python -m pytest                                          # run the tests
python scripts/prepare_data.py --max_stories 200000      # download TinyStories, build tokenizer and data
python scripts/train.py --config configs/debug.yaml      # ~4M-parameter smoke test, runs on a CPU
python scripts/plot_loss.py --run results/debug          # draw the loss curve
```

For the main 12M-parameter run, use a GPU. The Colab badge above opens a notebook that performs every step.

```bash
python scripts/train.py --config configs/small.yaml
python scripts/sample.py --checkpoint results/small/best.pt --prompt "Once upon a time"
```

## Project structure

```
configs/            YAML files for each experiment (model size, learning rate, steps)
notebooks/          Colab notebook for GPU training
scripts/            prepare_data, train, sample, plot_loss, check_model
src/minigpt/        tokenizer, data, model, generate, train
tests/              unit and end-to-end tests
results/            logs, loss curves and sample stories for each run
artifacts/          trained tokenizer
```

## Roadmap

- [x] BPE tokenizer and data pipeline
- [x] GPT model with causal self-attention
- [x] Training loop and first full run (val loss 1.922)
- [ ] Scaling study: three model sizes, validation loss against parameter count
- [ ] KV-cache for faster generation, with a speed benchmark
- [ ] LoRA implemented by hand, then fine-tuning on a new task
- [ ] Comparison of LoRA, full fine-tuning, and the base model, with a rank ablation
- [ ] Trained weights published on Hugging Face

## License

MIT
