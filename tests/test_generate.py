import torch

from minigpt.generate import generate
from minigpt.model import GPT, GPTConfig


def make_model():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=50, block_size=8, n_layer=1, n_head=2, n_embd=16)
    return GPT(cfg)


def test_generates_requested_number_of_tokens():
    model = make_model()
    out = generate(model, torch.tensor([[1, 2, 3]]), max_new_tokens=10)
    assert out.shape == (1, 13)
    assert out.min() >= 0 and out.max() < 50


def test_works_when_text_is_longer_than_block_size():
    model = make_model()
    out = generate(model, torch.tensor([[1, 2, 3]]), max_new_tokens=20)  # far beyond block_size 8
    assert out.shape == (1, 23)


def test_temperature_zero_is_deterministic():
    model = make_model()
    prompt = torch.tensor([[1, 2, 3]])
    a = generate(model, prompt, 8, temperature=0)
    b = generate(model, prompt, 8, temperature=0)
    assert torch.equal(a, b)


def test_top_k_one_matches_greedy():
    model = make_model()
    prompt = torch.tensor([[1, 2, 3]])
    greedy = generate(model, prompt, 8, temperature=0)
    top1 = generate(model, prompt, 8, temperature=1.0, top_k=1)
    assert torch.equal(greedy, top1)


def test_stops_at_end_token():
    model = make_model()
    prompt = torch.tensor([[1, 2, 3]])
    first = generate(model, prompt, 1, temperature=0)[0, -1].item()  # the token it will pick first
    out = generate(model, prompt, 10, temperature=0, eos_id=first)
    assert out.shape[1] == 4  # prompt + that single token, then stop
