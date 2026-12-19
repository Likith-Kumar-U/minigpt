import math

import torch

from minigpt.model import GPT, GPTConfig


def tiny_config(**kw) -> GPTConfig:
    base = dict(vocab_size=100, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    base.update(kw)
    return GPTConfig(**base)


def test_output_shapes():
    cfg = tiny_config()
    model = GPT(cfg)
    idx = torch.randint(0, cfg.vocab_size, (3, 10))
    targets = torch.randint(0, cfg.vocab_size, (3, 10))
    logits, loss = model(idx, targets)
    assert logits.shape == (3, 10, cfg.vocab_size)
    assert loss.ndim == 0


def test_no_loss_without_targets():
    model = GPT(tiny_config())
    _, loss = model(torch.randint(0, 100, (2, 8)))
    assert loss is None


def test_initial_loss_is_close_to_random_guessing():
    # An untrained model should be about as unsure as picking uniformly among
    # all tokens, so its loss should be close to ln(vocab_size).
    torch.manual_seed(0)
    cfg = tiny_config()
    model = GPT(cfg)
    idx = torch.randint(0, cfg.vocab_size, (8, 16))
    targets = torch.randint(0, cfg.vocab_size, (8, 16))
    _, loss = model(idx, targets)
    assert abs(loss.item() - math.log(cfg.vocab_size)) < 0.5


def test_model_cannot_see_the_future():
    # Changing the last token must not change the predictions at earlier positions.
    torch.manual_seed(0)
    cfg = tiny_config()
    model = GPT(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (1, 12))
    changed = idx.clone()
    changed[0, -1] = (changed[0, -1] + 1) % cfg.vocab_size
    with torch.no_grad():
        a, _ = model(idx)
        b, _ = model(changed)
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5)   # earlier positions unchanged
    assert not torch.allclose(a[:, -1], b[:, -1], atol=1e-5)  # last position does change


def test_output_layer_shares_weights_with_token_embedding():
    model = GPT(tiny_config())
    assert model.lm_head.weight is model.wte.weight


def test_can_overfit_a_single_batch():
    # If the model and loss are wired correctly, it must be able to memorise a tiny batch.
    torch.manual_seed(0)
    cfg = tiny_config()
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    idx = torch.randint(0, cfg.vocab_size, (4, 16))
    targets = torch.randint(0, cfg.vocab_size, (4, 16))
    _, first = model(idx, targets)
    for _ in range(150):
        _, loss = model(idx, targets)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.3 * first.item()


def test_too_long_sequence_is_rejected():
    model = GPT(tiny_config(block_size=8))
    try:
        model(torch.randint(0, 100, (1, 9)))
    except AssertionError:
        return
    raise AssertionError("expected an AssertionError for a too-long sequence")
