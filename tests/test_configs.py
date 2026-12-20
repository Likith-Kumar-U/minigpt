from pathlib import Path

import pytest

from minigpt.model import GPT
from minigpt.train import load_config

CONFIGS = Path(__file__).parent.parent / "configs"
VOCAB = 4096


@pytest.mark.parametrize(
    "name, expected_params",
    [("micro", None), ("tiny", 4_262_144), ("small", 12_292_992), ("medium", 27_402_752)],
)
def test_config_loads_and_has_expected_size(name, expected_params):
    model_cfg, train_cfg = load_config(CONFIGS / f"{name}.yaml")
    model_cfg.vocab_size = VOCAB
    params = GPT(model_cfg).num_params()
    if expected_params is not None:
        assert params == expected_params
    assert train_cfg.out_dir == f"results/{name}"


def test_scaling_configs_differ_only_in_model_size():
    # A fair scaling study changes the model and nothing else.
    base = load_config(CONFIGS / "small.yaml")[1]
    for name in ["micro", "tiny", "medium"]:
        other = load_config(CONFIGS / f"{name}.yaml")[1]
        for field in ["batch_size", "max_steps", "learning_rate", "min_lr", "warmup_steps",
                      "weight_decay", "grad_clip", "eval_interval", "eval_iters", "seed"]:
            assert getattr(other, field) == getattr(base, field), f"{name}: {field} differs"
