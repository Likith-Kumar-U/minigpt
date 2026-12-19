import numpy as np
import pytest

from minigpt.data import encode_stories_to_bin, get_batch, load_tokens
from minigpt.tokenizer import MiniTokenizer, train_tokenizer

STORIES = [
    "Once upon a time there was a little girl named Lily.",
    "Lily loved to play with her red ball in the garden.",
    "One day the ball rolled away and Lily was sad.",
] * 40


@pytest.fixture()
def tok(tmp_path):
    path = train_tokenizer(STORIES, vocab_size=300, save_path=tmp_path / "tok.json")
    return MiniTokenizer(path)


def test_bin_file_has_one_eot_per_story(tok, tmp_path):
    out = tmp_path / "train.bin"
    n = encode_stories_to_bin(STORIES, tok, out, chunk_size=7)
    data = load_tokens(out)
    assert len(data) == n
    assert int((data == tok.eot_id).sum()) == len(STORIES)


def test_first_story_decodes_back(tok, tmp_path):
    out = tmp_path / "train.bin"
    encode_stories_to_bin(STORIES, tok, out)
    data = load_tokens(out)
    first_end = int(np.where(data == tok.eot_id)[0][0])
    assert tok.decode(data[:first_end].tolist()) == STORIES[0]


def test_batch_shapes_and_shift(tok, tmp_path):
    out = tmp_path / "train.bin"
    encode_stories_to_bin(STORIES, tok, out)
    data = load_tokens(out)
    x, y = get_batch(data, batch_size=4, block_size=16, rng=np.random.default_rng(0))
    assert x.shape == (4, 16) and y.shape == (4, 16)
    # targets are inputs shifted by one position
    assert np.array_equal(x[:, 1:], y[:, :-1])
