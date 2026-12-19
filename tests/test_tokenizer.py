import pytest

from minigpt.tokenizer import EOT_TOKEN, MiniTokenizer, train_tokenizer

CORPUS = [
    "Once upon a time there was a little girl named Lily.",
    "Lily loved to play with her red ball in the garden.",
    "One day the ball rolled away and Lily was sad.",
] * 50


@pytest.fixture()
def tok(tmp_path):
    path = train_tokenizer(CORPUS, vocab_size=300, save_path=tmp_path / "tok.json")
    return MiniTokenizer(path)


def test_roundtrip_returns_original_text(tok):
    text = "Once upon a time, Lily played with her ball!"
    assert tok.decode(tok.encode(text)) == text


def test_roundtrip_handles_unseen_characters(tok):
    text = "Café 123 ☕"
    assert tok.decode(tok.encode(text)) == text


def test_end_of_text_token_exists(tok):
    assert tok.eot_id is not None
    assert tok.decode([tok.eot_id]) == EOT_TOKEN


def test_vocab_size_respected(tok):
    assert tok.vocab_size <= 300
