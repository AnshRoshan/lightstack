"""Token budgeting never triggers the external tiktoken registry."""

from lightstack import utils


def test_missing_vocab_uses_conservative_local_bound(monkeypatch, tmp_path):
    import tiktoken

    def forbidden(*args, **kwargs):
        raise AssertionError("network-backed registry must not be called")

    monkeypatch.setattr(tiktoken, "get_encoding", forbidden)
    monkeypatch.setenv("LIGHTSTACK_TOKENIZER_FILE", str(tmp_path / "missing"))
    monkeypatch.setattr(utils, "_TOKENIZER", None)
    monkeypatch.setattr(utils, "_TOKENIZER_READY", False)
    assert utils.tokenizer_profile() == "utf8-byte-upper-bound-v1"
    assert utils.token_count("日本語😀") == len("日本語😀".encode("utf-8"))
    assert utils.token_count("") == 0


def test_bad_local_vocabulary_never_falls_through_to_download(monkeypatch, tmp_path):
    import tiktoken

    p = tmp_path / "wrong.tiktoken"
    p.write_bytes(b"not the expected vocabulary")

    def forbidden(*args, **kwargs):
        raise AssertionError("network-backed registry must not be called")

    monkeypatch.setattr(tiktoken, "get_encoding", forbidden)
    monkeypatch.setenv("LIGHTSTACK_TOKENIZER_FILE", str(p))
    monkeypatch.setattr(utils, "_TOKENIZER", None)
    monkeypatch.setattr(utils, "_TOKENIZER_READY", False)
    assert utils.token_count("test") == 4
    assert utils.tokenizer_profile() == "utf8-byte-upper-bound-v1"


def test_explicit_missing_path_does_not_require_default_tempdir(monkeypatch, tmp_path):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("no writable temporary directory")

    monkeypatch.setattr(utils.tempfile, "gettempdir", unavailable)
    monkeypatch.setenv("LIGHTSTACK_TOKENIZER_FILE", str(tmp_path / "missing"))
    monkeypatch.setattr(utils, "_TOKENIZER", None)
    monkeypatch.setattr(utils, "_TOKENIZER_READY", False)
    assert utils.token_count("fixture") == 7
