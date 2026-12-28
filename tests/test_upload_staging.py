"""Local staging quotas, lifecycle, path and collision guards."""

from __future__ import annotations

import asyncio

import pytest

from lightstack.web.upload_staging import UploadError, UploadStaging


def _stage(store, name, *parts, declared=None):
    async def chunks():
        for part in parts:
            yield part

    return asyncio.run(store.stage(name, chunks(), declared))


def _store(tmp_path, **overrides):
    return UploadStaging(tmp_path / "staging", **{
        "max_file_bytes": 16, "max_total_bytes": 24, "max_files": 3, **overrides,
    })


@pytest.mark.parametrize("name", [
    "../private.pdf", "/etc/private.txt", r"C:\private.txt", r"..\private.txt",
    "a:b.pdf", ".hidden.pdf", "CON.txt", "NUL .txt", "fake.pdf.", "bad\nfile.txt",
    "bad\u202efile.txt", "evil.exe", "password",
])
def test_invalid_filename_is_rejected_before_any_write(tmp_path, name):
    store = _store(tmp_path)
    with pytest.raises(UploadError):
        _stage(store, name, b"x")
    assert list(store.root.iterdir()) == []
    store.close()


def test_staged_name_collision_and_stable_index_identity(tmp_path):
    store = _store(tmp_path)
    first = _stage(store, "report.txt", b"one")
    copied = _stage(store, "report.txt", b"one")
    revised = _stage(store, "report.txt", b"two")
    assert len({upload.token for upload in (first, copied, revised)}) == 3
    assert first.source == copied.source != revised.source
    assert first.path.read_bytes() == b"one" and revised.path.read_bytes() == b"two"
    assert set(first.public()) == {"upload_id", "filename", "bytes"}
    assert str(tmp_path) not in str(store.list()) + first.source
    store.close()
    assert not store.root.exists()


def test_incremental_byte_count_and_file_count_quotas_release_on_error(tmp_path):
    store = _store(tmp_path, max_files=2)
    first = _stage(store, "a.txt", b"x" * 16, declared=16)
    with pytest.raises(UploadError) as failure:
        _stage(store, "b.txt", b"y" * 8, b"extra")
    assert failure.value.status == 413
    assert store.list() == [first.public()]
    second = _stage(store, "b.txt", b"y" * 8)
    with pytest.raises(UploadError) as failure:
        _stage(store, "c.txt", b"z")
    assert failure.value.status == 413
    store.discard(first.token)
    store.discard(second.token)
    assert store.list() == [] and list(store.root.iterdir()) == []
    store.close()


@pytest.mark.parametrize(("parts", "size"), [((b"",), None), ((b"abc",), 2), ((b"abc",), 4), ((b"x"*17,), None)])
def test_empty_declared_mismatch_and_oversize_release_slot(tmp_path, parts, size):
    store = _store(tmp_path)
    with pytest.raises(UploadError):
        _stage(store, "fixture.txt", *parts, declared=size)
    assert store.list() == [] and list(store.root.iterdir()) == []
    store.close()


def test_interrupted_stream_removes_partial_file(tmp_path):
    store = _store(tmp_path)

    async def chunks():
        yield b"abc"
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(store.stage("fixture.txt", chunks()))
    assert store.list() == [] and list(store.root.iterdir()) == []
    store.close()


def test_claim_does_not_delete_failed_batch_and_disallows_parallel_claim(tmp_path):
    store = _store(tmp_path)
    upload = _stage(store, "a.txt", b"payload")
    with pytest.raises(RuntimeError), store.claim([upload.token]) as batch:
        assert batch == [upload] and store.list() == []
        for fn in (lambda: store.discard(upload.token), lambda: store.claim([upload.token]).__enter__()):
            with pytest.raises(UploadError) as failure:
                fn()
            assert failure.value.status == 409
        raise RuntimeError("fixture indexing failure")
    assert store.list() == [upload.public()]
    with store.claim([upload.token]) as batch:
        store.consume(batch)
    assert store.list() == [] and not upload.path.exists()
    store.close()


def test_mutated_or_duplicate_id_and_preexisting_root_fail_closed(tmp_path):
    store = _store(tmp_path)
    with pytest.raises(UploadError):
        _store(tmp_path)
    upload = _stage(store, "a.txt", b"original")
    upload.path.write_bytes(b"tampered")
    for ids in ([upload.token], [upload.token, upload.token], ["../../outside"]):
        with pytest.raises(UploadError), store.claim(ids):
            pytest.fail("must not claim invalid staging")
    store.discard(upload.token)
    store.close()


def test_existing_symlink_is_not_followed_or_removed(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = outside / "marker"
    marker.write_text("keep")
    staging = tmp_path / "staging"
    try:
        staging.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(UploadError):
        _store(tmp_path)
    assert staging.is_symlink() and marker.read_text() == "keep"
