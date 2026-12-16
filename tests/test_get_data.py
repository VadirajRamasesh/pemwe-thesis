"""Checks for rebuilding the raw file from its pieces."""
import hashlib

import pytest

from pemwe.get_data import NAME, join_parts


def make_parts(folder, chunks, fingerprint=None):
    folder.mkdir()
    for k, chunk in enumerate(chunks):
        (folder / f"{NAME}.part{k:02d}").write_bytes(chunk)
    whole = b"".join(chunks)
    (folder / f"{NAME}.sha256").write_text(fingerprint or hashlib.sha256(whole).hexdigest())
    return whole


def test_join_in_order(tmp_path):
    whole = make_parts(tmp_path / "parts", [b"abc", b"def", b"g"])
    out = join_parts(tmp_path / "parts", tmp_path / "raw")
    assert out.read_bytes() == whole


def test_wrong_fingerprint_is_refused(tmp_path):
    make_parts(tmp_path / "parts", [b"abc", b"def"], fingerprint="0" * 64)
    with pytest.raises(ValueError, match="does not match"):
        join_parts(tmp_path / "parts", tmp_path / "raw")
    assert not (tmp_path / "raw" / NAME).exists()
