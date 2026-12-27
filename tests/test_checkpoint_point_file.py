"""The file format of a saved point: exact when whole, refused when not."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from ambagai.checkpoints.point_file import (
    PointContent,
    PointError,
    pack_point,
    read_point,
    unpack_point,
    write_point,
)

CONTENT = PointContent(
    arrays={
        "weights": np.array([[0.1, np.nan], [np.inf, -0.0]], dtype=np.float32),
        "counts": np.arange(3, dtype=np.int64),
        "one": np.array(2.5),
        "none": np.zeros((0, 4), dtype=np.float32),
    },
    facts={"state": 2**127 + 1, "losses": [0.1, float("nan")], "text": "ñ", "nothing": None},
)


def test_everything_comes_back_exactly(tmp_path: Path) -> None:
    """Types, shapes and bits of the arrays, and whole numbers longer than 64 bits."""
    write_point(tmp_path / "a.point", CONTENT)
    back = read_point(tmp_path / "a.point")
    assert back is not None and set(back.arrays) == set(CONTENT.arrays)
    for name, values in CONTENT.arrays.items():
        assert back.arrays[name].dtype == values.dtype
        assert back.arrays[name].shape == values.shape
        assert back.arrays[name].tobytes() == values.tobytes()
    assert repr(back.facts) == repr(CONTENT.facts)
    assert [path.name for path in tmp_path.iterdir()] == ["a.point"]


def test_no_file_is_no_error(tmp_path: Path) -> None:
    """Nothing was saved yet."""
    assert read_point(tmp_path / "a.point") is None


def test_every_cut_and_every_changed_byte_is_noticed() -> None:
    """Cut off after any byte, or with one byte changed, the file is refused and never misread."""
    data = pack_point(PointContent({"x": np.arange(2)}, {"y": 1}))
    for position in range(len(data)):
        changed = data[:position] + bytes([data[position] ^ 1]) + data[position + 1 :]
        for damaged in (data[:position], changed):
            with pytest.raises(PointError):
                unpack_point(damaged)


@pytest.mark.parametrize("data", [b"", b"\n", b"hello", b"ambagai-point 9 abc\nx"])
def test_another_kind_of_file_is_refused(data: bytes) -> None:
    """It could be from another program or a later version."""
    with pytest.raises(PointError, match="not a saved point"):
        unpack_point(data)


def test_a_file_that_cannot_be_read_is_refused(tmp_path: Path) -> None:
    """A folder in its place stands for a disk that gives an error."""
    (tmp_path / "a.point").mkdir()
    with pytest.raises(PointError, match="the disk could not read it"):
        read_point(tmp_path / "a.point")


def test_a_stop_while_writing_leaves_the_older_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The new content is under another name until it is whole."""
    path = tmp_path / "a.point"
    write_point(path, PointContent({}, {"round": 10}))

    def stop(source: Path, target: Path) -> None:
        """Stop between writing and renaming."""
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", stop)
    with pytest.raises(KeyboardInterrupt):
        write_point(path, PointContent({}, {"round": 20}))
    kept = read_point(path)
    assert kept is not None and kept.facts == {"round": 10}


def test_python_objects_are_not_written() -> None:
    """Their bytes are places in memory, which mean nothing to another process."""
    with pytest.raises(TypeError, match="'x' of a saved point holds Python objects"):
        pack_point(PointContent({"x": np.array([{}], dtype=object)}))
