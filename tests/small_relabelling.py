"""Let a plan label the made-up data again, which the checks for the partner's workbooks refuse."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from ambagai.config.schema import ResolvedConfig
from ambagai.data.pipeline import build
from ambagai.experiments import data_variants
from tests.small_dataset import _mark_checks_passed


def _build_made_up(config: ResolvedConfig, place: Path) -> None:
    """Build a variant although the list of workbooks and the expected counts are the partner's."""
    manifest = place / "data/lrd-manifest.json"
    # The list names no made-up workbook. Provenance hashes it later, so it comes back.
    listed = manifest.read_bytes()
    manifest.unlink()
    build(config, place, strict=False)
    _mark_checks_passed(place)
    manifest.write_bytes(listed)


@contextmanager
def made_up_builds() -> Iterator[None]:
    """Build every data variant inside the block from made-up workbooks."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(data_variants, "build", _build_made_up)
        yield
