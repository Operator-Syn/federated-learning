"""The torch settings behind a repeatable run (T-ENG-04)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch

from ambagai.config.schema import EngineConfig
from ambagai.engine.determinism import pin_determinism


@pytest.fixture(autouse=True)
def restore_torch_settings() -> Iterator[None]:
    """Put the process-wide settings back, so no other test depends on this file."""
    threads, strict = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    yield
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(strict)


def test_one_thread_and_only_repeatable_operations() -> None:
    """The defaults of ``configs/base.yaml`` pin both."""
    torch.use_deterministic_algorithms(False)
    pin_determinism(EngineConfig())
    assert torch.get_num_threads() == 1
    assert torch.are_deterministic_algorithms_enabled()


def test_the_switch_turns_the_strict_mode_off() -> None:
    """``engine.deterministic: false`` allows the faster operations again."""
    torch.use_deterministic_algorithms(True)
    pin_determinism(EngineConfig(deterministic=False))
    assert not torch.are_deterministic_algorithms_enabled()
    assert torch.get_num_threads() == 1
