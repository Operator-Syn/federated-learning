"""Save and load the final global model of a run, ``final_model.pt`` (plan chapter 12).

PyTorch is imported inside the functions, so the rest of the run records work without it.
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from ambagai.logging.whole_files import write_whole

if TYPE_CHECKING:
    import torch

FINAL_MODEL_FILE = "final_model.pt"


def write_final_model(run_dir: Path, state: Mapping[str, torch.Tensor]) -> Path:
    """Write the model's parameters.

    Args:
        run_dir: the run folder.
        state: the model's ``state_dict()``.

    Returns:
        The path of the file.
    """
    import torch

    buffer = io.BytesIO()
    torch.save(dict(state), buffer)
    path = run_dir / FINAL_MODEL_FILE
    write_whole(path, buffer.getvalue())
    return path


def read_final_model(run_dir: Path) -> dict[str, torch.Tensor]:
    """Read the parameters back, onto the CPU.

    Only plain tensors are read (``weights_only``), so a file from elsewhere cannot run code.

    Args:
        run_dir: the run folder.

    Returns:
        The state dict for ``model.load_state_dict``.
    """
    import torch

    return torch.load(run_dir / FINAL_MODEL_FILE, map_location="cpu", weights_only=True)
