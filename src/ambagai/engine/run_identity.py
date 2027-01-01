"""What a saved point of a run belongs to, so that it is never used for another run.

The finished run would otherwise be a mixture that nobody could repeat. A point therefore names the
settings, the seed, the data, the code, the packages, the processor and a fingerprint of what round
1 started with. A run goes on from it only when all of them are the same.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

import ambagai
from ambagai.checkpoints.point_file import PointError
from ambagai.engine.simulation import Simulation
from ambagai.logging.fingerprint import fingerprint

# What a run records about where it comes from, and what each part is called in a message.
_ORIGINS = {
    "config_hash": "other settings",
    "seed": "another seed",
    "data_manifests": "another build of the prepared data",
    "versions": "other package versions",
}
# The parts of the arithmetic record that can change a last digit. The list of loaded libraries is
# left out, because it depends on which command started the run.
_ARITHMETIC = ("processor", "torch", "numpy", "switches")


def source_hash() -> str:
    """Return one code for all source files of this package.

    Unlike a Git commit it also sees a change that is not committed, and it stays the same when only
    the documentation changes.

    Returns:
        A SHA-256 as text.
    """
    package = Path(ambagai.__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(
        package.rglob("*.py"), key=lambda path: path.relative_to(package).as_posix()
    ):
        digest.update(path.relative_to(package).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _start_of(simulation: Simulation) -> str:
    """Return one code for what round 1 starts with: first model, who is online, station times."""
    conditions = simulation.conditions
    times = np.ascontiguousarray(conditions.round_times.times)
    return fingerprint(*simulation.first_params, conditions.availability.online, times)


def run_identity(simulation: Simulation, provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Name everything that has to be the same for a run to go on from a saved point.

    Args:
        simulation: the run, before round 1.
        provenance: its provenance record.

    Returns:
        A description of what differs, should it differ, with the value of this run. The values
        are what JSON gives back, so they can be compared with those of a file.
    """
    arithmetic = provenance["arithmetic"]
    identity = {
        **{text: provenance[name] for name, text in _ORIGINS.items()},
        "another processor": {name: arithmetic[name] for name in _ARITHMETIC},
        "another version of the code": source_hash(),
        "another start of round 1": _start_of(simulation),
    }
    return json.loads(json.dumps(identity))


def check_identity(saved: Mapping[str, Any], identity: Mapping[str, Any]) -> None:
    """Refuse a point that does not belong to this run.

    Args:
        saved: the identity in the point.
        identity: what this run is, from :func:`run_identity`.

    Raises:
        PointError: naming everything that differs.
    """
    differs = [text for text, value in identity.items() if saved.get(text) != value]
    if differs:
        raise PointError(f"it comes from {', '.join(differs)}")
