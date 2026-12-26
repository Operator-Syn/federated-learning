"""Write a run's availability into its run folder (plan chapter 12, "Run folder").

Two files, read later by validation check 2 and by the paired-run comparison:

* ``availability.npy``: booleans ``[T, stations]``, True where the station was online;
* ``tiers.json``: the scenario and, per station in column order, its id, tier and assigned
  chance of being online.

Both hold only what the seed and the availability settings decide, with no time stamp and no
mechanism name, so two approaches run on one seed write byte-identical files. Run folders are
git-ignored: ``tiers.json`` names station ids, which stay off the public repository.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np

from ambagai.availability.draw import RunAvailability
from ambagai.logging.whole_files import write_whole

AVAILABILITY_FILE = "availability.npy"
TIERS_FILE = "tiers.json"


def _matrix_bytes(drawn: RunAvailability) -> bytes:
    """The availability matrix in NumPy's ``.npy`` format."""
    buffer = io.BytesIO()
    np.save(buffer, drawn.online, allow_pickle=False)
    return buffer.getvalue()


def tiers_record(drawn: RunAvailability) -> dict[str, object]:
    """The content of ``tiers.json``.

    Args:
        drawn: The run's availability.

    Returns:
        ``scenario``, ``assignment`` and ``stations``: one entry per matrix column with
        ``station_id``, ``tier`` and ``assigned_probability``.
    """
    stations = [
        {"station_id": station, "tier": tier, "assigned_probability": float(probability)}
        for station, tier, probability in zip(
            drawn.station_ids, drawn.tiers, drawn.probabilities, strict=True
        )
    ]
    return {"scenario": drawn.scenario, "assignment": drawn.assignment, "stations": stations}


def write_availability(run_dir: Path, drawn: RunAvailability) -> None:
    """Write ``availability.npy`` and ``tiers.json`` into a run folder.

    Args:
        run_dir: The run's folder; created when it does not exist.
        drawn: The run's availability.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    write_whole(run_dir / AVAILABILITY_FILE, _matrix_bytes(drawn))
    record = json.dumps(tiers_record(drawn), indent=2) + "\n"
    write_whole(run_dir / TIERS_FILE, record.encode("utf-8"))
