"""Write a run's changing round times into its run folder (plan chapter 12, "Run folder").

Two files, written only when ``timing.per_round_jitter`` is above 0:

* ``round_times.npy``: d(s, t) with shape ``[T, stations]``; row t - 1 is round t;
* ``round_noise.json``: how often the stations are late.

"Late" here counts every station in every round, selected or not. It is known before training and is
the same for both approaches. Which selected stations were late in a round is in ``rounds.parquet``.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np

from ambagai.logging.whole_files import write_whole
from ambagai.timing.round_noise import RoundTimes

ROUND_TIMES_FILE = "round_times.npy"
ROUND_NOISE_FILE = "round_noise.json"


def lateness_record(round_times: RoundTimes) -> dict[str, object]:
    """Count the late station rounds.

    With 150 rounds and 47 stations there are 150 x 47 = 7,050 station rounds. If 141 of them are
    past the deadline, the late share is 141 / 7,050 = 0.02.

    Args:
        round_times: the run's times.

    Returns:
        ``per_round_jitter``, ``T``, ``D``, ``late_share``, ``n_stations_ever_late`` and
        ``late_rounds`` (how many rounds each station is late, in client order).
    """
    late = round_times.late()
    late_rounds = late.sum(axis=0)
    return {
        "per_round_jitter": round_times.level,
        "T": len(late),
        "D": round_times.deadline,
        "late_share": float(late.mean()),
        "n_stations_ever_late": int(np.count_nonzero(late_rounds)),
        "late_rounds": late_rounds.tolist(),
    }


def _times_bytes(round_times: RoundTimes) -> bytes:
    """Return the table of times in NumPy's ``.npy`` format."""
    buffer = io.BytesIO()
    np.save(buffer, round_times.times, allow_pickle=False)
    return buffer.getvalue()


def write_round_noise(run_dir: Path, round_times: RoundTimes) -> list[Path]:
    """Write the two files, or nothing when the noise is off.

    With fixed times ``timing.json`` already says everything, so a main run's folder holds the same
    files as before this option existed.

    Args:
        run_dir: the run folder, created when needed.
        round_times: the run's times.

    Returns:
        The paths written, empty when the noise is off.
    """
    if round_times.level == 0:
        return []
    run_dir.mkdir(parents=True, exist_ok=True)
    times_path, record_path = run_dir / ROUND_TIMES_FILE, run_dir / ROUND_NOISE_FILE
    write_whole(times_path, _times_bytes(round_times))
    record = json.dumps(lateness_record(round_times), indent=2, allow_nan=False) + "\n"
    write_whole(record_path, record.encode("utf-8"))
    return [times_path, record_path]
