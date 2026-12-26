"""Write a run's times to ``timing.json`` in its run folder (plan chapter 12, "Run folder").

The file is local output: a run folder is git-ignored, because its values describe single stations.
"""

from __future__ import annotations

import json
from pathlib import Path

from ambagai.logging.whole_files import write_whole
from ambagai.timing.run_timing import RunTiming

TIMING_FILENAME = "timing.json"


def timing_payload(timing: RunTiming) -> dict[str, object]:
    """Turn a run's times into the fields of ``timing.json``.

    Args:
        timing: the run's times.

    Returns:
        ``u``, ``b`` and ``d`` (one number per station, in client order), ``D``, ``B`` and
        ``n_stations_d_gt_D``.
    """
    return {
        "u": timing.speeds.time_per_sample.tolist(),
        "b": timing.speeds.bandwidth.tolist(),
        "d": timing.round_times.tolist(),
        "D": timing.deadline,
        "B": timing.model_size,
        "n_stations_d_gt_D": timing.n_slower_than_deadline,
    }


def write_timing(run_dir: Path, timing: RunTiming) -> Path:
    """Write ``timing.json`` into the run folder, creating the folder when needed.

    Numbers are written in full, so reading them back gives the same values and two runs with the
    same times give the same bytes.

    Args:
        run_dir: the run folder, ``runs/<experiment>/<condition_id>/seed_<k>``.
        timing: the run's times.

    Returns:
        The path of the file.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / TIMING_FILENAME
    text = json.dumps(timing_payload(timing), indent=2, allow_nan=False)
    write_whole(path, (text + "\n").encode("utf-8"))
    return path
