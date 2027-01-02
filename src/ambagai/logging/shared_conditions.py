"""Give a code to each thing that two runs of one seed can share (Ch3 3.4.2 and 3.5.5).

Four things are fixed before round 1: every station's tier, who is online in every round, how long
every station takes, and the first model. Two runs can be paired only when these are the same. Each
function here reads one of them back from a finished run folder and returns a short code, so equal
codes mean equal conditions.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ambagai.availability.files import AVAILABILITY_FILE, TIERS_FILE
from ambagai.logging.fingerprint import fingerprint
from ambagai.logging.log_files import EVENTS_FILE
from ambagai.logging.read_events import read_events
from ambagai.timing.round_noise_files import ROUND_TIMES_FILE
from ambagai.timing.timing_file import TIMING_FILENAME

# As long as the codes of ``fingerprint``.
_LENGTH = 12


def availability_code(folder: Path) -> str:
    """Return the code of who was online in every round.

    Args:
        folder: a finished run folder.

    Returns:
        Twelve hexadecimal characters.
    """
    return fingerprint(np.load(folder / AVAILABILITY_FILE, allow_pickle=False))


def _short_code(value: object) -> str:
    """Return the code of a value read from JSON. The order of an object's fields has no effect."""
    text = json.dumps(value, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:_LENGTH]


def tiers_code(folder: Path) -> str:
    """Return the code of every station's tier.

    Args:
        folder: a finished run folder.

    Returns:
        Twelve hexadecimal characters.
    """
    record = json.loads((folder / TIERS_FILE).read_text(encoding="utf-8"))
    return _short_code([station["tier"] for station in record["stations"]])


def timing_code(folder: Path) -> str:
    """Return the code of every station's speed, bandwidth and time, and of the deadline.

    Where the speeds change from round to round, the times of every round are part of it.

    Args:
        folder: a finished run folder.

    Returns:
        Twelve hexadecimal characters. The order of the fields in the file does not matter.
    """
    usual = json.loads((folder / TIMING_FILENAME).read_text(encoding="utf-8"))
    by_round = folder / ROUND_TIMES_FILE
    if not by_round.is_file():
        return _short_code(usual)
    return _short_code([usual, fingerprint(np.load(by_round, allow_pickle=False))])


def first_model_hash(folder: Path) -> str | None:
    """Read from a run's log which weights it started with.

    Args:
        folder: a finished run folder.

    Returns:
        The hash of the first weights; None when the log is too quiet to say (``log.level``).
    """
    built = [
        event for event in read_events(folder / EVENTS_FILE) if event["event"] == "model_built"
    ]
    return built[-1]["data"]["first_weights_sha256"] if built else None
