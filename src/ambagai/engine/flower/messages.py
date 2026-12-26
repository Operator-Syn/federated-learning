"""What the server and a station send each other, as Flower records.

========== ============================ ==============================================
message    server to station            station to server
========== ============================ ==============================================
roll call  nothing                      which station it is, as a position
training   w(t), the round number t and w(s, t), its row count n(s), its mean loss and
           the row count n(s)           that of each epoch; the tries that failed, if any
========== ============================ ==============================================

No record of a patient or a medicine count is ever in a message. Numbers travel as their exact
bytes, so a model arrives bit for bit as it was sent.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import cast

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict

from ambagai.engine.attempts import StationTraining
from ambagai.logging.training_failures import FailedAttempt
from ambagai.models.params import Params
from ambagai.training.local import LocalUpdate

_MODEL, _TASK, _RESULT, _IDENTITY = "model", "task", "result", "identity"
_FAILURES = "failures"


class StationFailedError(RuntimeError):
    """The stations cannot be reached or their program is broken, so no round can be played.

    What goes wrong in a station's training is not raised but reported, see
    :mod:`ambagai.engine.attempts`.
    """


def pack_task(params: Params, round_number: int, n_rows: int) -> RecordDict:
    """Write the order to train.

    Args:
        params: w(t).
        round_number: t.
        n_rows: n(s), the rows the station has to train on.

    Returns:
        The message content.
    """
    task = ConfigRecord({"round": round_number, "n_rows": n_rows})
    return RecordDict({_MODEL: ArrayRecord(params), _TASK: task})


def unpack_task(content: RecordDict) -> tuple[Params, int, int]:
    """Read the order to train.

    Args:
        content: what :func:`pack_task` wrote.

    Returns:
        w(t), t and n(s).
    """
    task = content.config_records[_TASK]
    params = content.array_records[_MODEL].to_numpy_ndarrays()
    return params, cast(int, task["round"]), cast(int, task["n_rows"])


def _pack_update(update: LocalUpdate) -> RecordDict:
    """Write a station's update.

    Args:
        update: what local training returned. Values that are not finite are sent as they are, so
            that the server sees and rejects them.

    Returns:
        The message content.
    """
    result = MetricRecord(
        {
            "n_rows": update.n_rows,
            "mean_loss": update.mean_loss,
            "epoch_losses": list(update.epoch_losses),
        }
    )
    return RecordDict({_MODEL: ArrayRecord(update.params), _RESULT: result})


def _unpack_update(content: RecordDict) -> LocalUpdate:
    """Read a station's update.

    Args:
        content: what :func:`_pack_update` wrote.

    Returns:
        The update.
    """
    result = content.metric_records[_RESULT]
    return LocalUpdate(
        params=content.array_records[_MODEL].to_numpy_ndarrays(),
        n_rows=cast(int, result["n_rows"]),
        mean_loss=cast(float, result["mean_loss"]),
        epoch_losses=tuple(cast(list[float], result["epoch_losses"])),
    )


def pack_training(training: StationTraining) -> RecordDict:
    """Write what became of a station's training.

    Args:
        training: the update, the tries that failed, or both.

    Returns:
        The message content.
    """
    content = RecordDict() if training.update is None else _pack_update(training.update)
    if training.failures:
        failures = json.dumps([asdict(failure) for failure in training.failures])
        content[_FAILURES] = ConfigRecord({_FAILURES: failures})
    return content


def unpack_training(content: RecordDict) -> StationTraining:
    """Read what became of a station's training.

    Args:
        content: what :func:`pack_training` wrote.

    Returns:
        The training.
    """
    failures: list[dict] = []
    if _FAILURES in content:
        failures = json.loads(cast(str, content.config_records[_FAILURES][_FAILURES]))
    return StationTraining(
        update=_unpack_update(content) if _RESULT in content else None,
        failures=tuple(FailedAttempt(**failure) for failure in failures),
    )


def pack_identity(station: int) -> RecordDict:
    """Write a station's answer to the roll call.

    Args:
        station: its position.

    Returns:
        The message content.
    """
    return RecordDict({_IDENTITY: ConfigRecord({"station": station})})


def unpack_identity(content: RecordDict) -> int:
    """Read a station's answer to the roll call.

    Args:
        content: what :func:`pack_identity` wrote.

    Returns:
        The station's position.
    """
    return cast(int, content.config_records[_IDENTITY]["station"])


def open_reply(reply: Message, sender: str) -> RecordDict:
    """Return what a reply holds, or stop when it reports an error.

    A station reports a failed training in its answer, also when a worker process died during it. An
    error that comes instead of an answer is one of the program around the training, such as a full
    disk, a config the station cannot read or a Ray that crashed. No later round would work either.
    Flower turns it into a reply with a reason, and the run stops here.

    Args:
        reply: the reply.
        sender: who sent it and when, for the message.

    Returns:
        Its content.

    Raises:
        StationFailedError: when the reply is an error.
    """
    if reply.has_error():
        raise StationFailedError(f"{sender} failed: {reply.error.reason}")
    return reply.content
