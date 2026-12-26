"""What the server and a station send each other, as Flower records.

========== ============================ ==============================================
message    server to station            station to server
========== ============================ ==============================================
roll call  nothing                      which station it is, as a position
training   w(t) and the round number t  w(s, t), its row count n(s) and its mean loss
========== ============================ ==============================================

No record of a patient or a medicine count is ever in a message. Numbers travel as their exact
bytes, so a model arrives bit for bit as it was sent.
"""

from __future__ import annotations

from typing import cast

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict

from ambagai.models.params import Params
from ambagai.training.local import LocalUpdate

_MODEL, _TASK, _RESULT, _IDENTITY = "model", "task", "result", "identity"


class StationFailedError(RuntimeError):
    """A station that should have answered did not. The message names the station and the reason."""


def pack_task(params: Params, round_number: int) -> RecordDict:
    """Write the order to train.

    Args:
        params: w(t).
        round_number: t.

    Returns:
        The message content, the same for every station of the round.
    """
    return RecordDict({_MODEL: ArrayRecord(params), _TASK: ConfigRecord({"round": round_number})})


def unpack_task(content: RecordDict) -> tuple[Params, int]:
    """Read the order to train.

    Args:
        content: what :func:`pack_task` wrote.

    Returns:
        w(t) and t.
    """
    params = content.array_records[_MODEL].to_numpy_ndarrays()
    return params, cast(int, content.config_records[_TASK]["round"])


def pack_update(update: LocalUpdate) -> RecordDict:
    """Write a station's result.

    Args:
        update: what local training returned. Values that are not finite are sent as they are, so
            that the server sees and rejects them.

    Returns:
        The message content.
    """
    result = MetricRecord({"n_rows": update.n_rows, "mean_loss": update.mean_loss})
    return RecordDict({_MODEL: ArrayRecord(update.params), _RESULT: result})


def unpack_update(content: RecordDict) -> LocalUpdate:
    """Read a station's result.

    Args:
        content: what :func:`pack_update` wrote.

    Returns:
        The update.
    """
    result = content.metric_records[_RESULT]
    return LocalUpdate(
        params=content.array_records[_MODEL].to_numpy_ndarrays(),
        n_rows=cast(int, result["n_rows"]),
        mean_loss=cast(float, result["mean_loss"]),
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
    """Return what a reply holds, or stop when it reports a failure.

    Flower turns an error in a station's code into a reply with a reason instead of raising it.
    Taking such a station for one that did not return would quietly change who took part, so the
    run stops here.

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
