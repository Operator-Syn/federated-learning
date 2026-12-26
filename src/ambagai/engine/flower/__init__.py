"""The parts of the Flower engine (Ch3 3.4.8, plan chapter 09, T-ENG-06).

The only package allowed to import ``flwr``; the engine itself is
:class:`ambagai.engine.flower_adapter.FlowerEngine`. Seven modules, one job each:

* ``messages``: what the server and a station send each other;
* ``station``: the station's side, which trains on the station's own rows;
* ``attempt_files``: keeps note of a station's tries, also when its worker process dies;
* ``strategy``: the server's side, which selects and averages with the shared round steps;
* ``grid``: waits for the replies of a round, and has silent workers replaced;
* ``runtime``: starts Flower's simulation and its worker processes;
* ``ending``: makes sure that they always end, also after an error or an interrupt.

Flower and Ray, which runs its worker processes, both report their use to their makers unless told
not to. Ray also answers the system's stop signal in its own way, which ends the program at once,
before it can clean up or log why it stopped. Both libraries read such switches while they are being
imported. Importing any module of this package runs this file first, so all of this is off before
either library loads.
"""

from __future__ import annotations

import os

_USAGE_REPORT_SWITCHES = ("FLWR_TELEMETRY_ENABLED", "RAY_USAGE_STATS_ENABLED")


def switch_off_usage_reports() -> None:
    """Tell Flower and Ray, in this process and those it starts, to send nothing to their makers.

    An earlier value is overwritten on purpose: a study on partner data sends nothing out.
    """
    os.environ.update(dict.fromkeys(_USAGE_REPORT_SWITCHES, "0"))


def leave_the_stop_signal_alone() -> None:
    """Tell Ray, in this process and those it starts, to put no signal handler of its own in place.

    ``ambagai.stop_signal`` decides what the stop signal does. Ray's handler would also print
    where a worker was when it crashed; the run records such a crash as ``worker_died``.
    """
    os.environ["RAY_DISABLE_FAILURE_SIGNAL_HANDLER"] = "1"


switch_off_usage_reports()
leave_the_stop_signal_alone()
