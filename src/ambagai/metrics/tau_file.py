"""Store tau with the runs it comes from, and read it back (``results/tau.json``, Eq 3.19).

Every later analysis reads tau from this file, so both approaches and every scenario are held to the
same threshold. The file names the runs behind it, so a tau made with other settings can be told
from the right one: compare its ``config_hash`` with that of the baseline's S0 condition.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ambagai.logging.events import log_event
from ambagai.logging.finished_run import FinishedRun, require_fields
from ambagai.logging.whole_files import write_whole
from ambagai.metrics.threshold import reference_threshold

_LOG = logging.getLogger(__name__)

TAU_FILE = "tau.json"
# The mechanism and the scenario that BA_base is measured with (Eq 3.19).
REFERENCE = ("baseline_fedavg", "S0")


class TauFileError(ValueError):
    """There is no usable ``tau.json``. The message says what to do."""


@dataclass(frozen=True)
class Tau:
    """The threshold and where it comes from.

    Attributes:
        tau: the threshold.
        fraction: ``metrics.threshold_fraction``.
        ba_base: mean final validation balanced accuracy of the runs.
        condition_id: the condition of the runs, the baseline under S0.
        config_hash: the hash of its settings.
        seeds: the seeds of the runs.
        final_val_ba: the final validation balanced accuracy of each seed, in the same order.
        missing_seeds: planned seeds without a run; with one, this tau is a trial and no result.
    """

    tau: float
    fraction: float
    ba_base: float
    condition_id: str
    config_hash: str
    seeds: list[int]
    final_val_ba: list[float]
    missing_seeds: list[int] = field(default_factory=list)


def make_tau(
    condition_id: str,
    config_hash: str,
    seeds: Sequence[int],
    final_val_ba: Sequence[float],
    fraction: float,
    missing_seeds: Sequence[int] = (),
) -> Tau:
    """Work out tau from scores.

    Args:
        condition_id: the condition of the runs.
        config_hash: the hash of its settings.
        seeds: one per run.
        final_val_ba: the runs' ``overall_val_ba_final``, in the same order.
        fraction: ``metrics.threshold_fraction``.
        missing_seeds: planned seeds without a run.

    Returns:
        The threshold with its origin.

    Raises:
        TauFileError: when a seed is there twice or a score is missing.
        ThresholdError: when a score is not a balanced accuracy.
    """
    if len(set(seeds)) != len(seeds) or len(seeds) != len(final_val_ba):
        raise TauFileError(
            f"tau needs one score per seed, got seeds {list(seeds)} and {len(final_val_ba)} scores"
        )
    return Tau(
        tau=reference_threshold(final_val_ba, fraction),
        fraction=fraction,
        # A fraction of 1 leaves the mean as it is.
        ba_base=reference_threshold(final_val_ba, 1.0),
        condition_id=condition_id,
        config_hash=config_hash,
        seeds=list(seeds),
        final_val_ba=list(final_val_ba),
        missing_seeds=list(missing_seeds),
    )


def _check_reference_runs(runs: Sequence[FinishedRun]) -> None:
    """Check that the runs are what Eq 3.19 averages: the baseline under S0, one condition.

    Raises:
        TauFileError: when there is no run, the runs have other settings than each other or than
            the reference, or one of them skipped a station and has to be repeated.
    """
    if len({run.config_hash for run in runs}) != 1:
        raise TauFileError(
            "tau needs finished runs of exactly one condition, got "
            f"{sorted({run.condition_id for run in runs}) or 'none'}"
        )
    config = runs[0].config
    if (config.selection.mechanism, config.availability.scenario) != REFERENCE:
        raise TauFileError(
            f"tau comes from {' under '.join(REFERENCE)}, not from {runs[0].condition_id}"
        )
    skipped = [run.seed for run in runs if run.summary["has_skipped_trainings"]]
    if skipped:
        raise TauFileError(
            f"the runs of seeds {skipped} went on without a station that failed; repeat them "
            "before tau is made"
        )


def _missing_seeds(runs: Sequence[FinishedRun], planned: Sequence[int], trial: bool) -> list[int]:
    """Compare the seeds of the runs with the planned ones.

    Args:
        runs: the runs of one condition.
        planned: the seeds of the plan.
        trial: whether some may be missing.

    Returns:
        The planned seeds without a run.

    Raises:
        TauFileError: when a run has a seed that was not planned, or one is missing and this is no
            trial.
    """
    there = {run.seed for run in runs}
    extra = sorted(there - set(planned))
    if extra:
        raise TauFileError(
            f"the runs of seeds {extra} are not in the plan, exp.seeds is {list(planned)}"
        )
    missing = [seed for seed in planned if seed not in there]
    if missing and not trial:
        raise TauFileError(
            f"tau is the mean of {len(planned)} runs, and those of seeds {missing} are missing; "
            "finish them first"
        )
    return missing


def tau_from_runs(
    runs: Sequence[FinishedRun],
    fraction: float,
    trial: bool = False,
    planned: Sequence[int] | None = None,
) -> Tau:
    """Work out tau from the finished S0 runs of the baseline.

    Args:
        runs: one per planned seed.
        fraction: ``metrics.threshold_fraction``.
        trial: accept that seeds are missing, to try something out before all runs are finished.
            The threshold then names the missing ones.
        planned: the seeds of the plan. By default the ``exp.seeds`` in the settings of the first
            run, which is the plan as it was when that run was made.

    Returns:
        The threshold with its origin.

    Raises:
        TauFileError: when the runs are not the ones Eq 3.19 asks for.
        FinishedRunError: when a run has no final validation score.
    """
    _check_reference_runs(runs)
    missing_seeds = _missing_seeds(runs, planned or runs[0].config.exp.seeds, trial)
    require_fields(runs, ["overall_val_ba_final"])
    return make_tau(
        runs[0].condition_id,
        runs[0].config_hash,
        [run.seed for run in runs],
        [run.summary["overall_val_ba_final"] for run in runs],
        fraction,
        missing_seeds,
    )


def write_tau(path: Path, tau: Tau) -> None:
    """Write ``tau.json``, replacing an earlier one in one step.

    Args:
        path: the file, normally ``results/tau.json``.
        tau: the threshold.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(asdict(tau), indent=2, allow_nan=False)
    write_whole(path, (text + "\n").encode("utf-8"))
    log_event(
        _LOG,
        "tau_written",
        f"tau {tau.tau:.4f} = {tau.fraction:g} x {tau.ba_base:.4f}, the mean of "
        f"{len(tau.seeds)} runs of {tau.condition_id}"
        + (f"; only a trial, seeds {tau.missing_seeds} are missing" if tau.missing_seeds else ""),
        level=logging.WARNING if tau.missing_seeds else logging.INFO,
        **asdict(tau),
    )


def _check_consistent(path: Path, tau: Tau) -> None:
    """Work a stored tau out again from its own scores.

    Args:
        path: the file, for the message.
        tau: what it holds.

    Raises:
        TauFileError: when the scores give another base or another tau, or do not fit the seeds.
    """
    again = make_tau(tau.condition_id, tau.config_hash, tau.seeds, tau.final_val_ba, tau.fraction)
    if not (math.isclose(tau.tau, again.tau) and math.isclose(tau.ba_base, again.ba_base)):
        raise TauFileError(
            f"{path} was changed by hand: its scores give tau {again.tau:.6f} from a mean of "
            f"{again.ba_base:.6f}, not {tau.tau:.6f} from {tau.ba_base:.6f}"
        )


def read_tau(path: Path, trial: bool = False) -> Tau:
    """Read ``tau.json`` back.

    Args:
        path: the file.
        trial: accept a tau that was made before all of its runs were finished.

    Returns:
        The threshold with its origin.

    Raises:
        TauFileError: when the file is missing or damaged, its numbers do not follow from its
            scores, or it is a trial and that was not asked for.
    """
    if not path.is_file():
        raise TauFileError(
            f"{path} does not exist yet: tau comes from the baseline's S0 runs of Experiment 1, so "
            "finish those first"
        )
    try:
        tau = Tau(**json.loads(path.read_text(encoding="utf-8")))
        _check_consistent(path, tau)
    except TauFileError:
        raise
    except (TypeError, ValueError) as error:
        raise TauFileError(f"{path} is not a tau file: {error}") from error
    if tau.missing_seeds and not trial:
        raise TauFileError(
            f"{path} is only a trial: the runs of seeds {tau.missing_seeds} were missing when it "
            "was made. Make it again from all runs"
        )
    return tau
