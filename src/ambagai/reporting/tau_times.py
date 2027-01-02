"""Work out when each run of a report reached tau (Ch3 3.5.3, Eq 3.19).

tau comes from the baseline's S0 runs of Experiment 1 at K = 10 and is the same for both approaches,
every scenario and every K. Until those runs are finished there is no ``results/tau.json``. A
report is then written without the time to tau, and says why.

For the sensitivity runs there are two cases. Where a variant leaves the labels alone, the
main tau is its threshold too. Where it changes what counts as a surge, scores under the main labels
say nothing about it, so tau is made again from the variant's own S0 runs (Q16 in plan chapter 15).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ambagai.config.loader import load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.sensitivity import has_own_tau, variant_in, without_change
from ambagai.logging.events import log_event
from ambagai.logging.finished_run import FinishedRun
from ambagai.metrics.tau_file import TAU_FILE, Tau, TauFileError, read_tau, tau_from_runs
from ambagai.metrics.threshold import ThresholdTime, time_to_threshold

_LOG = logging.getLogger(__name__)

TIME = "time_to_tau"
_FROM_EXPERIMENT_1 = "the baseline's S0 runs of Experiment 1"
_OWN_RUNS = "this variant's own S0 runs of the baseline, because its labels are others"


@dataclass(frozen=True)
class TauTimes:
    """When the runs of a report reached tau.

    Attributes:
        tau: the threshold; None while it cannot be used.
        why_open: why not; empty when it can.
        times: condition and seed of every run to its time. Empty without tau.
        source: which runs tau comes from, for a reader.
    """

    tau: Tau | None
    why_open: str
    times: Mapping[tuple[str, int], ThresholdTime]
    source: str = _FROM_EXPERIMENT_1

    def of(self, run: FinishedRun) -> ThresholdTime:
        """Return the time of one run."""
        return self.times[run.condition_id, run.seed]


def reference_config(baseline: ResolvedConfig) -> ResolvedConfig:
    """Return the settings that tau's runs must have: the baseline under S0 at Experiment 1's K.

    Args:
        baseline: the settings of the baseline in any scenario of the report, with any K.

    Returns:
        The same settings under S0 and with that K.
    """
    data = baseline.to_dict()
    data["availability"] |= {"scenario": "S0", "S4_low_tier_p": None}
    data["fl"]["K"] = load_config("exp1").fl.K
    # These follow from K and are worked out again. The baseline uses none of them.
    data["selection"]["f3ast"]["r0"] = None
    data["selection"]["rbcs_f"]["target_rate"] = None
    data["selection"]["e3cs"]["min_prob"] = None
    return ResolvedConfig.model_validate(data)


def _main_tau(path: Path, baseline: ResolvedConfig) -> Tau:
    """Read tau and check that it was made with the settings of this report.

    Args:
        path: ``results/tau.json``.
        baseline: the settings of the baseline in the report.

    Returns:
        The threshold.

    Raises:
        TauFileError: when it is missing, damaged, a trial, or from runs with other settings.
    """
    tau = read_tau(path)
    # What a sensitivity variant changes did not hold for Experiment 1.
    if tau.config_hash != reference_config(without_change(baseline)).config_hash():
        raise TauFileError(
            f"{TAU_FILE} comes from {tau.condition_id}, whose settings are not those of these runs"
        )
    return tau


def _own_tau(baseline: ResolvedConfig, runs: Sequence[FinishedRun]) -> Tau:
    """Make the tau of a variant with other labels from its own baseline runs under S0.

    It is not written to a file: the runs are in the same experiment, so it is made again each time
    and can never be older than they are.

    Args:
        baseline: the settings of the baseline in the report.
        runs: the runs of the report, those for tau among them.

    Returns:
        The threshold.

    Raises:
        TauFileError: when those runs are not there.
    """
    wanted = reference_config(baseline)
    found = [run for run in runs if run.config_hash == wanted.config_hash()]
    if not found:
        raise TauFileError(
            f"the variant {variant_in(baseline)} has labels of its own, and its baseline runs "
            f"under S0 with K = {wanted.fl.K} are not finished"
        )
    # Which seeds are still missing is said by the completeness check, for every run alike.
    return tau_from_runs(
        found, baseline.metrics.threshold_fraction, planned=[run.seed for run in found]
    )


def _find_tau(
    results: Path, baseline: ResolvedConfig, runs: Sequence[FinishedRun]
) -> tuple[Tau, str]:
    """Find the threshold that some runs are held against, and say which runs it comes from."""
    if has_own_tau(baseline):
        return _own_tau(baseline, runs), f"{_OWN_RUNS} ({variant_in(baseline)})"
    return _main_tau(results / TAU_FILE, baseline), _FROM_EXPERIMENT_1


def _time_of(run: FinishedRun, tau: float) -> ThresholdTime:
    """Add up a run's rounds until it reaches tau."""
    rounds = run.rounds(["val_ba", "duration"])
    return time_to_threshold(rounds["val_ba"].tolist(), rounds["duration"].tolist(), tau)


def find_tau_times(
    results: Path, baseline: ResolvedConfig, runs: Sequence[FinishedRun]
) -> TauTimes:
    """Work out the time to tau of every run, or say why it stays open.

    Args:
        results: the folder for all results, with ``tau.json`` in it.
        baseline: the settings of the baseline in the report, in any scenario.
        runs: every run of the report. A surge variant makes its tau from the S0 runs among them.

    Returns:
        The times.
    """
    try:
        tau, source = _find_tau(results, baseline, runs)
    except TauFileError as error:
        # The name of the file says enough: the message of the error can hold this computer's paths.
        why = str(error).replace(str(results / TAU_FILE), f"results/{TAU_FILE}")
        log_event(
            _LOG,
            "tau_not_used",
            f"the time to tau stays open: {why}",
            level=logging.WARNING,
            reason=why,
        )
        return TauTimes(None, why, {})
    times = {(run.condition_id, run.seed): _time_of(run, tau.tau) for run in runs}
    never = [f"{condition}/seed_{seed}" for (condition, seed), t in times.items() if not t.reached]
    log_event(
        _LOG,
        "tau_times",
        f"{len(times) - len(never)} of {len(times)} runs reached tau = {tau.tau:.4f}",
        tau=tau.tau,
        source=source,
        tau_from=f"{tau.condition_id}, seeds {tau.seeds}",
        first_round={f"{c}/seed_{s}": time.round for (c, s), time in times.items()},
        never_reached=never,
    )
    return TauTimes(tau, "", times, source)
