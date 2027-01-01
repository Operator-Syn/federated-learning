"""Typed configuration schema (Pydantic v2) for every section of the config reference.

Design rules
------------
* Every section is a model with ``extra="forbid"``: an unknown key is an error that names the
  key, never a silent no-op.
* Every key has its documented default, so ``ResolvedConfig()`` is the full default config
  (``configs/base.yaml`` repeats the same defaults and a test keeps them in step).
* Keys whose valid values are *pluggable* (mechanism, model, engine, timing option, scenario,
  label series, scaling, deadline rule, class weights, loss reduction) are validated against the
  live registries in :mod:`ambagai.config.registry`, so a new option is one registry entry and
  the error message lists every valid option. Keys with a fixed value set use ``Literal`` (the
  message lists them).
* ``ResolvedConfig`` is the object the rest of the code receives. It is *resolved*: derived values
  are filled in and checked (see below).

Derived values (never hand-set)
-------------------------------
``selection.f3ast.beta = 1 / fl.T`` and ``selection.f3ast.r0 = fl.K / 47`` are computed when the
config is validated. Leave them ``null``; a hand-set value that disagrees with the formula is
rejected with a message naming the expected value, and a value equal to the formula is accepted
(so a resolved config can be loaded again). Because they are recomputed on every validation,
changing ``fl.T`` or ``fl.K`` (in YAML or with ``--set``) always changes them.

``features.historical_levels_months`` defaults to ``features.input_window`` when left null; an
explicit integer is accepted because chapter 04 allows any int, and it is used as given.

``timing.model_size = n_parameters * 4`` bytes cannot be computed at parse time: the model's
input dimension comes from the built feature matrix, and no model exists yet. It therefore stays
``null`` in a parsed config (and the loader refuses a hand-set value). Once a model exists call
``ResolvedConfig.with_model_size(n_parameters)``, which uses
:func:`ambagai.models.params.model_size_bytes`, the single source of the 4-bytes-per-parameter
rule, and returns a new validated config.

Baseline and the floor
----------------------
``selection.floor.rho`` is accepted (not an error) when ``selection.mechanism`` is
``baseline_fedavg``, but it is ignored: :attr:`ResolvedConfig.effective_rho` is ``0.0`` for the
baseline, and the config hash normalises rho for the baseline so equivalent baseline conditions
share an ID.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from ambagai.config import registry as reg
from ambagai.models.params import model_size_bytes

N_CLIENTS = 47

_YEAR_MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def _check_year_month(value: str) -> str:
    """Accept a month written as ``YYYY-MM``, such as 2025-01.

    Args:
        value: The text.

    Returns:
        The same text.

    Raises:
        ValueError: when it has another form or no such month exists.
    """
    if not _YEAR_MONTH.match(value):
        raise ValueError(f"{value!r} is not a year-month; use the form 'YYYY-MM' (e.g. '2025-01')")
    return value


YearMonth = Annotated[str, AfterValidator(_check_year_month)]


def _check_range(value: tuple[str, str]) -> tuple[str, str]:
    """Accept a month range that does not end before it starts.

    Args:
        value: First and last month. As ``YYYY-MM`` text they sort in time order.

    Returns:
        The same range.

    Raises:
        ValueError: when the start is after the end.
    """
    if value[0] > value[1]:
        raise ValueError(f"range start {value[0]} is after its end {value[1]}")
    return value


MonthRange = Annotated[tuple[YearMonth, YearMonth], AfterValidator(_check_range)]


def _registry_name(registry: reg.Registry) -> AfterValidator:
    """Validator factory: the value must be a name in ``registry`` (checked at validation time)."""
    return AfterValidator(registry.validate)


class _Section(BaseModel):
    """Base for every config section: unknown keys are errors."""

    model_config = ConfigDict(extra="forbid")


def _must_be_true(path: str, why: str) -> Callable[[bool], bool]:
    """Build a field validator that rejects anything but ``True``."""

    def check(value: bool) -> bool:
        """Return ``True`` unchanged and refuse any other value."""
        if value is not True:
            raise ValueError(f"{path} must be true ({why}); got {value!r}")
        return value

    return check


def _null_means(value: float) -> Callable[[Any], Any]:
    """Build a field validator that reads null as a value.

    Configs written before M5 hold null for the settings that were still to come from the papers.

    Args:
        value: what null stands for.

    Returns:
        The validator.
    """

    def fill(given: Any) -> Any:
        """Return the value for null and anything else unchanged."""
        return value if given is None else given

    return fill


# --------------------------------------------------------------------------------------- data
class QualityConfig(_Section):
    """Checks for hand-typed mistakes in the workbooks: flag, confirm, record (``ASSUMPTION``).

    Every value here is an ``ASSUMPTION`` default (plan 15, "Raised during implementation").
    The corrections file is found by name anywhere under ``data.raw_dir``, so it travels with
    the dataset folder and is never committed (it holds station-level cell contents).
    A count is "far above usual" when it is more than ``count_ratio`` times the median of the
    same station's positive values for the same medicine in the other months, and at least
    ``count_min_value``; a pair needs ``count_min_history`` other positive months to be judged.
    """

    corrections_file_name: str = "corrections.yaml"
    count_fields: list[Literal["registered", "allocation"]] = Field(
        default_factory=lambda: ["registered", "allocation"]
    )
    count_ratio: float = Field(default=5.0, gt=1)
    count_min_value: float = Field(default=20.0, ge=0)
    count_min_history: int = Field(default=6, ge=1)
    station_min_block_share: float = Field(default=0.5, gt=0, le=1)
    suggestion_cutoff: float = Field(default=0.6, gt=0, le=1)


class DataConfig(_Section):
    """Raw-data reading and cleaning rules (Ch3 3.3, Appendix A)."""

    raw_dir: str = "data/raw"
    window: MonthRange = ("2024-01", "2025-12")
    year_relabel: dict[str, dict[int, int]] = Field(
        default_factory=lambda: {"Captorpil 25mg": {2: 2025}, "Gliclazide 80mg": {2: 2025}},
        description="file -> band -> year",
    )
    amlodipine10_band2_year: Literal[2026, 2024] = 2026
    month_misspellings: dict[str, str] = Field(
        default_factory=lambda: {"Janaury": "January", "Otober": "October"}
    )
    month_from_block_position: bool = True
    medicine_name_from: Literal["filename", "block_label"] = "filename"
    out_of_stock_match: str = "out of stock"  # case-insensitive match in the distributed cell
    refused_values: list[str] = Field(default_factory=lambda: ["Refused", "Refuse"])
    keep_blank_and_zero_apart: bool = True
    flag_metformin_2025_05_distributed: bool = True
    medicine_groups_file: str = "data/reference/medicine_groups.csv"
    quality: QualityConfig = Field(default_factory=QualityConfig)


# ------------------------------------------------------------------------------------ labels
class LabelsConfig(_Section):
    """Demand-level labels (Ch3 3.3.2, Eq 3.3 and 3.4)."""

    series: Annotated[str, _registry_name(reg.LABEL_SERIES)] = "registered"
    lookback_months: int = Field(default=12, ge=1)
    upper_ratio: float = Field(default=1.5, gt=0)
    lower_ratio: float = Field(default=0.7, gt=0)
    min_positive_history: int = Field(default=6, ge=1)
    zero_current: Literal["exclude", "label"] = "exclude"
    missing_current: Literal["exclude"] = "exclude"
    classes: list[str] = Field(default_factory=lambda: ["below_usual", "usual", "surge"])

    @field_validator("classes")
    @classmethod
    def _classes_fixed(cls, value: list[str]) -> list[str]:
        """Refuse other class names or another order, because the order sets the codes 0, 1, 2."""
        if value != ["below_usual", "usual", "surge"]:
            raise ValueError(
                "labels.classes is fixed to ['below_usual', 'usual', 'surge'] (-> 0, 1, 2)"
            )
        return value

    @model_validator(mode="after")
    def _ratios_ordered(self) -> LabelsConfig:
        """Require the lower cut-off to be below the upper one, or "usual" would be empty."""
        if self.lower_ratio >= self.upper_ratio:
            raise ValueError(
                f"labels.lower_ratio ({self.lower_ratio}) must be below "
                f"labels.upper_ratio ({self.upper_ratio})"
            )
        return self


# ---------------------------------------------------------------------------------- features
class FeaturesConfig(_Section):
    """Model input features (Ch3 3.3.3, Table 3.3)."""

    input_window: Literal[3, 6] = 3
    lag1_registered: bool = True
    mean_registered_windows: list[Annotated[int, Field(ge=1)]] = Field(
        default_factory=lambda: [3, 6]
    )
    median12_positive_registered: bool = True
    std12_registered: bool = True
    lag1_allocation: bool = True
    lag1_gap: bool = True
    zero_allocation_flags_months: int = Field(default=3, ge=0)
    out_of_stock_flags_months: int = Field(default=3, ge=0)
    not_supplied_flags_months: int = Field(default=3, ge=0)
    both_series: bool = True
    historical_levels_months: int | None = Field(
        default=None, ge=1, description="null = derived: equals input_window"
    )
    unlabelled_level_code: Literal["no_level"] = "no_level"
    calendar_month: Literal["one_hot", "cyclical"] = "one_hot"
    medicine: Literal["one_hot"] = "one_hot"
    therapeutic_group: Literal["one_hot"] = "one_hot"
    scaling: Annotated[str, _registry_name(reg.FEATURE_SCALINGS)] = "log1p"
    missing_fill: Literal["zero_plus_indicator"] = "zero_plus_indicator"
    exclude_current_month: bool = True

    _both_series = field_validator("both_series")(
        _must_be_true("features.both_series", "registered and allocation features are both inputs")
    )
    _exclude_current = field_validator("exclude_current_month")(
        _must_be_true(
            "features.exclude_current_month", "including the target month leaks the label"
        )
    )


# ------------------------------------------------------------------------------------ splits
class SplitsConfig(_Section):
    """Time splits by target month (Ch3 3.3.3)."""

    history_only: MonthRange = ("2024-01", "2024-12")
    train: MonthRange = ("2025-01", "2025-08")
    val: MonthRange = ("2025-09", "2025-10")
    test: MonthRange = ("2025-11", "2025-12")
    by: Literal["target_month"] = "target_month"

    @model_validator(mode="after")
    def _ordered_and_disjoint(self) -> SplitsConfig:
        """Require each split to end before the next one starts, so no month is in two."""
        order = [("history_only", self.history_only), ("train", self.train), ("val", self.val)]
        order.append(("test", self.test))
        for (name_a, a), (name_b, b) in zip(order[:-1], order[1:], strict=True):
            if a[1] >= b[0]:
                raise ValueError(f"splits.{name_a} {a} must end before splits.{name_b} {b} starts")
        return self


# ------------------------------------------------------------------- tiers and availability
class TiersConfig(_Section):
    """Station tiers by zero-allocation share (Ch3 3.3.4, Table 3.2)."""

    proxy: Literal["zero_allocation_share"] = "zero_allocation_share"
    sizes: list[Annotated[int, Field(ge=1)]] = Field(default_factory=lambda: [16, 15, 16])
    assignment: Literal["records", "random"] = "records"
    probabilities: list[Annotated[float, Field(ge=0, le=1)]] = Field(
        default_factory=lambda: [0.878, 0.791, 0.469]
    )

    @model_validator(mode="after")
    def _shape(self) -> TiersConfig:
        """Require three tiers that together hold every station, with one probability each."""
        if len(self.sizes) != 3:
            raise ValueError(f"tiers.sizes needs 3 tiers (high, medium, low), got {self.sizes}")
        if sum(self.sizes) != N_CLIENTS:
            raise ValueError(
                f"tiers.sizes must sum to {N_CLIENTS} stations, "
                f"got {self.sizes} = {sum(self.sizes)}"
            )
        if len(self.probabilities) != 3:
            raise ValueError(f"tiers.probabilities needs 3 values, got {self.probabilities}")
        return self


class AvailabilityConfig(_Section):
    """Availability scenarios S0 to S4 (Ch3 3.3.4, 3.3.5, Table 3.2)."""

    scenario: Annotated[str, _registry_name(reg.SCENARIOS)] = "S2"
    S1_p: float = Field(default=0.7, gt=0, le=1)
    S3_stickiness: float = Field(default=0.9, ge=0, lt=1)
    S3_initial: Literal["bernoulli_tier_p"] = "bernoulli_tier_p"
    S4_low_tier_values: list[Annotated[float, Field(ge=0, le=1)]] = Field(
        default_factory=lambda: [0.1, 0.3, 0.5, 0.7], min_length=1
    )
    S4_low_tier_p: float | None = Field(
        default=None, description="the sweep value one S4 run uses; needed when that run draws"
    )
    independent_draws: bool = True
    shared_across_approaches: bool = True

    _independent = field_validator("independent_draws")(
        _must_be_true("availability.independent_draws", "S1, S2 and S4 draw independently")
    )
    _shared = field_validator("shared_across_approaches")(
        _must_be_true(
            "availability.shared_across_approaches",
            "both approaches must see the same availability for a paired comparison",
        )
    )

    @model_validator(mode="after")
    def _low_tier_value_in_sweep(self) -> AvailabilityConfig:
        """One S4 run uses one of the sweep's own values (Table 3.2)."""
        if self.S4_low_tier_p is not None and self.S4_low_tier_p not in self.S4_low_tier_values:
            raise ValueError(
                f"availability.S4_low_tier_p {self.S4_low_tier_p} is not in "
                f"availability.S4_low_tier_values {self.S4_low_tier_values}"
            )
        return self


# ------------------------------------------------------------------------------------ timing
class TimingConfig(_Section):
    """Compute and communication times (Ch3 3.4.9, Eq 3.15 and 3.16).

    Every number here must be finite: an infinite scale or median would give a deadline or a round
    time that never ends.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    option: Annotated[str, _registry_name(reg.TIMING_OPTIONS)] = "lognormal"
    sigma: float = Field(default=0.75, gt=0)
    clip_percentiles: tuple[float, float] = (5, 95)
    median_time_per_sample: float = Field(default=1.0, gt=0)
    median_bandwidth: float = Field(default=1.0, gt=0)
    model_size: int | None = Field(
        default=None,
        gt=0,
        description="DERIVED, bytes = n_parameters * 4; null until a model exists "
        "(see ResolvedConfig.with_model_size). Not user input.",
    )
    independent_of_tiers: bool = True
    deadline_rule: Annotated[str, _registry_name(reg.DEADLINE_RULES)] = "fixed_p90"
    deadline_multiplier: float = Field(default=1.5, gt=0)
    deadline_percentile: float = Field(default=90, gt=0, le=100)
    deadline_scale: float = Field(default=1.0, gt=0)
    per_round_jitter: float = Field(
        default=0.0,
        description="spread of a station's speeds between rounds; 0 = fixed for the run",
    )
    timeout_reachable: bool = False
    empty_round_duration: Literal["deadline", "zero"] = "deadline"
    trace_file: str | None = None

    _independent = field_validator("independent_of_tiers")(
        _must_be_true("timing.independent_of_tiers", "times are drawn independently of tiers")
    )

    @field_validator("per_round_jitter")
    @classmethod
    def _jitter_in_range(cls, value: float) -> float:
        """Accept 0 to 1. A larger value is most likely a percentage typed by mistake."""
        if not 0 <= value <= 1:
            raise ValueError(
                f"timing.per_round_jitter must be from 0 (fixed speeds) to 1, got {value}; it is "
                "a spread on the log scale, so 0.2 puts a station's speed between 0.72 and 1.39 "
                "times its usual one in 9 of 10 rounds"
            )
        return value

    @field_validator("clip_percentiles")
    @classmethod
    def _clip_ordered(cls, value: tuple[float, float]) -> tuple[float, float]:
        """Require two percentiles from 0 to 100, the lower one first."""
        low, high = value
        if not 0 <= low < high <= 100:
            raise ValueError(f"clip_percentiles must satisfy 0 <= low < high <= 100, got {value}")
        return value

    @model_validator(mode="after")
    def _trace_needs_file(self) -> TimingConfig:
        """Require a trace file when the timing comes from a trace."""
        if self.option == "trace" and not self.trace_file:
            raise ValueError("timing.option 'trace' needs timing.trace_file to be set")
        return self


# ------------------------------------------------------------------------- model and training
class MlpConfig(_Section):
    """MLP hyperparameters (Table 3.3)."""

    hidden: list[Annotated[int, Field(ge=1)]] = Field(
        default_factory=lambda: [64, 32], min_length=1
    )
    activation: Literal["relu"] = "relu"


class LstmConfig(_Section):
    """LSTM hyperparameters."""

    hidden_size: int = Field(default=32, ge=1)
    num_layers: int = Field(default=1, ge=1)


class ModelConfig(_Section):
    """Model choice and architecture (Ch3 3.4.7)."""

    name: Annotated[str, _registry_name(reg.MODELS)] = "mlp"
    mlp: MlpConfig = Field(default_factory=MlpConfig)
    lstm: LstmConfig = Field(default_factory=LstmConfig)
    dropout: float = Field(default=0.0, ge=0, lt=1)
    n_classes: Literal[3] = 3


class TrainConfig(_Section):
    """Local training (Ch3 3.4.7, Table 3.3)."""

    optimizer: Literal["sgd"] = "sgd"
    lr: float = Field(default=0.01, gt=0)
    momentum: float = Field(default=0.0, ge=0, lt=1)
    weight_decay: float = Field(default=0.0, ge=0)
    local_epochs: int = Field(default=2, ge=1, description="E")
    batch_size: Literal[16] = 16
    loss: Literal["class_weighted_ce"] = "class_weighted_ce"
    loss_reduction: Annotated[str, _registry_name(reg.LOSS_REDUCTIONS)] = Field(
        default="rows",
        description="what a batch's summed weighted loss is divided by: its number of rows, or "
        "the sum of their class weights",
    )
    class_weights: Annotated[str, _registry_name(reg.CLASS_WEIGHTINGS)] = "per_station_balanced"
    device: Literal["cpu", "cuda"] = "cpu"


# ------------------------------------------------------------------- rounds and selection
class FLConfig(_Section):
    """Federated rounds (Ch3 3.4)."""

    n_clients: int = N_CLIENTS
    K: int = Field(default=10, ge=1, le=N_CLIENTS, description="stations selected per round, 1..47")
    T: int = Field(default=150, ge=1, description="rounds")
    empty_round_policy: Literal["carry_over"] = "carry_over"

    @field_validator("n_clients")
    @classmethod
    def _n_clients_fixed(cls, value: int) -> int:
        """Refuse another number of stations, because the study has a fixed set."""
        if value != N_CLIENTS:
            raise ValueError(f"fl.n_clients is fixed at {N_CLIENTS} (the stations); got {value}")
        return value


class FloorConfig(_Section):
    """Participation floor (Ch3 3.4.5, Eq 3.12)."""

    rho: float = Field(default=0.10, ge=0, lt=1)
    counts: Literal["selections"] = "selections"
    order: Literal["furthest_behind_first"] = "furthest_behind_first"
    tie_break: Literal["random", "station_index"] = "random"
    candidates: Literal["checked_in", "all"] = "checked_in"


class F3ASTConfig(_Section):
    """F3AST (Ribero et al., 2023). ``beta`` and ``r0`` are derived; leave them null."""

    beta: float | None = Field(default=None, description="DERIVED: 1 / fl.T")
    r0: float | None = Field(default=None, description="DERIVED: fl.K / 47")
    data_share: Literal["n_train_proportional"] = "n_train_proportional"
    weight_clip: float | None = Field(default=None, gt=0)


class RBCSFBanditConfig(_Section):
    """How RBCS-F learns the stations' times (T. Huang et al., 2021, Table 2, p. 9)."""

    ridge: float = Field(default=1.0, gt=0, description="lambda of the ridge regression")
    exploration: float = Field(default=0.1, ge=0, description="alpha, the same in every round")
    seconds_per_median: float = Field(
        default=4.6,
        gt=0,
        description="how many of the paper's seconds the median station time counts as",
    )


class RBCSFConfig(_Section):
    """RBCS-F (T. Huang et al., 2021). Spec and pages: ``docs/mechanism_review.md``."""

    target_rate: float | None = Field(
        default=None, gt=0, le=1, description="beta; null = 0.75 of an equal share, fl.K / 47"
    )
    tradeoff: float = Field(default=5.0, ge=0, description="V, units of queue per second")
    bandit: RBCSFBanditConfig = Field(default_factory=RBCSFBanditConfig)

    _tradeoff_from_paper = field_validator("tradeoff", mode="before")(_null_means(5.0))


class E3CSConfig(_Section):
    """E3CS (T. Huang et al., 2022). Spec and pages: ``docs/mechanism_review.md``."""

    min_prob: float | None = Field(
        default=None, ge=0, le=1, description="sigma; null = 0.5 of an equal share, fl.K / 47"
    )
    lr: float = Field(default=0.5, gt=0, lt=1, description="eta, how fast the weights move")
    sees_availability: Literal[False] = False

    _lr_from_paper = field_validator("lr", mode="before")(_null_means(0.5))


class SelectionConfig(_Section):
    """Client selection mechanism and floor (Ch3 3.4.3 to 3.4.5)."""

    mechanism: Annotated[str, _registry_name(reg.MECHANISMS)] = "f3ast"
    floor: FloorConfig = Field(default_factory=FloorConfig)
    f3ast: F3ASTConfig = Field(default_factory=F3ASTConfig)
    rbcs_f: RBCSFConfig = Field(default_factory=RBCSFConfig)
    e3cs: E3CSConfig = Field(default_factory=E3CSConfig)


# ------------------------------------------------------------- experiments, metrics, stats
_TUNING_GRID_DEFAULT: dict[str, list[Any]] = {
    "local_epochs": [1, 2, 5],
    "lr": [0.1, 0.01, 0.001],
    "mlp_hidden": [[32, 16], [64, 32], [128, 64]],
    # ASSUMPTION: the chapters give no sizes to try for the LSTM. As many as for the MLP, so that
    # both models get the same number of tries.
    "lstm_hidden": [16, 32, 64],
    "input_window": [3, 6],
}


class PilotRule(_Section):
    """When validation balanced accuracy is still rising at the last round (Ch3 3.4.10).

    ``ASSUMPTION`` on every number: Ch3 raises T "if validation balanced accuracy is still rising at
    round 150" and does not say how that is judged. With the values below and T = 150, the mean over
    rounds 141 to 150 is compared with the mean over rounds 126 to 135.
    """

    averaged_rounds: int = Field(default=10, ge=1, description="rounds in each of the two means")
    rounds_apart: int = Field(default=15, ge=1, description="how far the earlier mean lies back")
    min_rise: float = Field(default=0.005, ge=0, description="a larger difference is a rise")
    rounds_to_try: list[Annotated[int, Field(ge=1)]] = Field(
        default_factory=lambda: [150, 200, 300], min_length=1, description="values of T"
    )

    @model_validator(mode="after")
    def _enough_rounds(self) -> PilotRule:
        """Require rising values of T, the first of them long enough for both means."""
        if self.rounds_to_try != sorted(set(self.rounds_to_try)):
            raise ValueError("exp.pilot_rule.rounds_to_try must go up")
        if self.rounds_to_try[0] < self.averaged_rounds + self.rounds_apart:
            raise ValueError(
                "exp.pilot_rule.rounds_to_try starts with fewer rounds than the rule compares"
            )
        return self


class ExpConfig(_Section):
    """Seeds and tuning (Ch3 3.4.10, 3.5.5)."""

    seeds: list[Annotated[int, Field(ge=0)]] = Field(
        default_factory=lambda: list(range(10)), min_length=1
    )
    tuning_seeds: list[Annotated[int, Field(ge=0)]] = Field(
        default_factory=lambda: [0, 1, 2], min_length=1
    )
    tuning_scenario: Literal["S0"] = "S0"
    tuning_grid: dict[str, list[Any]] = Field(
        default_factory=lambda: {k: list(v) for k, v in _TUNING_GRID_DEFAULT.items()},
        description="Table 3.3 grid (added: the chapters list it but 04 has no key for it)",
    )
    pilot_rule: PilotRule = Field(default_factory=PilotRule)

    @field_validator("seeds", "tuning_seeds")
    @classmethod
    def _unique(cls, value: list[int]) -> list[int]:
        """Refuse a seed that is listed twice, because its runs would count double."""
        if len(set(value)) != len(value):
            raise ValueError(f"seeds must be unique, got {value}")
        return value


class GridExtension(_Section):
    """Step added to the grid when the choice lands on its edge."""

    K: Literal[5] = 5
    rho: float = Field(default=0.05, gt=0)

    @field_validator("rho")
    @classmethod
    def _fixed_rho(cls, value: float) -> float:
        """Refuse another step for rho than the 0.05 of Ch3 3.5."""
        if value != 0.05:
            raise ValueError("exp2.grid_extension.rho is fixed at 0.05")
        return value


class Exp2Config(_Section):
    """Experiment 2: configuration of the adapted mechanism (Ch3 3.5)."""

    scenario: Literal["S2"] = "S2"
    exclude_if_rho_gt_K_over_47: Literal[True] = True
    participation_target: float = Field(default=0.10, gt=0, le=1)
    feasible_if: Literal["all_seeds", "mean_over_seeds"] = "all_seeds"
    participation_target_fallback: float = Field(default=0.05, gt=0, le=1)
    grid_extension: GridExtension = Field(default_factory=GridExtension)
    select_by: Literal["highest_mean_val_ba_among_feasible"] = "highest_mean_val_ba_among_feasible"
    K_grid: list[Annotated[int, Field(ge=1, le=N_CLIENTS)]] = Field(
        default_factory=lambda: [5, 10, 15], min_length=1
    )
    rho_grid: list[Annotated[float, Field(ge=0, lt=1)]] = Field(
        default_factory=lambda: [0.0, 0.05, 0.10, 0.15, 0.20], min_length=1
    )
    mechanisms: list[Literal["f3ast", "rbcs_f", "e3cs"]] = Field(
        default_factory=lambda: ["f3ast", "rbcs_f", "e3cs"], min_length=1
    )
    max_extensions: int = Field(default=1, ge=0)

    @field_validator("K_grid", "rho_grid", "mechanisms")
    @classmethod
    def _unique(cls, value: list[Any]) -> list[Any]:
        """Refuse a value that is listed twice, because its runs would share a folder."""
        if len(set(value)) != len(value):
            raise ValueError(f"the values of a grid must be unique, got {value}")
        return value

    @model_validator(mode="after")
    def _fallback_lower(self) -> Exp2Config:
        """Require the fallback target to be below the main participation target."""
        if self.participation_target_fallback >= self.participation_target:
            raise ValueError(
                "exp2.participation_target_fallback must be below exp2.participation_target"
            )
        return self


_SCENARIO_LABEL = re.compile(r"^(?P<name>[A-Za-z0-9_]+)(?:@(?P<value>[0-9.]+))?$")


def _not_the_baseline(value: str) -> str:
    """Refuse the baseline as the adapted mechanism, because it would be compared with itself."""
    if value == "baseline_fedavg":
        raise ValueError("exp3.adapted.mechanism is what the baseline is compared with")
    return value


class AdaptedConfig(_Section):
    """What Experiment 3 puts against the baseline. Null means what Experiment 2 chose."""

    mechanism: (
        Annotated[str, _registry_name(reg.MECHANISMS), AfterValidator(_not_the_baseline)] | None
    ) = None
    K: int | None = Field(default=None, ge=1, le=N_CLIENTS)
    rho: float | None = Field(default=None, ge=0, lt=1)


class Exp3Config(_Section):
    """Experiment 3: adapted mechanism versus baseline (Ch3 3.5)."""

    adapted: AdaptedConfig = Field(default_factory=AdaptedConfig)
    scenarios: list[str] = Field(
        default_factory=lambda: ["S0", "S1", "S2", "S3", "S4@0.1", "S4@0.3", "S4@0.5", "S4@0.7"],
        min_length=1,
    )

    @field_validator("scenarios")
    @classmethod
    def _labels(cls, value: list[str]) -> list[str]:
        """Check every scenario label: a known scenario, and ``@value`` only on S4."""
        for label in value:
            match = _SCENARIO_LABEL.match(label)
            if not match:
                raise ValueError(f"bad scenario label {label!r}; use 'S2' or 'S4@0.3'")
            reg.SCENARIOS.validate(match["name"])
            if match["value"] is not None and match["name"] != "S4":
                raise ValueError(f"only S4 takes an '@value' suffix, got {label!r}")
        return value


class MetricsConfig(_Section):
    """Metrics (Ch3 3.5.1 to 3.5.4, Eq 3.19 and 3.20)."""

    threshold_fraction: float = Field(default=0.9, gt=0, le=1)
    round_duration: Literal["min_D_max_selected_mean_over_T"] = "min_D_max_selected_mean_over_T"
    min_participation_reference: Literal["participation_target"] = "participation_target"
    eval_every: int = Field(default=1, ge=1)
    final_model: Literal["last_round"] = "last_round"
    station_ba_missing_classes: Literal["present_only"] = "present_only"
    lowest_station_share: float = Field(default=0.10, gt=0, le=1)


# The measures that a paired test can be about. ambagai.stats.measures says what each one is.
TestedMetric = Literal[
    "overall_test_ba",
    "overall_val_ba",
    "min_u",
    "low_tier_mean_ba",
    "time_to_tau",
    "mean_round_duration",
]


def _default_tests() -> dict[str, list[TestedMetric]]:
    """Return the measures that get a p value in each experiment (plan 10).

    With 10 seeds a family can have at most 25 tests, or none of them can be significant after
    Holm's correction. Experiment 3 has 8 scenarios, so it tests the two measures of the outperform
    rule, 8 x 2 = 16 tests, and shows its other measures with intervals only (Yash, Dec 31).
    Experiment 2 chooses a configuration by its mean and tests nothing. The list of Experiment 1 is
    an ``ASSUMPTION``.

    Returns:
        Experiment name to measures; a new dict on every call.
    """
    return {
        "exp1": ["overall_test_ba", "min_u", "low_tier_mean_ba"],
        "exp2": [],
        "exp3": ["overall_test_ba", "min_u"],
    }


class StatsConfig(_Section):
    """Statistics (Ch3 3.5.5).

    ``ci``, ``holm_family`` and ``tested`` say how finished runs are compared and change no run, so
    changing them gives no run another id. One family per experiment is Ch3 3.5.5; ``per_metric``
    departs from it.
    """

    alpha: float = Field(default=0.05, gt=0, lt=1)
    ci: Literal["t_interval_95", "bootstrap_95"] = "t_interval_95"
    test: Literal["wilcoxon_signed_rank"] = "wilcoxon_signed_rank"
    correction: Literal["holm"] = "holm"
    holm_family: Literal["per_experiment", "per_metric"] = "per_experiment"
    tested: dict[str, list[TestedMetric]] = Field(default_factory=_default_tests)
    outperform_rule: Literal["higher_min_participation_and_not_lower_ba"] = (
        "higher_min_participation_and_not_lower_ba"
    )


def _default_variants() -> dict[str, dict[str, Any]]:
    """Return the sensitivity variants of Ch3 3.5.5 and the two noise variants.

    Returns:
        Variant name to the config keys it changes; a new dict on every call.
    """
    return {
        "surge13": {"labels.upper_ratio": 1.3},
        "surge20": {"labels.upper_ratio": 2.0},
        "random_tiers": {"tiers.assignment": "random"},
        "deadline_short": {"timing.deadline_scale": 0.5},
        "deadline_long": {"timing.deadline_scale": 1.5},
        # ASSUMPTION: the two noise levels (plan 15, "Noise between rounds").
        "round_noise_low": {"timing.per_round_jitter": 0.2, "timing.timeout_reachable": True},
        "round_noise_high": {"timing.per_round_jitter": 0.5, "timing.timeout_reachable": True},
    }


class SensitivityConfig(_Section):
    """Sensitivity variants (Ch3 3.5.5): variant name -> {dotted config key: value}.

    Each variant has a matching ``configs/experiments/sensitivity_<name>.yaml`` that applies the
    same overrides on top of ``exp3``; a test keeps the two in agreement.
    """

    variants: dict[str, dict[str, Any]] = Field(default_factory=_default_variants)


# ------------------------------------------------------------------------------- validation checks
class ValidationConfig(_Section):
    """Limits of validation checks 1, 2 and 4 (Ch3 3.5.5).

    Every value is an ``ASSUMPTION`` (plan 15). They decide how a check judges finished numbers and
    change no run, so this section is not part of the config hash.
    """

    check1_ba_tolerance: float = Field(
        default=0.05, gt=0, lt=1, description="largest accepted gap in final validation BA"
    )
    check1_judged: Literal["equal_passes", "equal_steps"] = Field(
        default="equal_steps",
        description="which of the two comparisons decides; both are always reported",
    )
    check2_rounds: int = Field(
        default=10_000, ge=1_000, description="independent rounds drawn per scenario"
    )
    check2_station_limit: float = Field(
        default=3.9, gt=0, description="standard errors a station's observed share may be off"
    )
    check2_tier_limit: float = Field(
        default=0.01, gt=0, lt=1, description="how far a tier's observed share may be off"
    )
    check2_outage_tolerance: float = Field(
        default=0.10, gt=0, lt=1, description="how far a tier's mean outage may be off, of L"
    )
    check2_spread_tolerance: float = Field(
        default=0.05,
        gt=0,
        lt=1,
        description="how far the spread of the number online may be off, of its expected spread",
    )
    check4_toy_tolerance: float = Field(
        default=0.02, gt=0, lt=1, description="how far F3AST's example may end from the paper's"
    )
    check4_rate_tolerance: float = Field(
        default=0.01, gt=0, lt=1, description="how far F3AST's rate may be from the real share"
    )
    check4_share_tolerance: float = Field(
        default=0.01, gt=0, lt=1, description="how far RBCS-F may stay below its promised share"
    )
    check4_queue_growth: float = Field(
        default=0.05, gt=0, lt=1, description="how much RBCS-F's queues may still grow at the end"
    )
    check4_standard_errors: float = Field(
        default=3.9, gt=0, description="standard errors E3CS may draw a station below its minimum"
    )
    check4_success_tolerance: float = Field(
        default=0.02, gt=0, lt=1, description="how far E3CS's successes may be from the paper's"
    )


# --------------------------------------------------------------------------- engine and log
class EngineConfig(_Section):
    """Round-loop engine (Ch3 3.4.8)."""

    name: Annotated[str, _registry_name(reg.ENGINES)] = "flower"
    workers: int | None = Field(default=None, ge=1, description="null = cpu_count - 1")
    deterministic: bool = True


class LogConfig(_Section):
    """Run output."""

    dir: str = "runs/"
    round_level: Literal["full", "summary"] = "full"
    save_final_model: bool = True
    level: Literal["DEBUG", "INFO", "WARNING"] = Field(
        default="INFO", description="the lowest level kept in log.txt and events.jsonl"
    )
    save_every: int = Field(
        default=10, ge=0, description="rounds between two saved points of a run; 0 saves none"
    )


# ----------------------------------------------------------------------------------- root
class ResolvedConfig(_Section):
    """The complete configuration. Constructing it derives and cross-checks values."""

    data: DataConfig = Field(default_factory=DataConfig)
    labels: LabelsConfig = Field(default_factory=LabelsConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    splits: SplitsConfig = Field(default_factory=SplitsConfig)
    tiers: TiersConfig = Field(default_factory=TiersConfig)
    availability: AvailabilityConfig = Field(default_factory=AvailabilityConfig)
    timing: TimingConfig = Field(default_factory=TimingConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    fl: FLConfig = Field(default_factory=FLConfig)
    selection: SelectionConfig = Field(default_factory=SelectionConfig)
    exp: ExpConfig = Field(default_factory=ExpConfig)
    exp2: Exp2Config = Field(default_factory=Exp2Config)
    exp3: Exp3Config = Field(default_factory=Exp3Config)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    stats: StatsConfig = Field(default_factory=StatsConfig)
    sensitivity: SensitivityConfig = Field(default_factory=SensitivityConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    engine: EngineConfig = Field(default_factory=EngineConfig)
    log: LogConfig = Field(default_factory=LogConfig)

    @model_validator(mode="after")
    def _derive_and_cross_check(self) -> ResolvedConfig:
        """Fill the derived values and check the keys that depend on another section.

        Fills F3AST's beta and r0, the minimum shares of RBCS-F and E3CS and the number of
        historical levels. Then checks that each S4
        label in ``exp3.scenarios`` is one of the sweep's values and that every sensitivity variant
        changes a key that exists.

        Returns:
            This config, completed.

        Raises:
            ValueError: when a derived value was set by hand to something else, or a check fails.
        """
        _derive(self.selection.f3ast, "beta", 1 / self.fl.T, "selection.f3ast.beta", "1 / fl.T")
        _derive(
            self.selection.f3ast,
            "r0",
            self.fl.K / N_CLIENTS,
            "selection.f3ast.r0",
            f"fl.K / {N_CLIENTS}",
        )
        _fill_from_papers(self.selection, self.fl.K / N_CLIENTS)
        if self.features.historical_levels_months is None:
            self.features.historical_levels_months = self.features.input_window
        low_values = set(self.availability.S4_low_tier_values)
        for label in self.exp3.scenarios:
            _, _, value = label.partition("@")
            if value and float(value) not in low_values:
                raise ValueError(
                    f"exp3.scenarios entry {label!r} is not in "
                    f"availability.S4_low_tier_values {sorted(low_values)}"
                )
        for name, overrides in self.sensitivity.variants.items():
            for path in overrides:
                if not field_path_exists(path):
                    raise ValueError(
                        f"sensitivity.variants.{name} overrides unknown config key {path!r}"
                    )
        return self

    # -- derived accessors ---------------------------------------------------------------
    @property
    def effective_rho(self) -> float:
        """Floor rho actually in force: the baseline never gets a floor, so 0.0 for it."""
        return _rho_in_force(self.selection.mechanism, self.selection.floor.rho)

    def with_model_size(self, n_parameters: int) -> ResolvedConfig:
        """Return a copy with ``timing.model_size = n_parameters * 4`` bytes (derived)."""
        data = self.model_dump()
        data["timing"]["model_size"] = model_size_bytes(n_parameters)
        return ResolvedConfig.model_validate(data)

    # -- serialization and identity ------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-compatible dict (tuples as lists, int keys as strings)."""
        return self.model_dump(mode="json")

    def canonical_json(self) -> str:
        """Canonical JSON, see :func:`canonical_settings`."""
        return canonical_settings(self.to_dict())

    def config_hash(self) -> str:
        """SHA-256 hex digest of :meth:`canonical_json`; equal for equivalent configs."""
        return settings_hash(self.to_dict())

    def condition_id(self, hash_length: int = 8) -> str:
        """Short readable name plus hash: ``<mechanism>_<scenario>_K<K>[_rho<rho>]_<hash>``."""
        parts = [self.selection.mechanism, self.availability.scenario, f"K{self.fl.K}"]
        if self.selection.mechanism != "baseline_fedavg":
            parts.append(f"rho{self.effective_rho:g}")
        parts.append(self.config_hash()[:hash_length])
        return "_".join(parts)

    def to_yaml(self) -> str:
        """Deterministic YAML of the resolved config (field order, no key sorting)."""
        return yaml.safe_dump(self.to_dict(), sort_keys=False, default_flow_style=None)


def _rho_in_force(mechanism: str, rho: float) -> float:
    """Return the floor a mechanism works with: none for the baseline, whatever is configured."""
    return 0.0 if mechanism == "baseline_fedavg" else rho


# What stands for these two parts of ``exp`` in every id, whatever a config has there. Never change
# it, not even when the defaults change: every id would change with it.
_PLAN_IN_IDS = {
    "tuning_grid": {
        "local_epochs": [1, 2, 5],
        "lr": [0.1, 0.01, 0.001],
        "mlp_hidden": [[32, 16], [64, 32], [128, 64]],
        "lstm_hidden": [16, 32, 64],
        "input_window": [3, 6],
    },
    "pilot_rule": {
        "averaged_rounds": 10,
        "rounds_apart": 15,
        "min_rise": 0.005,
        "rounds_to_try": [150, 200, 300],
    },
}


# What stands for RBCS-F's and E3CS's settings in the id of a run that uses another mechanism: what
# these sections held when the first runs were made. Never change it either.
_UNUSED_MECHANISMS_IN_IDS = {
    "rbcs_f": {"target_rate": None, "tradeoff": None, "bandit": {}},
    "e3cs": {"min_prob": None, "lr": None, "sees_availability": False},
}


# The same for the parts of ``exp2`` that say which runs there are and how one of them is chosen.
_CHOICE_IN_IDS = {
    "K_grid": [5, 10, 15],
    "rho_grid": [0.0, 0.05, 0.10, 0.15, 0.20],
    "feasible_if": "all_seeds",
    "participation_target_fallback": 0.05,
}


# The same for ``exp.seeds``.
_SEEDS_IN_IDS = list(range(10))
# ``timing.median_bandwidth`` in every run of the tuning (configs/experiments/tuning.yaml). It is
# the placeholder that every experiment refuses, so it tells the two apart in a run's settings.
_BANDWIDTH_OF_THE_TUNING = 1.0


def _seeds_in_id(exp: Mapping[str, Any], median_bandwidth: float) -> list[int]:
    """Return the list of seeds that counts in a run's id.

    Args:
        exp: the ``exp`` section.
        median_bandwidth: ``timing.median_bandwidth``.

    Returns:
        The tuning's own three seeds for a run of the tuning, whose 324 finished runs have them in
        their ids; 0 to 9 for every other run, whatever its list is.
    """
    is_tuning = median_bandwidth == _BANDWIDTH_OF_THE_TUNING and exp["seeds"] == exp["tuning_seeds"]
    return exp["seeds"] if is_tuning else _SEEDS_IN_IDS


# And for ``exp3``: which scenarios are compared, and what with. A run has its own scenario,
# mechanism, K and rho in its other settings.
_EXP3_IN_IDS = {"scenarios": ["S0", "S1", "S2", "S3", "S4@0.1", "S4@0.3", "S4@0.5", "S4@0.7"]}


def canonical_settings(settings: Mapping[str, Any]) -> str:
    """Write a config as canonical JSON: sorted keys, no whitespace, baseline rho set to 0.

    It works on the plain values and not on a :class:`ResolvedConfig`, so the settings of an older
    run can still be checked after the schema got new keys.

    Six keys and one section do not count, because they say nothing new about the condition.
    ``timing.model_size`` follows from the model and the features, which are in the config, so
    a run has one hash before and after its model is built. ``engine.workers`` changes how
    long a run takes and none of its results, so a condition has one hash on every computer.
    ``log.level`` changes how much a run tells about itself, ``log.save_every`` how many rounds of a
    stopped run are done again, ``validation`` how a check judges finished runs, and
    ``stats.holm_family`` and ``stats.tested`` how finished runs are compared. Those five are
    left out instead of emptied, so that ids from before they existed stay the same.

    ``stats.ci`` is also about finished runs. It was in the ids before that was noticed, so it
    always counts with its default value.

    ``exp.tuning_grid`` and ``exp.pilot_rule`` say which runs there are, and what a single run does
    is in its other settings. They always count with the values they had when the tuning ran
    (:data:`_PLAN_IN_IDS`), so one more model size or a longer list of T repeats no finished run.
    The same holds for ``exp.seeds``: the seed of a run is in the name of its folder, so an eleventh
    seed repeats none of the first ten, and a trial with a few seeds is a part of the full set. The
    tuning alone keeps its own list, because its 324 finished runs have it (:func:`_seeds_in_id`).

    The grid of Experiment 2 and the rule that chooses from it (:data:`_CHOICE_IN_IDS`) count with
    fixed values for the same reason. ``exp2.mechanisms`` and ``exp2.max_extensions`` came after the
    first runs, so they are left out. ``exp2.participation_target`` does count, because every run
    reports how many of its stations are below it.

    ``exp3`` says which runs there are too (:data:`_EXP3_IN_IDS`), so runs of Experiment 3 with two
    scenarios count in the full set.

    The settings of RBCS-F and E3CS count only in runs that use them
    (:data:`_UNUSED_MECHANISMS_IN_IDS`).

    Args:
        settings: a complete config as nested dicts, from ``to_dict()`` or a run's
            ``config.resolved.yaml``.

    Returns:
        The JSON text.
    """
    payload = json.loads(json.dumps(settings))
    floor, mechanism = payload["selection"]["floor"], payload["selection"]["mechanism"]
    floor["rho"] = _rho_in_force(mechanism, floor["rho"])
    for name, unused in _UNUSED_MECHANISMS_IN_IDS.items():
        if mechanism != name:
            payload["selection"][name] = unused
    payload["timing"]["model_size"] = None
    payload["engine"]["workers"] = None
    payload["log"].pop("level", None)
    payload["log"].pop("save_every", None)
    payload.pop("validation", None)
    if "exp2" in payload:
        payload["exp2"] |= _CHOICE_IN_IDS
        payload["exp2"].pop("mechanisms", None)
        payload["exp2"].pop("max_extensions", None)
    for key in ("holm_family", "tested"):
        payload.get("stats", {}).pop(key, None)
    if "ci" in payload.get("stats", {}):
        payload["stats"]["ci"] = "t_interval_95"
    # A run from before the pilot rule existed also had another grid, and keeps its id.
    if "pilot_rule" in payload.get("exp", {}):
        payload["exp"] |= _PLAN_IN_IDS
        payload["exp"]["seeds"] = _seeds_in_id(
            payload["exp"], payload["timing"]["median_bandwidth"]
        )
    # The same for a run from before ``exp3.adapted`` with a list of scenarios of its own.
    if "adapted" in payload.get("exp3", {}):
        payload["exp3"] = _EXP3_IN_IDS
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def settings_hash(settings: Mapping[str, Any]) -> str:
    """Return the config hash of a complete config that is given as nested dicts.

    Args:
        settings: see :func:`canonical_settings`.

    Returns:
        The SHA-256 hex digest.
    """
    return hashlib.sha256(canonical_settings(settings).encode("utf-8")).hexdigest()


def _derive(section: BaseModel, field: str, expected: float, path: str, formula: str) -> None:
    """Fill a derived field, or reject a hand-set value that disagrees with its formula."""
    current = getattr(section, field)
    if current is None:
        setattr(section, field, expected)
    elif not math.isclose(current, expected, rel_tol=1e-9, abs_tol=0.0):
        raise ValueError(
            f"{path} is derived ({formula} = {expected!r}) and must not be set by hand; "
            f"got {current!r}. Remove it or set it to null."
        )


# The papers state their minimum for clients that are selected 8 of 40 (2021) or 20 of 100 (2022) at
# a time. As a part of an equal share: 0.15 / (8 / 40) = 0.75 and 0.10 / (20 / 100) = 0.5.
_RBCSF_PART_OF_EQUAL_SHARE = 0.75
_E3CS_PART_OF_EQUAL_SHARE = 0.5


def _fill_from_papers(selection: SelectionConfig, equal_share: float) -> None:
    """Fill the minimum shares of RBCS-F and E3CS that were left null, and check E3CS's.

    With K = 10 of 47 stations an equal share is 0.213, so RBCS-F's target rate is
    0.75 x 0.213 = 0.160 and E3CS's minimum chance is 0.5 x 0.213 = 0.106.

    Args:
        selection: the ``selection`` section; changed in place.
        equal_share: K / 47, how often each station would be selected if all were equal.

    Raises:
        ValueError: when E3CS's minimum chance is above an equal share. The 47 minimums would then
            add up to more than K places.
    """
    if selection.rbcs_f.target_rate is None:
        selection.rbcs_f.target_rate = _RBCSF_PART_OF_EQUAL_SHARE * equal_share
    if selection.e3cs.min_prob is None:
        selection.e3cs.min_prob = _E3CS_PART_OF_EQUAL_SHARE * equal_share
    if selection.e3cs.min_prob > equal_share:
        raise ValueError(
            f"selection.e3cs.min_prob = {selection.e3cs.min_prob:g} is above fl.K / {N_CLIENTS} = "
            f"{equal_share:g}; {N_CLIENTS} stations cannot all have that chance"
        )


def field_path_exists(path: str) -> bool:
    """True when the dotted ``path`` names a key of the schema (free-form dicts accept any tail)."""
    return find_field_problem(path) is None


def find_field_problem(path: str) -> str | None:
    """Return a message explaining why a dotted key is not in the schema, or None if it is."""
    model: type[BaseModel] = ResolvedConfig
    parts = path.split(".")
    for index, part in enumerate(parts):
        if part not in model.model_fields:
            where = ".".join(parts[:index]) or "<top level>"
            return (
                f"unknown config key {path!r}: {part!r} is not a key of {where}; "
                f"valid keys there: {', '.join(model.model_fields)}"
            )
        nested = _model_of(model.model_fields[part].annotation)
        if nested is None:
            return None  # leaf or free-form container: the rest is checked by validation
        model = nested
    return None


def _model_of(annotation: Any) -> type[BaseModel] | None:
    """The BaseModel subclass inside an annotation (unwrapping ``X | None``), else None."""
    candidates = getattr(annotation, "__args__", None) or (annotation,)
    for candidate in candidates:
        if isinstance(candidate, type) and issubclass(candidate, BaseModel):
            return candidate
    return None
