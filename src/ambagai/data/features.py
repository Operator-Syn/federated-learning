"""Build model input features and apply the configured scaling (plan chapter 05, stage 6).

For target month t of station s and medicine m only months t - 1 and earlier are read, so the
target month never leaks into its own inputs (``features.exclude_current_month`` must be true).
Registered (P) and allocation (A) features are both always present, whichever series sets the
label. The gap is G = P - A, so P = 40 and A = 30 give G = 40 - 30 = 10.

Flat view (MLP), one row per target, built from these columns (each switched by config):

* ``p_lag1``: P(t - 1); ``p_mean3`` and ``p_mean6``: mean of the available P over t - 3..t - 1
  and t - 6..t - 1; ``p_med12pos``: median of positive P over t - 12..t - 1; ``p_std12``:
  standard deviation of P over t - 12..t - 1 (population form, ``ddof = 0``);
* ``a_lag1``: A(t - 1); ``g_lag1``: G(t - 1);
* ``zero_alloc_lag{k}``, ``oos_lag{k}``, ``not_supplied_lag{k}``: 1 when, in month t - k,
  allocation was 0, the distributed cell read "Out of Stock", or the label series was 0;
* ``level_lag{k}_{below_usual,usual,surge,no_level}``: one-hot of y(t - k);
* ``month_01..12`` (or ``month_sin``/``month_cos``), ``med_*`` (31) and ``grp_*`` (5) one-hots;
* ``missing_<field>``: 1 when a lagged numeric field had no value (blank cell, no record, or a
  month before January 2024); the field itself is then 0.

Sequence view (LSTM): for k = W..1 (oldest first) one step holding P, A, G, their missing
indicators, the three flags and the level one-hot of month t - k, plus a static block (calendar
month of t, medicine and group one-hots) that the model concatenates after the LSTM.

Scaling is a registry option (``features.scaling``). ``log1p`` maps a count c to log(1 + c) and a
gap g to sign(g) * log(1 + |g|), so a count of 9 becomes log(10), about 2.30, and a gap of -9
becomes about -2.30; it uses no statistics at all. ``client_zscore`` subtracts each station's own
training mean and divides by its own training standard deviation; ``global_zscore`` does the same
with statistics pooled over all stations' training rows and is flagged as such in the manifest.

The leakage guarantee (no input of target month t reads month t or later) holds for every
scaling, but only ``log1p`` is free of fitted statistics. The two z-score options fit a mean and a
standard deviation on the training rows, so changing one month's value moves those statistics
and, with them, the scaled features of earlier targets too: every target at that station under
``client_zscore``, every target anywhere under ``global_zscore``. The leakage tests therefore use
``log1p``.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ambagai.config import registry as reg
from ambagai.config.schema import FeaturesConfig
from ambagai.data.labels import CLASS_NAMES

LEVEL_CATEGORIES = (*CLASS_NAMES, "no_level")
KEY_COLUMNS = ["row_id", "station_id", "medicine", "group", "period", "year", "month", "split", "y"]
SEQ_STEP_FIELDS = (
    "p",
    "a",
    "g",
    "missing_p",
    "missing_a",
    "missing_g",
    "zero_alloc",
    "oos",
    "not_supplied",
    *(f"level_{name}" for name in LEVEL_CATEGORIES),
)

# Step fields that hold counts or gaps, so they are scaled and get a missing indicator; the
# flags and level one-hots are already 0/1 and pass through unscaled.
_SEQ_COUNT_FIELDS = ("p", "a")
_SEQ_GAP_FIELDS = ("g",)
# How many past months the median and standard deviation of P look back over (plan 05 section 5).
_YEAR_MONTHS = 12

_Columns = dict[str, np.ndarray]


def slug(text: str) -> str:
    """Lower-case column-safe name: "Losartan + HCTZ 50 12.5mg" -> "losartan_hctz_50_12_5mg"."""
    return re.sub(r"[^0-9a-z]+", "_", text.casefold()).strip("_")


@dataclass
class ScalingInfo:
    """What a scaling did, for the manifest and the run log.

    Attributes:
        name: registry name of the scaling (``log1p``, ``client_zscore`` or ``global_zscore``).
        uses_pooled_statistics: true when statistics were pooled across stations, which goes
            against the federated setting and is flagged in the manifest.
        statistics: per-column record of what was fitted (empty for ``log1p``).
    """

    name: str
    uses_pooled_statistics: bool
    statistics: dict[str, object] = field(default_factory=dict)


ScaleResult = tuple[pd.DataFrame, ScalingInfo]


# ---------------------------------------------------------------------------------- scalings
def _signed_log1p(values: pd.Series) -> pd.Series:
    """Signed log of a gap series, keeping the sign of each value.

    The transform is

        f(g) = sign(g) * log(1 + |g|)

    so g = 9 gives log(10), about 2.30, g = -9 gives about -2.30, and g = 0 stays 0. NaN stays
    NaN so the missing indicator can still see it.

    Args:
        values: gap values (may be negative or NaN).

    Returns:
        The transformed values as float64 with the same index.
    """
    array = values.to_numpy(dtype="float64")
    return pd.Series(np.sign(array) * np.log1p(np.abs(array)), index=values.index)


def log1p_scaling(
    frame: pd.DataFrame, counts: Sequence[str], gaps: Sequence[str], fit_mask: pd.Series
) -> ScaleResult:
    """Log-scale counts and gaps without fitting any statistics (registry ``log1p``).

    Counts use

        f(c) = log(1 + c)

    so c = 9 gives log(10), about 2.30. Negative counts are clipped to 0 first. Gaps use the
    signed form from :func:`_signed_log1p`.

    Args:
        frame: feature columns (NaN where a value is missing).
        counts: columns that hold counts (P, A and their window statistics).
        gaps: columns that hold the signed gap G = P - A.
        fit_mask: training rows; unused here because nothing is fitted, kept so every scaling
            has the same signature.

    Returns:
        A scaled copy of ``frame`` and its :class:`ScalingInfo`.
    """
    out = frame.copy()
    for column in counts:
        out[column] = np.log1p(out[column].clip(lower=0))
    for column in gaps:
        out[column] = _signed_log1p(out[column])
    return out, ScalingInfo("log1p", uses_pooled_statistics=False)


def _zscore(values: pd.Series, mean: float, std: float) -> pd.Series:
    """Standardise ``values`` with one mean and one standard deviation.

    The transform is

        z = (v - mean) / std

    so with mean = 10 and std = 4 a value of 18 becomes (18 - 10) / 4 = 2. A mean that is not
    finite (no training rows) is replaced by 0, and a std that is not finite or not positive
    (fewer than two rows, or a constant column) by 1, so the column is only shifted.

    Args:
        values: column to standardise.
        mean: training mean of the column.
        std: training standard deviation of the column (sample form, ``ddof = 1``).

    Returns:
        The standardised values.
    """
    scale = std if np.isfinite(std) and std > 0 else 1.0
    center = mean if np.isfinite(mean) else 0.0
    return (values - center) / scale


def client_zscore_scaling(
    frame: pd.DataFrame, counts: Sequence[str], gaps: Sequence[str], fit_mask: pd.Series
) -> ScaleResult:
    """Per-station z-score with that station's own training-row mean and standard deviation.

    Each row of station s is mapped to

        z = (v - mean_s) / std_s

    with mean_s and std_s taken over station s's training rows only, so nothing is pooled
    across stations. With mean_s = 10 and std_s = 4 a value of 18 becomes (18 - 10) / 4 = 2.
    A station with no training mean gets 0, and one whose std is missing or 0 gets 1.

    Args:
        frame: feature columns plus a ``station_id`` column.
        counts: count columns to scale.
        gaps: gap columns to scale (treated the same as counts here).
        fit_mask: rows whose values fit the statistics (the training split).

    Returns:
        A scaled copy of ``frame`` and its :class:`ScalingInfo`.
    """
    out = frame.copy()
    stats: dict[str, object] = {}
    stations = frame["station_id"]
    for column in (*counts, *gaps):
        # statistics per station from its training rows, then spread back to all its rows
        fit = frame.loc[fit_mask].groupby("station_id")[column]
        mean = stations.map(fit.mean()).astype("float64").fillna(0.0)
        std = stations.map(fit.std()).astype("float64")
        std = std.where(std > 0, 1.0).fillna(1.0)
        out[column] = (frame[column] - mean) / std
        stats[column] = "per station"
    return out, ScalingInfo("client_zscore", uses_pooled_statistics=False, statistics=stats)


def global_zscore_scaling(
    frame: pd.DataFrame, counts: Sequence[str], gaps: Sequence[str], fit_mask: pd.Series
) -> ScaleResult:
    """Z-score with statistics pooled over every station's training rows (flagged in logs).

    Every row is mapped with :func:`_zscore` using one mean and one standard deviation per
    column, taken over the training rows of all stations together. This pools data across
    clients, so the result is marked ``uses_pooled_statistics``.

    Args:
        frame: feature columns.
        counts: count columns to scale.
        gaps: gap columns to scale (treated the same as counts here).
        fit_mask: rows whose values fit the statistics (the training split).

    Returns:
        A scaled copy of ``frame`` and its :class:`ScalingInfo` with the fitted mean and std of
        every column.
    """
    out = frame.copy()
    stats: dict[str, object] = {}
    for column in (*counts, *gaps):
        mean = float(frame.loc[fit_mask, column].mean())
        std = float(frame.loc[fit_mask, column].std())
        out[column] = _zscore(frame[column], mean, std)
        stats[column] = {"mean": mean, "std": std}
    return out, ScalingInfo("global_zscore", uses_pooled_statistics=True, statistics=stats)


@dataclass
class FeatureSet:
    """Output of :func:`build_features`.

    Attributes:
        flat: ``KEY_COLUMNS`` then ``flat_features``, one row per target.
        flat_features: names of the flat model inputs, in column order.
        sequence: array of shape (n_targets, W, len(SEQ_STEP_FIELDS)), steps oldest first, in
            the row order of ``flat``.
        static: array of shape (n_targets, len(static_features)).
        static_features: names of the static inputs (calendar, medicine, group).
        scaling: what the configured scaling did.
    """

    flat: pd.DataFrame  # KEY_COLUMNS + flat feature columns, one row per target
    flat_features: list[str]
    sequence: np.ndarray  # (n_targets, W, len(SEQ_STEP_FIELDS)), row order of ``flat``
    static: np.ndarray  # (n_targets, len(static_features))
    static_features: list[str]
    scaling: ScalingInfo


# ------------------------------------------------------------------------- wide month arrays
def _wide(frame: pd.DataFrame, column: str, months: list[str]) -> np.ndarray:
    """Pivot one column to a (pair, month) array.

    Rows are (medicine, station) pairs sorted by medicine then station (the pivot sorts its
    index), and columns follow ``months``; a month with no record is NaN.

    Args:
        frame: long frame with ``medicine``, ``station_id``, ``period`` and ``column``.
        column: the value column to pivot.
        months: every month of the window in order.

    Returns:
        A float64 array of shape (n_pairs, len(months)).
    """
    wide = frame.pivot(index=["medicine", "station_id"], columns="period", values=column)
    return wide.reindex(columns=months).to_numpy(dtype="float64")


@dataclass(frozen=True)
class _History:
    """Every source series as a (pair, month) array, in the row and column order of :func:`_wide`.

    Attributes:
        p: registered count P.
        a: allocation A.
        g: gap G = P - A (NaN when either side is missing).
        oos: out-of-stock marker, 0 where blank.
        x: the label series (0 means not supplied).
        y: level code as float, NaN where the month has no level.
    """

    p: np.ndarray
    a: np.ndarray
    g: np.ndarray
    oos: np.ndarray
    x: np.ndarray
    y: np.ndarray


def _history(labelled: pd.DataFrame, months: list[str]) -> _History:
    """Pivot the labelled window into the arrays every feature is read from.

    Args:
        labelled: the labelled window (see :func:`build_features`).
        months: every month of the window in order.

    Returns:
        The wide arrays of P, A, G, the out-of-stock marker, x and y.
    """
    p = _wide(labelled, "registered", months)
    a = _wide(labelled, "allocation", months)
    # y is a nullable integer; as float its missing levels become NaN for the no_level one-hot
    y_float = labelled.assign(y_float=labelled["y"].astype("float64"))
    return _History(
        p=p,
        a=a,
        g=p - a,
        oos=np.nan_to_num(_wide(labelled, "out_of_stock", months), nan=0.0),
        x=_wide(labelled, "x", months),
        y=_wide(y_float, "y_float", months),
    )


def _lagged(array: np.ndarray, lag: int) -> np.ndarray:
    """Shift every row ``lag`` months later: ``out[:, t] = array[:, t - lag]``.

    Months where t - lag < 0 (before the window starts) are NaN, so with lag = 2 the first two
    columns are NaN and column 5 holds the value of column 3.

    Args:
        array: (pair, month) array.
        lag: number of months to look back (1 or more).

    Returns:
        The shifted array, same shape.
    """
    out = np.full_like(array, np.nan)
    if lag < array.shape[1]:
        out[:, lag:] = array[:, : array.shape[1] - lag]
    return out


def _stack_lags(array: np.ndarray, lags: range) -> np.ndarray:
    """Stack the lagged copies of ``array`` on a new last axis, one slice per lag.

    Args:
        array: (pair, month) array.
        lags: the lags to stack, for example ``range(1, 4)`` for t - 1..t - 3.

    Returns:
        An array of shape (pair, month, len(lags)).
    """
    return np.stack([_lagged(array, k) for k in lags], axis=-1)


def _nan_reduce(func: Callable[..., np.ndarray], stacked: np.ndarray) -> np.ndarray:
    """Reduce the last axis with a NaN-aware numpy function, silencing all-NaN warnings.

    A slice with no values at all gives NaN (numpy warns about it, which is expected here);
    that NaN later becomes a 0 plus a missing indicator.

    Args:
        func: ``np.nanmean``, ``np.nanmedian`` or ``np.nanstd``.
        stacked: array from :func:`_stack_lags`.

    Returns:
        The reduced (pair, month) array.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return func(stacked, axis=-1)


def _positive_only(array: np.ndarray) -> np.ndarray:
    """Replace every value that is not positive with NaN, so a NaN-aware reduction skips it.

    Args:
        array: (pair, month) array.

    Returns:
        A copy with zeros, negatives and NaN all set to NaN.
    """
    return np.where(array > 0, array, np.nan)


@dataclass(frozen=True)
class _Targets:
    """Where each target row sits in the (pair, month) arrays.

    Attributes:
        pair: row index into the wide arrays, one per target.
        month: column index of the target month t, one per target.
    """

    pair: np.ndarray
    month: np.ndarray

    def pick(self, array: np.ndarray) -> np.ndarray:
        """Read ``array`` at each target's (pair, month t).

        Args:
            array: (pair, month) array.

        Returns:
            One value per target.
        """
        return array[self.pair, self.month]

    def at(self, array: np.ndarray, lag: int) -> np.ndarray:
        """Read ``array`` at month t - ``lag`` for each target (NaN before the window).

        Args:
            array: (pair, month) array.
            lag: months to look back.

        Returns:
            One value per target.
        """
        return self.pick(_lagged(array, lag))

    def window_reduce(
        self, func: Callable[..., np.ndarray], array: np.ndarray, months: int
    ) -> np.ndarray:
        """Reduce months t - ``months``..t - 1 of ``array`` for each target.

        With months = 3 this reads t - 1, t - 2 and t - 3, so P values 4, NaN and 8 give a
        NaN-aware mean of (4 + 8) / 2 = 6.

        Args:
            func: NaN-aware numpy reduction (see :func:`_nan_reduce`).
            array: (pair, month) array.
            months: how many past months the window covers.

        Returns:
            One value per target (NaN when the window holds no value).
        """
        return self.pick(_nan_reduce(func, _stack_lags(array, range(1, months + 1))))


def _target_positions(labelled: pd.DataFrame, rows: pd.DataFrame, months: list[str]) -> _Targets:
    """Map each target row to its pair row and month column in the wide arrays.

    Pairs are numbered in (medicine, station) sort order, which is the row order
    :func:`_wide` produces, so the indices line up with every array of :class:`_History`.

    Args:
        labelled: the whole labelled window (defines the pairs).
        rows: the target rows.
        months: every month of the window in order.

    Returns:
        The target positions.
    """
    pairs = labelled[["medicine", "station_id"]].drop_duplicates()
    pairs = pairs.sort_values(["medicine", "station_id"]).reset_index(drop=True)
    pair_index = {tuple(row): i for i, row in enumerate(pairs.itertuples(index=False))}
    month_index = {month: i for i, month in enumerate(months)}
    # both columns come from the same frame, so they always have the same length
    row_pairs = zip(rows["medicine"], rows["station_id"], strict=True)
    pair = np.array([pair_index[(m, s)] for m, s in row_pairs])
    month = np.array([month_index[period] for period in rows["period"]])
    return _Targets(pair=pair, month=month)


# ------------------------------------------------------------------- per-month 0/1 features
def _as_flag(hit: np.ndarray) -> np.ndarray:
    """Turn a boolean array into 0.0/1.0 floats."""
    return hit.astype("float64")


def _zero_allocation(allocation: np.ndarray) -> np.ndarray:
    """1 where allocation was exactly 0 (a missing month gives 0, not 1)."""
    return _as_flag(allocation == 0)


def _out_of_stock(marker: np.ndarray) -> np.ndarray:
    """1 where the out-of-stock marker is set (blank or missing counts as not out of stock)."""
    return _as_flag(np.nan_to_num(marker) > 0)


def _not_supplied(label_series: np.ndarray) -> np.ndarray:
    """1 where the label series x was 0, so the medicine was not supplied that month."""
    return _as_flag(label_series == 0)


def _level_one_hot(past_y: np.ndarray, prefix: str) -> _Columns:
    """One-hot of a past level, with a fourth ``no_level`` category for NaN.

    Level code i matches the i-th name of ``LEVEL_CATEGORIES``, so code 1 sets
    ``<prefix>usual``; a NaN level (unlabelled or before the window) sets ``<prefix>no_level``.

    Args:
        past_y: level code per target as float, NaN where there is no level.
        prefix: column name prefix, for example ``level_lag2_`` or ``seq2_level_``.

    Returns:
        One 0/1 column per level category, in ``LEVEL_CATEGORIES`` order.
    """
    cols: _Columns = {}
    for code, name in enumerate(LEVEL_CATEGORIES):
        hit = np.isnan(past_y) if name == "no_level" else past_y == code
        cols[f"{prefix}{name}"] = _as_flag(hit)
    return cols


# --------------------------------------------------------------------------- flat features
def _registered_columns(p: np.ndarray, targets: _Targets, config: FeaturesConfig) -> _Columns:
    """Lagged registered-count features ``p_lag1``, ``p_mean{w}``, ``p_med12pos``, ``p_std12``.

    The standard deviation is the population form (``ddof = 0``):

        std = sqrt(sum((P_i - mean)^2) / n)

    so P values 2 and 6 have mean 4 and std sqrt(((2 - 4)^2 + (6 - 4)^2) / 2) = sqrt(4) = 2.

    Args:
        p: wide registered counts.
        targets: target positions.
        config: the ``features`` section (which of the columns to build).

    Returns:
        The enabled columns, in the order above.
    """
    cols: _Columns = {}
    if config.lag1_registered:
        cols["p_lag1"] = targets.at(p, 1)
    for w in config.mean_registered_windows:
        cols[f"p_mean{w}"] = targets.window_reduce(np.nanmean, p, w)
    if config.median12_positive_registered:
        # only positive months count, so zeros and blanks do not pull the median down
        cols["p_med12pos"] = targets.window_reduce(np.nanmedian, _positive_only(p), _YEAR_MONTHS)
    if config.std12_registered:
        cols["p_std12"] = targets.window_reduce(np.nanstd, p, _YEAR_MONTHS)
    return cols


def _numeric_columns(
    history: _History, targets: _Targets, config: FeaturesConfig
) -> tuple[_Columns, list[str], list[str]]:
    """Every flat numeric feature, split into counts and gaps for scaling.

    Args:
        history: wide source arrays.
        targets: target positions.
        config: the ``features`` section.

    Returns:
        The columns (registered features, then ``a_lag1``, then ``g_lag1``), the names of the
        count columns and the names of the gap columns.
    """
    cols = _registered_columns(history.p, targets, config)
    if config.lag1_allocation:
        cols["a_lag1"] = targets.at(history.a, 1)
    counts = list(cols)
    gaps: list[str] = []
    if config.lag1_gap:
        cols["g_lag1"] = targets.at(history.g, 1)
        gaps.append("g_lag1")
    return cols, counts, gaps


def _flag_columns(history: _History, targets: _Targets, config: FeaturesConfig) -> _Columns:
    """Lagged 0/1 flags: every ``zero_alloc_lag{k}``, then ``oos_lag{k}``, then ``not_supplied``.

    Args:
        history: wide source arrays.
        targets: target positions.
        config: the ``features`` section (how many months each flag looks back).

    Returns:
        One column per flag and lag k = 1..months, named ``<flag>_lag{k}``.
    """
    specs = (
        ("zero_alloc", history.a, _zero_allocation, config.zero_allocation_flags_months),
        ("oos", history.oos, _out_of_stock, config.out_of_stock_flags_months),
        ("not_supplied", history.x, _not_supplied, config.not_supplied_flags_months),
    )
    cols: _Columns = {}
    for name, series, flag, months in specs:
        for k in range(1, months + 1):
            cols[f"{name}_lag{k}"] = flag(targets.at(series, k))
    return cols


def _level_columns(y: np.ndarray, targets: _Targets, config: FeaturesConfig) -> _Columns:
    """Level one-hots ``level_lag{k}_<category>`` for k = 1..months.

    The number of months is ``historical_levels_months``, or the input window W when that is
    null (plan 05 section 5).

    Args:
        y: wide level codes.
        targets: target positions.
        config: the ``features`` section.

    Returns:
        Four columns per lag, lag 1 first.
    """
    level_months = config.historical_levels_months or config.input_window
    cols: _Columns = {}
    for k in range(1, level_months + 1):
        cols.update(_level_one_hot(targets.at(y, k), f"level_lag{k}_"))
    return cols


def _calendar_columns(target_month: np.ndarray, encoding: str) -> _Columns:
    """Calendar month of t, as twelve one-hots or as a point on the unit circle.

    The cyclical form uses

        angle = 2 * pi * (month - 1) / 12

    with ``month_sin = sin(angle)`` and ``month_cos = cos(angle)``, so January gives angle 0
    (sin 0, cos 1) and April gives 2 * pi * 3 / 12 = pi / 2 (sin 1, cos 0).

    Args:
        target_month: calendar month 1..12 of each target.
        encoding: ``"one_hot"`` or ``"cyclical"`` (``features.calendar_month``).

    Returns:
        ``month_01..month_12`` or ``month_sin`` and ``month_cos``.
    """
    if encoding == "one_hot":
        return {f"month_{month:02d}": _as_flag(target_month == month) for month in range(1, 13)}
    angle = 2 * np.pi * (target_month - 1) / 12
    return {"month_sin": np.sin(angle), "month_cos": np.cos(angle)}


def _one_hot(values: np.ndarray, names: Sequence[str], prefix: str) -> _Columns:
    """One 0/1 column ``<prefix><slug(name)>`` per name, set where ``values`` equals it.

    Args:
        values: one category per target.
        names: the categories, in column order.
        prefix: column name prefix, ``med_`` or ``grp_``.

    Returns:
        One column per name.
    """
    return {f"{prefix}{slug(name)}": _as_flag(values == name) for name in names}


# ------------------------------------------------------------------------ sequence features
def _sequence_columns(history: _History, targets: _Targets, window: int) -> _Columns:
    """Raw sequence steps for k = W..1 (oldest first), named ``seq{k}_<field>``.

    Each step holds P, A and G of month t - k, the three flags and the level one-hot. The
    missing indicators of P, A and G are added after scaling by :func:`_fill_missing`.

    Args:
        history: wide source arrays.
        targets: target positions.
        window: the input window W.

    Returns:
        The step columns, step W first.
    """
    cols: _Columns = {}
    for k in range(window, 0, -1):
        cols[f"seq{k}_p"] = targets.at(history.p, k)
        cols[f"seq{k}_a"] = targets.at(history.a, k)
        cols[f"seq{k}_g"] = targets.at(history.g, k)
        cols[f"seq{k}_zero_alloc"] = _zero_allocation(targets.at(history.a, k))
        cols[f"seq{k}_oos"] = _out_of_stock(targets.at(history.oos, k))
        cols[f"seq{k}_not_supplied"] = _not_supplied(targets.at(history.x, k))
        cols.update(_level_one_hot(targets.at(history.y, k), f"seq{k}_level_"))
    return cols


def _sequence_names(window: int, fields: Sequence[str]) -> list[str]:
    """Names ``seq{k}_<field>`` for k = W..1 and every field, step by step.

    Args:
        window: the input window W.
        fields: step fields, for example ``("p", "a")``.

    Returns:
        With W = 2 and fields ("p", "a"): seq2_p, seq2_a, seq1_p, seq1_a.
    """
    return [f"seq{k}_{f}" for k in range(window, 0, -1) for f in fields]


def _sequence_array(work: pd.DataFrame, window: int) -> np.ndarray:
    """Stack the step columns into the LSTM input, steps oldest first.

    Args:
        work: scaled and filled columns including every ``seq{k}_<field>``.
        window: the input window W.

    Returns:
        A float32 array of shape (n_targets, W, len(SEQ_STEP_FIELDS)).
    """
    steps = [
        work[[f"seq{k}_{f}" for f in SEQ_STEP_FIELDS]].to_numpy(dtype="float32")
        for k in range(window, 0, -1)
    ]
    return np.stack(steps, axis=1)


# ------------------------------------------------------------------- scaling and missing fill
def _scale(
    columns: _Columns,
    rows: pd.DataFrame,
    config: FeaturesConfig,
    counts: list[str],
    gaps: list[str],
) -> ScaleResult:
    """Apply the configured scaling, fitted on the training rows only.

    Args:
        columns: every flat and sequence column.
        rows: the target rows (gives the index, ``station_id`` and ``split``).
        config: the ``features`` section (``scaling`` names the registry entry).
        counts: count columns to scale.
        gaps: gap columns to scale.

    Returns:
        The scaled frame (with a ``station_id`` column) and its :class:`ScalingInfo`.
    """
    work = pd.DataFrame(columns, index=rows.index)
    work["station_id"] = rows["station_id"].to_numpy()
    fit_mask = rows["split"] == "train"
    scale = reg.FEATURE_SCALINGS[config.scaling].resolve()
    return scale(work, counts, gaps, fit_mask)


def _fill_missing(work: pd.DataFrame, column: str, indicator: str) -> None:
    """Add a 0/1 missing indicator for ``column`` and then fill its NaN with 0, in place.

    This is the ``zero_plus_indicator`` rule (plan 05 section 5): a blank P becomes 0 with
    ``missing_p`` = 1, so the model can tell a real 0 from an unknown value.

    Args:
        work: the scaled frame.
        column: the numeric column to fill.
        indicator: name of the new indicator column.
    """
    work[indicator] = work[column].isna().astype("float64")
    work[column] = work[column].fillna(0.0)


# --------------------------------------------------------------------------------- assembly
def _key_frame(rows: pd.DataFrame, groups: dict[str, str]) -> pd.DataFrame:
    """The identifying ``KEY_COLUMNS`` of each target, with a fresh 0-based ``row_id``.

    Args:
        rows: the target rows.
        groups: medicine -> therapeutic group.

    Returns:
        The key columns with a 0..n - 1 index.
    """
    keys = rows.copy()
    keys["group"] = keys["medicine"].map(groups)
    keys["year"] = keys["period"].str[:4].astype(int)
    keys["month"] = keys["period"].str[5:7].astype(int)
    keys["row_id"] = np.arange(len(keys), dtype="int64")
    return keys[KEY_COLUMNS].reset_index(drop=True)


def build_features(
    labelled: pd.DataFrame,
    config: FeaturesConfig,
    months: list[str],
    medicines: Sequence[str],
    groups: dict[str, str],
    target_mask: pd.Series,
) -> FeatureSet:
    """Build both views for the rows in ``target_mask``.

    Args:
        labelled: the window with labels (``registered``, ``allocation``, ``out_of_stock``,
            ``x``, ``y``) and ``split`` columns, one row per (medicine, station, month).
        config: the ``features`` section.
        months: every month of the window in order.
        medicines: the medicine list (one-hot order).
        groups: medicine -> therapeutic group.
        target_mask: rows that become feature rows (labelled train, val and test months).

    Returns:
        The flat view, the sequence and static arrays and the scaling record, all in the row
        order of the target rows.
    """
    history = _history(labelled, months)
    rows = labelled.loc[target_mask].copy()
    targets = _target_positions(labelled, rows, months)

    # flat columns, in the order they appear in FeatureSet.flat
    numeric, counts, gaps = _numeric_columns(history, targets, config)
    target_month = rows["period"].str[5:7].astype(int).to_numpy()
    calendar = _calendar_columns(target_month, config.calendar_month)
    medicine = _one_hot(rows["medicine"].to_numpy(), medicines, "med_")
    group_names = sorted(set(groups.values()))
    group = _one_hot(rows["medicine"].map(groups).to_numpy(), group_names, "grp_")
    cols: _Columns = {
        **numeric,
        **_flag_columns(history, targets, config),
        **_level_columns(history.y, targets, config),
        **calendar,
        **medicine,
        **group,
    }

    # sequence steps are scaled together with the flat columns, on the same training rows
    window = config.input_window
    work, info = _scale(
        {**cols, **_sequence_columns(history, targets, window)},
        rows,
        config,
        [*counts, *_sequence_names(window, _SEQ_COUNT_FIELDS)],
        [*gaps, *_sequence_names(window, _SEQ_GAP_FIELDS)],
    )

    # missing indicators are read after scaling (every scaling keeps NaN as NaN)
    for column in numeric:
        _fill_missing(work, column, f"missing_{column}")
    for k in range(window, 0, -1):
        for f in (*_SEQ_COUNT_FIELDS, *_SEQ_GAP_FIELDS):
            _fill_missing(work, f"seq{k}_{f}", f"seq{k}_missing_{f}")

    flat_features = [*cols, *(f"missing_{c}" for c in numeric)]
    static_features = [*calendar, *medicine, *group]
    flat = pd.concat([_key_frame(rows, groups), work[flat_features].reset_index(drop=True)], axis=1)
    sequence = _sequence_array(work, window)
    static = work[static_features].to_numpy(dtype="float32")
    return FeatureSet(flat, flat_features, sequence, static, static_features, info)
