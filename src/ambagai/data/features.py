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
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Sequence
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


def slug(text: str) -> str:
    """Lower-case column-safe name: "Losartan + HCTZ 50 12.5mg" -> "losartan_hctz_50_12_5mg"."""
    return re.sub(r"[^0-9a-z]+", "_", text.casefold()).strip("_")


@dataclass
class ScalingInfo:
    """What a scaling did, for the manifest and the run log."""

    name: str
    uses_pooled_statistics: bool
    statistics: dict[str, object] = field(default_factory=dict)


ScaleResult = tuple[pd.DataFrame, ScalingInfo]


def _signed_log1p(values: pd.Series) -> pd.Series:
    array = values.to_numpy(dtype="float64")
    return pd.Series(np.sign(array) * np.log1p(np.abs(array)), index=values.index)


def log1p_scaling(
    frame: pd.DataFrame, counts: Sequence[str], gaps: Sequence[str], fit_mask: pd.Series
) -> ScaleResult:
    """log(1 + c) for counts, sign(g) log(1 + |g|) for gaps; no fitted statistics."""
    out = frame.copy()
    for column in counts:
        out[column] = np.log1p(out[column].clip(lower=0))
    for column in gaps:
        out[column] = _signed_log1p(out[column])
    return out, ScalingInfo("log1p", uses_pooled_statistics=False)


def _zscore(values: pd.Series, mean: float, std: float) -> pd.Series:
    scale = std if np.isfinite(std) and std > 0 else 1.0
    center = mean if np.isfinite(mean) else 0.0
    return (values - center) / scale


def client_zscore_scaling(
    frame: pd.DataFrame, counts: Sequence[str], gaps: Sequence[str], fit_mask: pd.Series
) -> ScaleResult:
    """Per-station z-score with that station's own training-row mean and standard deviation."""
    out = frame.copy()
    stats: dict[str, object] = {}
    stations = frame["station_id"]
    for column in (*counts, *gaps):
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
    """Z-score with statistics pooled over every station's training rows (flagged in logs)."""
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
    """Output of :func:`build_features`."""

    flat: pd.DataFrame  # KEY_COLUMNS + flat feature columns, one row per target
    flat_features: list[str]
    sequence: np.ndarray  # (n_targets, W, len(SEQ_STEP_FIELDS)), row order of ``flat``
    static: np.ndarray  # (n_targets, len(static_features))
    static_features: list[str]
    scaling: ScalingInfo


def _wide(frame: pd.DataFrame, column: str, months: list[str]) -> np.ndarray:
    wide = frame.pivot(index=["medicine", "station_id"], columns="period", values=column)
    return wide.reindex(columns=months).to_numpy(dtype="float64")


def _lagged(array: np.ndarray, lag: int) -> np.ndarray:
    """``out[:, t] = array[:, t - lag]``, NaN where t - lag < 0."""
    out = np.full_like(array, np.nan)
    if lag < array.shape[1]:
        out[:, lag:] = array[:, : array.shape[1] - lag]
    return out


def _stack_lags(array: np.ndarray, lags: range) -> np.ndarray:
    return np.stack([_lagged(array, k) for k in lags], axis=-1)


def _nan_reduce(func, stacked: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return func(stacked, axis=-1)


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
    """
    pairs = labelled[["medicine", "station_id"]].drop_duplicates()
    pairs = pairs.sort_values(["medicine", "station_id"]).reset_index(drop=True)
    pair_index = {tuple(row): i for i, row in enumerate(pairs.itertuples(index=False))}
    month_index = {month: i for i, month in enumerate(months)}

    p = _wide(labelled, "registered", months)
    a = _wide(labelled, "allocation", months)
    g = p - a
    oos = np.nan_to_num(_wide(labelled, "out_of_stock", months), nan=0.0)
    x = _wide(labelled, "x", months)
    y = _wide(labelled.assign(y_float=labelled["y"].astype("float64")), "y_float", months)

    rows = labelled.loc[target_mask].copy()
    pi = np.array([pair_index[(m, s)] for m, s in zip(rows["medicine"], rows["station_id"])])
    ti = np.array([month_index[period] for period in rows["period"]])

    def at(array: np.ndarray, lag: int) -> np.ndarray:
        return _lagged(array, lag)[pi, ti]

    cols: dict[str, np.ndarray] = {}
    counts: list[str] = []
    gaps: list[str] = []
    if config.lag1_registered:
        cols["p_lag1"] = at(p, 1)
        counts.append("p_lag1")
    for w in config.mean_registered_windows:
        cols[f"p_mean{w}"] = _nan_reduce(np.nanmean, _stack_lags(p, range(1, w + 1)))[pi, ti]
        counts.append(f"p_mean{w}")
    if config.median12_positive_registered:
        past = _stack_lags(p, range(1, 13))
        past = np.where(past > 0, past, np.nan)
        cols["p_med12pos"] = _nan_reduce(np.nanmedian, past)[pi, ti]
        counts.append("p_med12pos")
    if config.std12_registered:
        cols["p_std12"] = _nan_reduce(np.nanstd, _stack_lags(p, range(1, 13)))[pi, ti]
        counts.append("p_std12")
    if config.lag1_allocation:
        cols["a_lag1"] = at(a, 1)
        counts.append("a_lag1")
    if config.lag1_gap:
        cols["g_lag1"] = at(g, 1)
        gaps.append("g_lag1")
    numeric = [*counts, *gaps]
    for k in range(1, config.zero_allocation_flags_months + 1):
        cols[f"zero_alloc_lag{k}"] = (at(a, k) == 0).astype("float64")
    for k in range(1, config.out_of_stock_flags_months + 1):
        cols[f"oos_lag{k}"] = (np.nan_to_num(at(oos, k)) > 0).astype("float64")
    for k in range(1, config.not_supplied_flags_months + 1):
        cols[f"not_supplied_lag{k}"] = (at(x, k) == 0).astype("float64")
    level_months = config.historical_levels_months or config.input_window
    for k in range(1, level_months + 1):
        past_y = at(y, k)
        for code, name in enumerate(LEVEL_CATEGORIES):
            hit = np.isnan(past_y) if name == "no_level" else past_y == code
            cols[f"level_lag{k}_{name}"] = hit.astype("float64")

    target_month = rows["period"].str[5:7].astype(int).to_numpy()
    if config.calendar_month == "one_hot":
        for month in range(1, 13):
            cols[f"month_{month:02d}"] = (target_month == month).astype("float64")
    else:
        angle = 2 * np.pi * (target_month - 1) / 12
        cols["month_sin"], cols["month_cos"] = np.sin(angle), np.cos(angle)
    medicine_cols = [f"med_{slug(m)}" for m in medicines]
    for name, column in zip(medicines, medicine_cols, strict=True):
        cols[column] = (rows["medicine"].to_numpy() == name).astype("float64")
    group_names = sorted(set(groups.values()))
    group_cols = [f"grp_{slug(name)}" for name in group_names]
    row_groups = rows["medicine"].map(groups).to_numpy()
    for name, column in zip(group_names, group_cols, strict=True):
        cols[column] = (row_groups == name).astype("float64")

    # sequence steps (k = W..1), named seq{k}_<field>; scaled with the flat columns
    window = config.input_window
    seq_cols: dict[str, np.ndarray] = {}
    for k in range(window, 0, -1):
        seq_cols[f"seq{k}_p"], seq_cols[f"seq{k}_a"], seq_cols[f"seq{k}_g"] = (
            at(p, k),
            at(a, k),
            at(g, k),
        )
        seq_cols[f"seq{k}_zero_alloc"] = (at(a, k) == 0).astype("float64")
        seq_cols[f"seq{k}_oos"] = (np.nan_to_num(at(oos, k)) > 0).astype("float64")
        seq_cols[f"seq{k}_not_supplied"] = (at(x, k) == 0).astype("float64")
        past_y = at(y, k)
        for code, name in enumerate(LEVEL_CATEGORIES):
            hit = np.isnan(past_y) if name == "no_level" else past_y == code
            seq_cols[f"seq{k}_level_{name}"] = hit.astype("float64")
    seq_counts = [f"seq{k}_{f}" for k in range(window, 0, -1) for f in ("p", "a")]
    seq_gaps = [f"seq{k}_g" for k in range(window, 0, -1)]

    work = pd.DataFrame({**cols, **seq_cols}, index=rows.index)
    work["station_id"] = rows["station_id"].to_numpy()
    fit_mask = rows["split"] == "train"
    scale = reg.FEATURE_SCALINGS[config.scaling].resolve()
    work, info = scale(work, [*counts, *seq_counts], [*gaps, *seq_gaps], fit_mask)

    for column in numeric:
        missing = work[column].isna()
        work[f"missing_{column}"] = missing.astype("float64")
        work[column] = work[column].fillna(0.0)
    for k in range(window, 0, -1):
        for f in ("p", "a", "g"):
            column = f"seq{k}_{f}"
            work[f"seq{k}_missing_{f}"] = work[column].isna().astype("float64")
            work[column] = work[column].fillna(0.0)

    flat_features = [*cols, *(f"missing_{c}" for c in numeric)]
    calendar = [c for c in cols if c.startswith("month_")]
    static_features = [*calendar, *medicine_cols, *group_cols]

    keys = rows.copy()
    keys["group"] = keys["medicine"].map(groups)
    keys["year"] = keys["period"].str[:4].astype(int)
    keys["month"] = keys["period"].str[5:7].astype(int)
    keys["row_id"] = np.arange(len(keys), dtype="int64")
    flat = pd.concat(
        [keys[KEY_COLUMNS].reset_index(drop=True), work[flat_features].reset_index(drop=True)],
        axis=1,
    )
    sequence = np.stack(
        [
            work[[f"seq{k}_{f}" for f in SEQ_STEP_FIELDS]].to_numpy(dtype="float32")
            for k in range(window, 0, -1)
        ],
        axis=1,
    )
    static = work[static_features].to_numpy(dtype="float32")
    return FeatureSet(flat, flat_features, sequence, static, static_features, info)
