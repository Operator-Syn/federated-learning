"""Features, leakage, scaling, splits and clients (T-DATA-11 to T-DATA-16).

Every test here runs on a small synthetic window (two medicines, a few stations, Jan 2024 to
Dec 2025), so no partner data is needed and the tests run in CI.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ambagai.config.schema import FeaturesConfig, LabelsConfig, SplitsConfig
from ambagai.data.clients import ClientError, write_clients
from ambagai.data.features import (
    SEQ_STEP_FIELDS,
    FeatureSet,
    build_features,
    client_zscore_scaling,
    global_zscore_scaling,
    log1p_scaling,
)
from ambagai.data.labels import compute_labels
from ambagai.data.splits import assign_split, is_target
from ambagai.data.window import months_between

MONTHS = months_between("2024-01", "2025-12")
GROUPS = {"Med A": "Group one", "Med B": "Group two"}

# the (medicine, station, month) cell that the leakage test perturbs, and the target month just
# after it, which is the first target whose features are allowed to change
LEAK_MEDICINE, LEAK_STATION, LEAK_MONTH, LEAK_NEXT = "Med A", "BHS02", "2025-03", "2025-04"
KEY = ["medicine", "station_id", "period"]


def window(seed: int = 0, stations: int = 3) -> pd.DataFrame:
    """Build a synthetic windowed table in the shape the window stage writes.

    One row per (medicine, station, month) over ``MONTHS``. Allocation is a random count from 0
    to 5; registered is a random count from 0 to 11 when the month was supplied and 0 when it was
    not, which mirrors the partner data (registered is almost always zero with no allocation).
    About one month in ten is flagged out of stock.

    Args:
        seed: Seed for the random generator, so the same seed always gives the same table.
        stations: Number of stations, named ``BHS01``, ``BHS02`` and so on.

    Returns:
        A frame with columns ``medicine``, ``station_id``, ``period``, ``allocation``,
        ``registered`` and ``out_of_stock``.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for medicine in GROUPS:
        for s in range(stations):
            for period in MONTHS:
                allocation = float(rng.integers(0, 6))
                rows.append(
                    {
                        "medicine": medicine,
                        "station_id": f"BHS{s + 1:02d}",
                        "period": period,
                        "allocation": allocation,
                        "registered": float(rng.integers(0, 12)) if allocation else 0.0,
                        "out_of_stock": bool(rng.random() < 0.1),
                    }
                )
    return pd.DataFrame(rows)


def labelled(frame: pd.DataFrame, labels: LabelsConfig | None = None) -> pd.DataFrame:
    """Label a synthetic window and attach its split, as the labels stage does.

    The default asks for only one positive history month (the Ch3 default is six) so that the
    short random series still give plenty of labelled targets.

    Args:
        frame: A table from :func:`window`.
        labels: Label settings; ``None`` means ``LabelsConfig(min_positive_history=1)``.

    Returns:
        The labelled frame with a ``split`` column (history, train, val or test) by target month.
    """
    out = compute_labels(frame, labels or LabelsConfig(min_positive_history=1), MONTHS)
    out["split"] = assign_split(out["period"], SplitsConfig())
    return out


def features(frame: pd.DataFrame, config: FeaturesConfig | None = None) -> FeatureSet:
    """Label a synthetic window and build its features, as the features stage does.

    Args:
        frame: A table from :func:`window`.
        config: Feature settings; ``None`` means the defaults (``log1p`` scaling).

    Returns:
        The flat, sequence and static views for every labelled target month.
    """
    lab = labelled(frame)
    return build_features(
        lab, config or FeaturesConfig(), MONTHS, sorted(GROUPS), GROUPS, is_target(lab)
    )


def _perturb(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return a copy of ``frame`` with one cell of ``column`` changed at the leakage month.

    The boolean ``out_of_stock`` flag is flipped; a count column gets 50 added, which is far
    outside the synthetic range, so any feature that reads that cell is sure to move.

    Args:
        frame: A table from :func:`window`.
        column: ``registered``, ``allocation`` or ``out_of_stock``.

    Returns:
        A changed copy; ``frame`` itself is left as it was.
    """
    pick = (
        (frame["medicine"] == LEAK_MEDICINE)
        & (frame["station_id"] == LEAK_STATION)
        & (frame["period"] == LEAK_MONTH)
    )
    changed = frame.copy()
    if column == "out_of_stock":
        changed.loc[pick, column] = ~changed.loc[pick, column]
    else:
        changed.loc[pick, column] = changed.loc[pick, column] + 50.0
    return changed


def _flat_diff(merged: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Mark the merged rows where any flat feature differs between the two builds.

    Args:
        merged: Base and changed flat views joined on the key, the changed build's columns
            carrying the suffix ``_new``.
        columns: The flat feature columns to compare.

    Returns:
        One boolean per merged row, ``True`` where at least one feature is not close.
    """
    diff = np.zeros(len(merged), dtype=bool)
    for c in columns:
        diff |= ~np.isclose(merged[c].to_numpy(), merged[f"{c}_new"].to_numpy())
    return diff


def _sequence_diff(base: FeatureSet, after: FeatureSet, merged: pd.DataFrame) -> np.ndarray:
    """Mark the merged rows where any step of the sequence view differs between the two builds.

    ``row_id`` is each target's position in its own build's flat view, and the sequence array
    is stored in that same row order, so ``row_id`` and ``row_id_new`` pick the matching
    sequence rows out of each build even when the two builds hold different targets.

    Args:
        base: Features of the unchanged window.
        after: Features of the perturbed window.
        merged: Base and changed flat views joined on the key (suffix ``_new``).

    Returns:
        One boolean per merged row, ``True`` where any value in its (step, field) block moved.
    """
    base_rows = base.sequence[merged["row_id"].to_numpy()]
    after_rows = after.sequence[merged["row_id_new"].to_numpy()]
    return ~np.isclose(base_rows, after_rows).all(axis=(1, 2))


def _assert_only_later_targets_changed(diff: np.ndarray, merged: pd.DataFrame) -> None:
    """Check that a change at the leakage month moved only later targets of its own pair.

    Three things must hold: no target at or before the perturbed month changed (a target's own
    month is left out of its features), no other (medicine, station) pair changed, and the very
    next target of the same pair did change (otherwise the test would pass by checking nothing).

    Args:
        diff: One boolean per merged row from :func:`_flat_diff` or :func:`_sequence_diff`.
        merged: Base and changed flat views joined on the key.

    Raises:
        AssertionError: When any of the three conditions fails.
    """
    same_pair = (merged["medicine"] == LEAK_MEDICINE) & (merged["station_id"] == LEAK_STATION)
    assert not diff[(merged["period"] <= LEAK_MONTH).to_numpy()].any()
    assert not diff[~same_pair.to_numpy()].any()
    assert diff[(same_pair & (merged["period"] == LEAK_NEXT)).to_numpy()].any()


def test_splits_by_target_month_and_history_is_never_a_target() -> None:
    """Splits follow the target month and 2024 history months are never targets (T-DATA-15).

    The six periods cover each boundary in plan 05 sections 6 to 8: 2024 is history, Jan to Aug
    2025 is train, Sep to Oct 2025 is validation and Nov to Dec 2025 is test.
    """
    periods = pd.Series(["2024-06", "2025-01", "2025-08", "2025-09", "2025-10", "2025-12"])
    assert assign_split(periods, SplitsConfig()).tolist() == [
        "history",
        "train",
        "train",
        "val",
        "val",
        "test",
    ]
    lab = labelled(window())
    assert not lab.loc[is_target(lab), "period"].lt("2025-01").any()


def test_feature_columns_both_series_and_flags() -> None:
    """Every feature family in the plan 05 table is present and filled (T-DATA-11).

    Checks both series (``p_`` registered, ``a_`` allocation), the gap, the zero-allocation,
    out-of-stock and not-supplied flags, the historical levels, the calendar, medicine and group
    one-hots and the missing indicators. No flat feature may be NaN after the
    ``zero_plus_indicator`` fill, and the sequence and static views must have one row per flat
    row (the sequence window is 3 months by default).
    """
    fs = features(window())
    for column in (
        "p_lag1",
        "p_mean3",
        "p_mean6",
        "p_med12pos",
        "p_std12",
        "a_lag1",
        "g_lag1",
        "zero_alloc_lag3",
        "oos_lag3",
        "not_supplied_lag3",
        "level_lag3_no_level",
        "month_12",
        "med_med_a",
        "grp_group_two",
        "missing_p_lag1",
    ):
        assert column in fs.flat_features, column
    assert not fs.flat[fs.flat_features].isna().any().any()
    assert fs.sequence.shape == (len(fs.flat), 3, len(SEQ_STEP_FIELDS))
    assert fs.static.shape == (len(fs.flat), len(fs.static_features))


def test_toggles_remove_features() -> None:
    """Config toggles switch feature families off and change the calendar encoding (T-DATA-11).

    Turning off the gap, the 12-month std and the 6-month mean, and setting the out-of-stock
    flags to zero months, must drop those columns; ``cyclical`` replaces the 12 month one-hots
    with a sine and cosine pair.
    """
    config = FeaturesConfig(
        lag1_gap=False,
        std12_registered=False,
        mean_registered_windows=[3],
        out_of_stock_flags_months=0,
        calendar_month="cyclical",
    )
    fs = features(window(), config)
    assert "g_lag1" not in fs.flat_features and "p_std12" not in fs.flat_features
    assert "p_mean6" not in fs.flat_features and "oos_lag1" not in fs.flat_features
    assert {"month_sin", "month_cos"} <= set(fs.flat_features)


def test_lag_values_and_not_supplied_flag_are_from_earlier_months() -> None:
    """Lag 1 features read the month before the target, never the target month (T-DATA-11).

    Under the default ``log1p`` scaling the registered lag is::

        p_lag1(t) = log(1 + registered(t - 1))

    so with 4 patients registered in the month before, ``p_lag1`` is log(5), about 1.609. The
    lag 1 not-supplied flag is 1 when the month before had zero registered and 0 otherwise.
    """
    frame = window()
    # the z-scored build is only used to pick a target row; row order does not depend on the
    # scaling, so row 0 is the same target here and in the default build below
    fs = features(frame, FeaturesConfig(scaling="client_zscore"))
    lab = labelled(frame)
    row = fs.flat.iloc[0]
    previous = lab[(lab["medicine"] == row["medicine"]) & (lab["station_id"] == row["station_id"])]
    prev_period = (pd.Period(row["period"], "M") - 1).strftime("%Y-%m")
    prev = previous[previous["period"] == prev_period].iloc[0]
    raw = build_features(lab, FeaturesConfig(), MONTHS, sorted(GROUPS), GROUPS, is_target(lab))
    assert raw.flat.iloc[0]["p_lag1"] == pytest.approx(np.log1p(prev["registered"]))
    assert raw.flat.iloc[0]["not_supplied_lag1"] == float(prev["registered"] == 0)


@pytest.mark.parametrize("column", ["registered", "allocation", "out_of_stock"])
def test_changing_month_t_never_changes_features_of_target_month_t(column: str) -> None:
    """Leakage test (CP1): perturb one month, then compare every target's features.

    T-DATA-12 and CP1 ask that shifting a month t value changes no feature of target month t,
    only of later targets. The test changes one cell (Med A, BHS02, Mar 2025) of each input
    column in turn, rebuilds, and compares the flat and the sequence views target by target.
    The default ``log1p`` scaling fits no statistics across rows, so a change in one pair has no
    legitimate route into another pair's features and the "other pairs unchanged" check is fair.
    """
    frame = window()
    base = features(frame)
    after = features(_perturb(frame, column))
    # inner join on (medicine, station, month): the change can alter which months get a label,
    # so only targets present in both builds are compared, each against itself
    merged = base.flat.merge(after.flat, on=KEY, suffixes=("", "_new"))
    _assert_only_later_targets_changed(_flat_diff(merged, base.flat_features), merged)
    # the sequence view: rows line up with the flat view's row order in both builds
    _assert_only_later_targets_changed(_sequence_diff(base, after, merged), merged)


def test_scalings() -> None:
    """The three scaling options give the values plan 05 describes (T-DATA-13).

    ``log1p`` maps a count c and a signed gap g as::

        c -> log(1 + c)
        g -> sign(g) * log(1 + |g|)

    so c = 9 becomes log(10), about 2.303, and g = -9 becomes -log(10); a NaN gap stays NaN.
    The z-scores use::

        z = (x - mean) / std

    fitted per station for ``client_zscore`` (station a has 9 and 1, mean 5, so its scaled
    values average 0) and over every fit row for ``global_zscore`` (9, 1, 3 and 5 have mean
    4.5, so all four scaled values average 0). Only ``global_zscore`` pools statistics across
    stations, so it is the only one flagged in the logs.
    """
    frame = pd.DataFrame(
        {
            "station_id": ["a", "a", "b", "b"],
            "c": [9.0, 1.0, 3.0, 5.0],
            "g": [-9.0, 0.0, 9.0, np.nan],
        }
    )
    fit = pd.Series([True, True, True, True])
    out, info = log1p_scaling(frame, ["c"], ["g"], fit)
    assert out["c"].iloc[0] == pytest.approx(np.log(10)) and not info.uses_pooled_statistics
    assert out["g"].iloc[0] == pytest.approx(-np.log(10)) and np.isnan(out["g"].iloc[3])
    out, info = client_zscore_scaling(frame, ["c"], [], fit)
    assert out.loc[frame["station_id"] == "a", "c"].mean() == pytest.approx(0)
    assert not info.uses_pooled_statistics
    out, info = global_zscore_scaling(frame, ["c"], [], fit)
    assert out["c"].mean() == pytest.approx(0) and info.uses_pooled_statistics


def test_clients_are_written_per_station_with_pooled_sets(tmp_path: Path) -> None:
    """Each station gets its own train, val and test files; pooled sets keep station_id.

    Covers T-DATA-16 and the CP1 items "client folders exist" and "pooled val and test keep
    ``station_id``". The manifest must count the clients, list n(s) for every station and carry
    the feature hash it was built from.
    """
    fs = features(window(stations=3))
    stations = ["BHS01", "BHS02", "BHS03"]
    manifest = write_clients(fs.flat, stations, tmp_path, "abc")
    assert manifest["n_clients"] == 3 and set(manifest["n_train"]) == set(stations)
    for station in stations:
        for split in ("train", "val", "test"):
            assert (tmp_path / station / f"{split}.parquet").is_file()
    pooled = pd.read_parquet(tmp_path / "pooled_test.parquet")
    assert set(pooled["station_id"]) == set(stations)
    assert json.loads((tmp_path / "manifest.json").read_text())["feature_hash"] == "abc"


def test_a_station_without_training_rows_stops_the_build(tmp_path: Path) -> None:
    """A listed station with no training rows raises ClientError (T-DATA-16, CP1).

    CP1 needs every station to have at least one training row, since n(s) weights the
    aggregation (Eq 3.6). The features come from two stations but three are listed, so BHS03
    has none and the client stage must stop.
    """
    fs = features(window(stations=2))
    with pytest.raises(ClientError, match="no training rows"):
        write_clients(fs.flat, ["BHS01", "BHS02", "BHS03"], tmp_path, "abc")
