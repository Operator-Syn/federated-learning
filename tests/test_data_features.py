"""Features, leakage, scaling, splits and clients (T-DATA-11 to T-DATA-16)."""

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


def window(seed: int = 0, stations: int = 3) -> pd.DataFrame:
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
    out = compute_labels(frame, labels or LabelsConfig(min_positive_history=1), MONTHS)
    out["split"] = assign_split(out["period"], SplitsConfig())
    return out


def features(frame: pd.DataFrame, config: FeaturesConfig | None = None):
    lab = labelled(frame)
    return build_features(
        lab, config or FeaturesConfig(), MONTHS, sorted(GROUPS), GROUPS, is_target(lab)
    )


def test_splits_by_target_month_and_history_is_never_a_target() -> None:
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
    frame = window()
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
    """Leakage test (CP1): perturb one month, then compare every target's features."""
    frame = window()
    base = features(frame)
    pick = (
        (frame["medicine"] == "Med A")
        & (frame["station_id"] == "BHS02")
        & (frame["period"] == "2025-03")
    )
    changed = frame.copy()
    if column == "out_of_stock":
        changed.loc[pick, column] = ~changed.loc[pick, column]
    else:
        changed.loc[pick, column] = changed.loc[pick, column] + 50.0
    after = features(changed)
    key = ["medicine", "station_id", "period"]
    merged = base.flat.merge(after.flat, on=key, suffixes=("", "_new"))
    cols = base.flat_features
    same_pair = (merged["medicine"] == "Med A") & (merged["station_id"] == "BHS02")
    diff = np.zeros(len(merged), dtype=bool)
    for c in cols:
        diff |= ~np.isclose(merged[c].to_numpy(), merged[f"{c}_new"].to_numpy())
    assert not diff[(merged["period"] <= "2025-03").to_numpy()].any()
    assert not diff[~same_pair.to_numpy()].any()
    assert diff[(same_pair & (merged["period"] == "2025-04")).to_numpy()].any()

    # the sequence view: rows line up with the flat view's row order in both builds
    order = merged["row_id"].to_numpy(), merged["row_id_new"].to_numpy()
    seq_diff = ~np.isclose(base.sequence[order[0]], after.sequence[order[1]]).all(axis=(1, 2))
    assert not seq_diff[(merged["period"] <= "2025-03").to_numpy()].any()
    assert not seq_diff[~same_pair.to_numpy()].any()
    assert seq_diff[(same_pair & (merged["period"] == "2025-04")).to_numpy()].any()


def test_scalings() -> None:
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
    fs = features(window(stations=2))
    with pytest.raises(ClientError, match="no training rows"):
        write_clients(fs.flat, ["BHS01", "BHS02", "BHS03"], tmp_path, "abc")
