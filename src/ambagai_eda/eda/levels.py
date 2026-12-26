"""Demand levels under the Chapter 3 rule, and the checks around that rule.

The labels come from ``ambagai.data.labels``. A variant (another minimum history, surge ratio or
label series) is the same pipeline function called with a changed config, so every variant differs
from the main rule in exactly the setting named.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import cast

import numpy as np
import pandas as pd

from ambagai.config.schema import LabelsConfig, SplitsConfig
from ambagai.data.labels import BELOW_USUAL, CLASS_NAMES, SURGE, USUAL, compute_labels
from ambagai.data.splits import TARGET_SPLITS, assign_split, is_target

SERIES_KEY = ["medicine", "station_id"]
# Columns that compute_labels and assign_split add; a variant starts from the table without them.
LABEL_COLUMNS = ["m12", "n_positive", "label_series", "x", "y", "label_reason", "split"]
MEDIAN_BINS = [0, 2, 5, 10, 50, np.inf]
MEDIAN_BIN_NAMES = ["up to 2", "above 2 to 5", "above 5 to 10", "above 10 to 50", "above 50"]


# ------------------------------------------------------------------------------ selections
def labelled_only(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows that have a demand level."""
    return frame[frame["y"].notna()]


def targets_only(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows used for training or scoring: a level, in train, val or test."""
    return frame[is_target(frame)]


def series_matrix(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Wide table of ``column``: one row per station-medicine pair, one column per month."""
    months = sorted(frame["period"].unique())
    return frame.pivot(index=SERIES_KEY, columns="period", values=column).reindex(columns=months)


def to_long(wide: pd.DataFrame, name: str) -> pd.Series:
    """Undo :func:`series_matrix`: one value per (medicine, station_id, period), named ``name``."""
    # With one level of columns, stack always gives a Series; the stubs cannot tell.
    long = cast("pd.Series[float]", wide.stack())
    return long.rename_axis([*SERIES_KEY, "period"]).rename(index=name)


# -------------------------------------------------------------------------------- variants
def relabel(frame: pd.DataFrame, labels: LabelsConfig, splits: SplitsConfig) -> pd.DataFrame:
    """Label the table again under ``labels`` with the pipeline's own functions."""
    window = frame.drop(columns=LABEL_COLUMNS, errors="ignore")
    out = compute_labels(window, labels, sorted(frame["period"].unique()))
    out["split"] = assign_split(out["period"], splits)
    return out


def variant_row(frame: pd.DataFrame) -> dict[str, object]:
    """Summarise one labelling: pairs with a target, and targets and surge share per split."""
    targets = targets_only(frame)
    row: dict[str, object] = {"pairs with a target": targets.groupby(SERIES_KEY).ngroups}
    for split in TARGET_SPLITS:
        part = targets[targets["split"] == split]
        row[f"{split} targets"] = len(part)
        row[f"{split} surge %"] = 100 * float((part["y"] == SURGE).mean())
    return row


def variant_table(
    frame: pd.DataFrame,
    labels: LabelsConfig,
    splits: SplitsConfig,
    setting: str,
    values: Iterable[object],
) -> pd.DataFrame:
    """Relabel once per value of one ``labels`` setting and summarise each result."""
    rows = []
    for value in values:
        config = labels.model_copy(update={setting: value})
        rows.append({setting: value, **variant_row(relabel(frame, config, splits))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- level counts
def level_ratio_ranges(frame: pd.DataFrame) -> pd.DataFrame:
    """Smallest and largest ratio x / M inside each level.

    The ranges do not overlap, which shows that the current month's count decides the level.
    """
    lab = labelled_only(frame)
    ratio = (lab["x"] / lab["m12"]).groupby(lab["y"].astype("int64"))
    table = pd.DataFrame(
        {"months": ratio.size(), "smallest x / M": ratio.min(), "largest x / M": ratio.max()}
    )
    table.insert(0, "level", [CLASS_NAMES[int(code)] for code in table.index])
    return table.reset_index(drop=True)


def targets_by_medicine(frame: pd.DataFrame, medicines: Iterable[str]) -> pd.DataFrame:
    """Targets per split for the named medicines; a split without any shows 0."""
    names = list(medicines)
    part = targets_only(frame[frame["medicine"].isin(names)])
    counts = part.groupby(["medicine", "split"]).size().unstack(fill_value=0)
    return counts.reindex(index=names, columns=list(TARGET_SPLITS), fill_value=0).reset_index()


def median_bins(frame: pd.DataFrame) -> pd.DataFrame:
    """Level counts and surge share of the labelled months, by size of the 12-month median."""
    lab = labelled_only(frame)
    size = pd.cut(lab["m12"], MEDIAN_BINS, labels=MEDIAN_BIN_NAMES)
    counts = pd.crosstab(size, lab["y"].astype("int64")).reindex(
        index=MEDIAN_BIN_NAMES, columns=[BELOW_USUAL, USUAL, SURGE], fill_value=0
    )
    counts.columns = list(CLASS_NAMES)
    months = counts.sum(axis=1)
    table = counts.assign(
        months=months,
        **{"months %": 100 * months / len(lab), "surge %": 100 * counts["surge"] / months},
    )
    return table.rename_axis("12-month median").reset_index()


# ------------------------------------------------------------------- behaviour over time
def repeat_counts(frame: pd.DataFrame, column: str) -> dict[str, float]:
    """Among consecutive months both above zero, how many hold exactly the same value."""
    values = series_matrix(frame, column).to_numpy(dtype="float64")
    before, after = values[:, :-1], values[:, 1:]
    both = (before > 0) & (after > 0)  # NaN compares False, so blanks drop out
    same = int((both & (before == after)).sum())
    pairs = int(both.sum())
    return {"same": same, "pairs": pairs, "share": same / pairs if pairs else float("nan")}


def surge_followups(frame: pd.DataFrame) -> pd.DataFrame:
    """Pair every surge with the next month of its series when that month is above zero.

    ``next_ratio`` divides the next month by the median the surge was judged against, so a high
    value means that the count stayed up rather than that the median moved.
    """
    following = to_long(series_matrix(frame, "x").shift(-1, axis=1), "next_x")
    surges = frame[frame["y"] == SURGE].set_index([*SERIES_KEY, "period"])
    joined = surges.join(following, how="left")
    joined = joined[joined["next_x"] > 0]
    return joined.assign(next_ratio=joined["next_x"] / joined["m12"]).reset_index()


def persistence_counts(frame: pd.DataFrame, labels: LabelsConfig) -> dict[str, float]:
    """Where the month after a surge falls against the surge month's own median."""
    ratio = surge_followups(frame)["next_ratio"]
    above = int((ratio > labels.upper_ratio).sum())
    under = int((ratio < labels.lower_ratio).sum())
    return {
        "followed": len(ratio),
        "still above": above,
        "back to usual": len(ratio) - above - under,
        "below usual": under,
        "share": above / len(ratio) if len(ratio) else float("nan"),
    }


def co_surging(frame: pd.DataFrame) -> pd.Series:
    """Stations surging together, for each medicine and month with at least one surge."""
    surges = frame[frame["y"] == SURGE]
    return surges.groupby(["medicine", "period"])["station_id"].nunique().rename("stations")


# ------------------------------------------------------------------------------- stations
def stations_without(stations: pd.DataFrame) -> pd.DataFrame:
    """List the stations that have no month of a level in a split.

    Args:
        stations: the pipeline's characterization table, one row per station.
    """
    rows = []
    for split in TARGET_SPLITS:
        for level in ("below_usual", "surge"):
            missing = stations.loc[stations[f"{split}_{level}"] == 0, "station_id"].tolist()
            rows.append(
                {
                    "split": split,
                    "level": level,
                    "stations without it": len(missing),
                    "station ids": ", ".join(missing),
                }
            )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ previous-month reference
def previous_level(frame: pd.DataFrame) -> pd.Series:
    """The level of the month before, aligned to ``frame``; missing when that month has none."""
    wide = series_matrix(frame.assign(y=frame["y"].astype("float64")), "y")
    before = to_long(wide.shift(1, axis=1), "previous")
    index = pd.MultiIndex.from_frame(frame[[*SERIES_KEY, "period"]])
    return pd.Series(before.reindex(index).to_numpy(), index=frame.index, name="previous")


def level_recalls(actual: pd.Series, predicted: pd.Series) -> pd.DataFrame:
    """Recall of each level: correct predictions over the months that truly have the level."""
    rows = []
    for code, name in enumerate(CLASS_NAMES):
        truly = actual == code
        correct = int((truly & (predicted == code)).sum())
        months = int(truly.sum())
        rows.append(
            {
                "level": name,
                "correct": correct,
                "months": months,
                "recall": correct / months if months else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def balanced_accuracy(recalls: pd.DataFrame) -> float:
    """Plain average of the recalls (levels that never occur are left out)."""
    return float(recalls["recall"].mean())


def previous_month_reference(frame: pd.DataFrame, split: str) -> pd.DataFrame:
    """Recalls in ``split`` when each month is predicted to repeat the level before it."""
    targets = targets_only(frame.assign(previous=previous_level(frame)))
    usable = targets[(targets["split"] == split) & targets["previous"].notna()]
    return level_recalls(usable["y"].astype("int64"), usable["previous"])
