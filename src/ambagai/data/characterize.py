"""Per-station characterization table and class shares (Ch3 3.3.3 and 3.5, RQ2).

T-data-3 has one row per station: tier and zero-allocation share (records with allocation exactly
0 over all its records in the window), zero registered-count share, mean, median and coefficient
of variation of the registered count P (standard deviation over mean, population form, over the
window's numeric P), medicines supplied at least once (allocation above 0), usable labelled rows
per target split, the demand-level counts per split and the excluded target months by reason.

T-data-2 has the class shares per split and the excluded months per split by reason, which Ch3
3.5 asks for before any comparison is run.
"""

from __future__ import annotations

import pandas as pd

from ambagai.data.labels import CLASS_NAMES, REASONS
from ambagai.data.splits import SPLITS, TARGET_SPLITS

EXCLUSION_REASONS = tuple(reason for reason in REASONS if reason != "labelled")


def _class_share_row(split: str, part: pd.DataFrame) -> dict[str, object]:
    """Summarise one split for T-data-2: months, labelled months, classes and exclusions.

    Each class share is its count over the labelled months of the split:

        share(c) = n(c) / labelled

    With 2,000 labelled months of which 300 are surge, the surge share is 300 / 2000 = 0.15.

    Args:
        split: the split name.
        part: the labelled records of that split.

    Returns:
        One row: ``split``, ``months``, ``labelled``, ``<class>_n`` and ``<class>_share`` per
        class (share NaN when nothing is labelled) and ``excluded_<reason>`` per reason.
    """
    lab = part[part["y"].notna()]
    n = len(lab)
    row: dict[str, object] = {"split": split, "months": len(part), "labelled": n}
    for code, name in enumerate(CLASS_NAMES):
        count = int((lab["y"] == code).sum())
        row[f"{name}_n"] = count
        row[f"{name}_share"] = count / n if n else float("nan")
    for reason in EXCLUSION_REASONS:
        row[f"excluded_{reason}"] = int((part["label_reason"] == reason).sum())
    return row


def class_shares(labelled: pd.DataFrame) -> pd.DataFrame:
    """Per split: labelled rows, count and share of each class, excluded months by reason.

    Args:
        labelled: the labelled records with ``split``, ``y`` and ``label_reason``.

    Returns:
        One row per split in :data:`SPLITS` order (history included), columns as in
        :func:`_class_share_row`.
    """
    return pd.DataFrame(
        [_class_share_row(split, labelled[labelled["split"] == split]) for split in SPLITS]
    )


def _station_summary(labelled: pd.DataFrame) -> pd.DataFrame:
    """Build the per-station record counts, registered-count statistics and supply shares.

    The coefficient of variation uses the population standard deviation:

        cv = std(P, ddof = 0) / mean(P)

    With P values 10, 20 and 30: mean = 20, std = sqrt((100 + 0 + 100) / 3) = 8.16, cv = 0.41.
    Each share is a record count over all the station's records, for example 50 zero-allocation
    records out of 600 give 50 / 600 = 0.083. Pandas skips blank P in the mean, median and std.

    Args:
        labelled: the labelled records of the whole window.

    Returns:
        A table indexed by ``station_id`` with ``records``, ``zero_allocation_records``,
        ``zero_registered_records``, ``registered_mean``, ``registered_median``,
        ``registered_cv``, ``medicines_supplied`` (NaN for a station never supplied),
        ``zero_allocation_share`` and ``zero_registered_share``, in that order.
    """
    by_station = labelled.groupby("station_id")
    registered = by_station["registered"]
    table = pd.DataFrame(
        {
            "records": by_station.size(),
            "zero_allocation_records": by_station["is_zero_allocation"].sum(),
            "zero_registered_records": by_station["is_zero_registered"].sum(),
            "registered_mean": registered.mean(),
            "registered_median": registered.median(),
            "registered_cv": registered.std(ddof=0) / registered.mean(),
            # Distinct medicines with at least one month of allocation above 0.
            "medicines_supplied": labelled[labelled["allocation"] > 0]
            .groupby("station_id")["medicine"]
            .nunique(),
        }
    )
    table["zero_allocation_share"] = table["zero_allocation_records"] / table["records"]
    table["zero_registered_share"] = table["zero_registered_records"] / table["records"]
    return table


def _split_label_counts(targets: pd.DataFrame) -> dict[str, pd.Series]:
    """Count labelled target months per station: per split, then per class within the split.

    Args:
        targets: the labelled records whose split is a target split.

    Returns:
        Columns in output order: ``<split>_n`` then ``<split>_<class>`` for each split in
        :data:`TARGET_SPLITS`. Each Series is indexed by ``station_id`` and lists only stations
        with at least one such month.
    """
    columns: dict[str, pd.Series] = {}
    for split in TARGET_SPLITS:
        part = targets[targets["split"] == split]
        lab = part[part["y"].notna()]
        columns[f"{split}_n"] = lab.groupby("station_id").size()
        for code, name in enumerate(CLASS_NAMES):
            columns[f"{split}_{name}"] = lab[lab["y"] == code].groupby("station_id").size()
    return columns


def _exclusion_counts(targets: pd.DataFrame) -> dict[str, pd.Series]:
    """Count unlabelled target months per station by reason.

    Args:
        targets: the labelled records whose split is a target split.

    Returns:
        ``excluded_<reason>`` for each reason in :data:`EXCLUSION_REASONS`, indexed by
        ``station_id`` and listing only stations with at least one such month.
    """
    return {
        f"excluded_{reason}": targets[targets["label_reason"] == reason]
        .groupby("station_id")
        .size()
        for reason in EXCLUSION_REASONS
    }


def _as_counts(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Turn count columns into int64, with 0 where a station had nothing to count.

    A station missing from a grouped count shows NaN after the index alignment, which also makes
    the column float; it really means zero months, so NaN becomes 0 and the column int64.

    Args:
        table: the characterization table.
        columns: the count columns to fix.

    Returns:
        The same table, changed in place and returned for chaining.
    """
    table[columns] = table[columns].fillna(0).astype("int64")
    return table


def characterize(labelled: pd.DataFrame, tiers: pd.DataFrame) -> pd.DataFrame:
    """Build the 47-row client characterization table (T-data-3).

    Args:
        labelled: the labelled records with ``split``, ``y``, ``label_reason``, ``registered``,
            ``allocation``, ``is_zero_allocation`` and ``is_zero_registered``.
        tiers: output of ``assign_tiers_by_records`` with ``station_id`` and ``tier``.

    Returns:
        One row per station: ``station_id``, ``tier``, the columns of :func:`_station_summary`,
        the per-split label counts and the exclusion counts; every count is int64.
    """
    table = _station_summary(labelled)
    targets = labelled[labelled["split"].isin(TARGET_SPLITS)]
    added = {**_split_label_counts(targets), **_exclusion_counts(targets)}
    # Assigning a Series aligns it on station_id, so stations it lacks get NaN for now.
    for name, counts in added.items():
        table[name] = counts
    count_columns = [
        "records",
        "zero_allocation_records",
        "zero_registered_records",
        "medicines_supplied",
        *added,
    ]
    table = _as_counts(table, count_columns)
    tier = tiers.set_index("station_id")["tier"]
    table.insert(0, "tier", tier.reindex(table.index))
    return table.reset_index()
