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


def class_shares(labelled: pd.DataFrame) -> pd.DataFrame:
    """Per split: labelled rows, count and share of each class, excluded months by reason."""
    rows = []
    for split in SPLITS:
        part = labelled[labelled["split"] == split]
        lab = part[part["y"].notna()]
        n = len(lab)
        row: dict[str, object] = {"split": split, "months": len(part), "labelled": n}
        for code, name in enumerate(CLASS_NAMES):
            count = int((lab["y"] == code).sum())
            row[f"{name}_n"] = count
            row[f"{name}_share"] = count / n if n else float("nan")
        for reason in EXCLUSION_REASONS:
            row[f"excluded_{reason}"] = int((part["label_reason"] == reason).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def characterize(labelled: pd.DataFrame, tiers: pd.DataFrame) -> pd.DataFrame:
    """The 47-row client characterization table (T-data-3)."""
    by_station = labelled.groupby("station_id")
    table = pd.DataFrame(
        {
            "records": by_station.size(),
            "zero_allocation_records": by_station["is_zero_allocation"].sum(),
            "zero_registered_records": by_station["is_zero_registered"].sum(),
            "registered_mean": by_station["registered"].mean(),
            "registered_median": by_station["registered"].median(),
            "registered_cv": by_station["registered"].std(ddof=0)
            / by_station["registered"].mean(),
            "medicines_supplied": labelled[labelled["allocation"] > 0]
            .groupby("station_id")["medicine"]
            .nunique(),
        }
    )
    table["zero_allocation_share"] = table["zero_allocation_records"] / table["records"]
    table["zero_registered_share"] = table["zero_registered_records"] / table["records"]
    targets = labelled[labelled["split"].isin(TARGET_SPLITS)]
    for split in TARGET_SPLITS:
        part = targets[targets["split"] == split]
        lab = part[part["y"].notna()]
        table[f"{split}_n"] = lab.groupby("station_id").size()
        for code, name in enumerate(CLASS_NAMES):
            table[f"{split}_{name}"] = lab[lab["y"] == code].groupby("station_id").size()
    for reason in EXCLUSION_REASONS:
        table[f"excluded_{reason}"] = (
            targets[targets["label_reason"] == reason].groupby("station_id").size()
        )
    table = table.fillna({c: 0 for c in table.columns if c.endswith(("_n", "_records"))})
    count_cols = [
        c
        for c in table.columns
        if c.endswith(("_n", "_records")) or c.startswith(("excluded_", "medicines_"))
        or any(c == f"{s}_{n}" for s in TARGET_SPLITS for n in CLASS_NAMES)
    ]
    table[count_cols] = table[count_cols].fillna(0).astype("int64")
    tier = tiers.set_index("station_id")["tier"]
    table.insert(0, "tier", tier.reindex(table.index))
    return table.reset_index()
