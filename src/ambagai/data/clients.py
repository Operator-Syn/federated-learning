"""Assemble the 47 per-station client datasets (plan chapter 05, stage 8).

Each station's training set is all its labelled training targets across medicines; n(s), the
number of training rows at station s, weights the station in Eq 3.6, 3.7 and 3.15. Validation and
test are also kept pooled, with ``station_id``, so per-station and per-tier metrics can be
computed from one table.

Layout under ``data/processed/clients/``::

    <station_id>/train.parquet, val.parquet, test.parquet
    pooled_val.parquet, pooled_test.parquet
    manifest.json            n(s) per station and the feature hash the files were built from
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ambagai.data.splits import TARGET_SPLITS


class ClientError(ValueError):
    """The client datasets break a plan requirement (47 stations, a training row each)."""


def client_sizes(flat: pd.DataFrame, station_ids: list[str]) -> pd.DataFrame:
    """Rows per station and split (zeros included), indexed by station_id."""
    counts = flat.groupby(["station_id", "split"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=station_ids, columns=list(TARGET_SPLITS), fill_value=0)
    return counts.astype("int64")


def write_clients(
    flat: pd.DataFrame, station_ids: list[str], out_dir: Path, feature_hash: str
) -> dict[str, object]:
    """Write every station folder and the pooled sets; return the manifest written."""
    sizes = client_sizes(flat, station_ids)
    empty = sizes.index[sizes["train"] == 0].tolist()
    if empty:
        raise ClientError(f"{len(empty)} stations have no training rows: {empty}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for station in station_ids:
        folder = out_dir / station
        folder.mkdir(exist_ok=True)
        rows = flat[flat["station_id"] == station]
        for split in TARGET_SPLITS:
            rows[rows["split"] == split].reset_index(drop=True).to_parquet(
                folder / f"{split}.parquet", index=False
            )
    for split in ("val", "test"):
        pooled = flat[flat["split"] == split].reset_index(drop=True)
        pooled.to_parquet(out_dir / f"pooled_{split}.parquet", index=False)
    manifest: dict[str, object] = {
        "feature_hash": feature_hash,
        "n_clients": len(station_ids),
        "n_train": {str(station): int(n) for station, n in sizes["train"].to_dict().items()},
        "rows": {split: int(sizes[split].sum()) for split in TARGET_SPLITS},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
