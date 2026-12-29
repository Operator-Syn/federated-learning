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
from typing import Any

import pandas as pd

from ambagai.data.splits import TARGET_SPLITS

# Splits that are also written as one pooled table across stations (scoring sets only).
_POOLED_SPLITS = ("val", "test")


class ClientError(ValueError):
    """The client datasets break a plan requirement (47 stations, a training row each)."""


def client_sizes(flat: pd.DataFrame, station_ids: list[str]) -> pd.DataFrame:
    """Count rows per station and target split, zeros included.

    Args:
        flat: the flat feature table with ``station_id`` and ``split`` columns.
        station_ids: every station, in the order the rows should follow.

    Returns:
        An int64 table indexed by ``station_id`` with one column per split in
        :data:`TARGET_SPLITS`; a station or split with no rows shows 0.
    """
    counts = flat.groupby(["station_id", "split"]).size().unstack(fill_value=0)
    # Reindexing adds stations and splits with no rows at all, so the table is always 47 x 3.
    counts = counts.reindex(index=station_ids, columns=list(TARGET_SPLITS), fill_value=0)
    return counts.astype("int64")


def _require_training_rows(sizes: pd.DataFrame) -> None:
    """Check that every station has at least one training row (plan 05, "Splits and clients").

    A station with n(s) = 0 would get zero weight in Eq 3.6, so it could never take part.

    Args:
        sizes: output of :func:`client_sizes`.

    Raises:
        ClientError: when one or more stations have no training rows; the message lists them.
    """
    empty = sizes.index[sizes["train"] == 0].tolist()
    if empty:
        raise ClientError(f"{len(empty)} stations have no training rows: {empty}")


def _write_station_files(flat: pd.DataFrame, station_ids: list[str], out_dir: Path) -> None:
    """Write ``<station_id>/{train,val,test}.parquet`` for every station.

    Args:
        flat: the flat feature table.
        station_ids: every station; each gets a folder even if a split is empty.
        out_dir: the clients folder (created by the caller).
    """
    for station in station_ids:
        folder = out_dir / station
        folder.mkdir(exist_ok=True)
        rows = flat[flat["station_id"] == station]
        for split in TARGET_SPLITS:
            # A fresh 0..n-1 index so each file stands on its own.
            rows[rows["split"] == split].reset_index(drop=True).to_parquet(
                folder / f"{split}.parquet", index=False
            )


def _write_pooled(flat: pd.DataFrame, out_dir: Path) -> None:
    """Write ``pooled_val.parquet`` and ``pooled_test.parquet`` (all stations, ``station_id`` kept).

    Args:
        flat: the flat feature table.
        out_dir: the clients folder.
    """
    for split in _POOLED_SPLITS:
        pooled = flat[flat["split"] == split].reset_index(drop=True)
        pooled.to_parquet(out_dir / f"pooled_{split}.parquet", index=False)


def _client_manifest(
    sizes: pd.DataFrame, station_ids: list[str], feature_hash: str
) -> dict[str, object]:
    """Build the manifest: feature hash, client count, n(s) per station and rows per split.

    Args:
        sizes: output of :func:`client_sizes`.
        station_ids: every station.
        feature_hash: hash of the feature table the files come from.

    Returns:
        The manifest as a JSON-ready dict.
    """
    return {
        "feature_hash": feature_hash,
        "n_clients": len(station_ids),
        "n_train": {str(station): int(n) for station, n in sizes["train"].to_dict().items()},
        "rows": {split: int(sizes[split].sum()) for split in TARGET_SPLITS},
    }


def write_clients(
    flat: pd.DataFrame, station_ids: list[str], out_dir: Path, feature_hash: str
) -> dict[str, Any]:
    """Write every station folder and the pooled sets; return the manifest written.

    Args:
        flat: the flat feature table (target rows only) with ``station_id`` and ``split``.
        station_ids: every station, in order.
        out_dir: the clients folder, ``data/processed/clients``.
        feature_hash: hash of the feature table, stored in the manifest.

    Returns:
        The manifest dict, also written to ``out_dir/manifest.json``.

    Raises:
        ClientError: when a station has no training rows (nothing is written then).
    """
    sizes = client_sizes(flat, station_ids)
    # Check before touching the disk, so a failed build leaves no half-written folders.
    _require_training_rows(sizes)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_station_files(flat, station_ids, out_dir)
    _write_pooled(flat, out_dir)
    manifest = _client_manifest(sizes, station_ids, feature_hash)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
