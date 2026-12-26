"""Committed reference files agree with the config and the plan (T-DATA-05, T-DATA-14)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from ambagai.config.schema import DataConfig

ROOT = Path(__file__).resolve().parents[1]
GROUP_SIZES = {
    "Antihypertensives": 14,
    "Statins": 7,
    "Oral antidiabetics": 6,
    "Antiplatelets": 2,
    "Antianginals": 2,
}


def test_medicine_groups_cover_31_medicines_in_five_groups() -> None:
    groups = pd.read_csv(ROOT / DataConfig().medicine_groups_file)
    assert list(groups.columns) == ["medicine", "display_name", "group"]
    assert groups["medicine"].is_unique and len(groups) == 31
    assert groups["group"].value_counts().to_dict() == GROUP_SIZES
    captopril = groups.set_index("medicine").loc["Captorpil 25mg", "display_name"]
    assert captopril == "Captopril 25mg"


def test_year_rules_match_the_config_defaults() -> None:
    rules = yaml.safe_load((ROOT / "data/reference/year_rules.yaml").read_text())
    config = DataConfig()
    table = {(r["file"], r["band"]): r["use"] for r in rules["relabel"]}
    expected = {(m, b): y for m, bands in config.year_relabel.items() for b, y in bands.items()}
    expected[("Amlodipine 10mg", 2)] = config.amlodipine10_band2_year
    assert table == expected
    assert rules["month_misspellings"] == config.month_misspellings


def test_no_station_names_are_committed_as_reference_data() -> None:
    assert not (ROOT / "data/reference/station_ids.csv").exists() or not _tracked(
        "data/reference/station_ids.csv"
    )


def _tracked(path: str) -> bool:
    import subprocess

    result = subprocess.run(
        ["git", "ls-files", "--error-unmatch", path], cwd=ROOT, capture_output=True, check=False
    )
    return result.returncode == 0
