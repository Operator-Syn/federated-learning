"""Committed reference files agree with the config and the plan (T-DATA-05, T-DATA-14)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd
import yaml

from ambagai.config.schema import DataConfig

ROOT = Path(__file__).resolve().parents[1]  # the repository root, one level above tests/
# group sizes from the therapeutic groups table in plan 05; they add up to 31 medicines
GROUP_SIZES = {
    "Antihypertensives": 14,
    "Statins": 7,
    "Oral antidiabetics": 6,
    "Antiplatelets": 2,
    "Antianginals": 2,
}


def test_medicine_groups_cover_31_medicines_in_five_groups() -> None:
    """``medicine_groups.csv`` lists each of the 31 medicines once, in the five plan 05 groups.

    T-DATA-14: the file has the columns ``medicine``, ``display_name`` and ``group`` (plus
    ``label_aliases``, the other labels a workbook may use for the medicine), the group
    sizes match the plan table (14 + 7 + 6 + 2 + 2 = 31), and the display names fix the
    ``Captorpil`` spelling and the "Clonidine 150mg" typo (150 mcg, Yash Dec 26) that the file
    names keep as medicine keys.
    """
    groups = pd.read_csv(ROOT / DataConfig().medicine_groups_file)
    assert list(groups.columns) == ["medicine", "display_name", "group", "label_aliases"]
    assert groups["medicine"].is_unique and len(groups) == 31
    assert groups["group"].value_counts().to_dict() == GROUP_SIZES
    captopril = groups.set_index("medicine").loc["Captorpil 25mg", "display_name"]
    assert captopril == "Captopril 25mg"
    clonidine = groups.set_index("medicine").loc["Clonidine 150mg", "display_name"]
    assert clonidine == "Clonidine 150mcg"


def test_year_rules_match_the_config_defaults() -> None:
    """``year_rules.yaml`` holds the same relabels and misspellings as the config defaults.

    T-DATA-05: the YAML is the human-readable record of plan 05 section 3, and the config is what
    the code uses, so the two must not drift. The config keeps the Amlodipine 10mg band 2 year in
    its own field, so it is added to the expected table before comparing.
    """
    rules = yaml.safe_load((ROOT / "data/reference/year_rules.yaml").read_text())
    config = DataConfig()
    # (file, band) -> year from the YAML, and the same shape built from the config
    table = {(r["file"], r["band"]): r["use"] for r in rules["relabel"]}
    expected = {(m, b): y for m, bands in config.year_relabel.items() for b, y in bands.items()}
    expected[("Amlodipine 10mg", 2)] = config.amlodipine10_band2_year
    assert table == expected
    assert rules["month_misspellings"] == config.month_misspellings


def test_no_station_names_are_committed_as_reference_data() -> None:
    """The station id map, which holds partner station names, is never tracked by git.

    AGENTS.md and plan 05 section 2: station names are partner data and stay out of commits. The
    file may exist locally (the build writes it) as long as git does not track it.
    """
    assert not (ROOT / "data/reference/station_ids.csv").exists() or not _tracked(
        "data/reference/station_ids.csv"
    )


def _tracked(path: str) -> bool:
    """Return whether git tracks ``path`` in the repository at ``ROOT``.

    ``git ls-files --error-unmatch`` exits with 0 only for a tracked path, so the exit code is the
    answer; ``check=False`` keeps a non-zero exit from raising.

    Args:
        path: Path relative to the repository root.

    Returns:
        True when the path is tracked.
    """
    result = subprocess.run(
        ["git", "ls-files", "--error-unmatch", path], cwd=ROOT, capture_output=True, check=False
    )
    return result.returncode == 0
