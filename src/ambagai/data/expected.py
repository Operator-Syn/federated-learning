"""Expected values for the data checks (plan chapter 05, "Expected counts").

Every reference value the cleaning log compares against lives here, grouped by build stage, so a
change to the delivered workbooks or to the Ch3 rules shows up as an edit to this one file. The
values describe the delivered workbooks under the Ch3 default rules; ``ambagai.data.checks``
decides when each one applies and logs it as skipped otherwise.

Nothing here computes anything. The source labels (``APPENDIX`` and the two reference files)
are the text written in the ``source`` column of the log.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "ALLOCATION_POSITIVE_SHARE",
    "AMLODIPINE_FIRST_MONTH",
    "APPENDIX",
    "ASPIRIN_LAST_MONTH",
    "DEFAULT_2025_EXCLUSIONS",
    "DEFAULT_LABEL_KEY",
    "DEFAULT_LOOKBACK_MONTHS",
    "DEFAULT_LOWER_RATIO",
    "DEFAULT_TIER_SIZES",
    "DEFAULT_UPPER_RATIO",
    "LABEL_REFERENCES",
    "N_MEDICINES",
    "N_STATIONS",
    "RAW_BLOCKS",
    "RAW_BY_HEADER_YEAR",
    "RAW_CELLS",
    "REFERENCE_CH1",
    "REFERENCE_LABELS",
    "STATIONS_FEW_BELOW_USUAL",
    "STATIONS_NO_BELOW_USUAL",
    "TELMISARTAN_BLANK_CELLS",
    "TIER_RANGES",
    "TIER_SUPPLIED",
    "WINDOW",
    "ZERO_ALLOCATION_RECORDS_SPREAD",
    "ZERO_SHARE_SPREAD",
    "LabelReference",
]

# ------------------------------------------------------------------------------ source labels
APPENDIX = "App A"
REFERENCE_LABELS = "reference/ch3_labels_now_output.txt"
REFERENCE_CH1 = "reference/data-check-outputs/ch1_class_shares.txt"

# --------------------------------------------------------------------------------- raw stage
# Appendix A: 753 blocks of 47 station rows each hold 35,391 cells across the three header years
RAW_BLOCKS, RAW_CELLS = 753, 35_391
RAW_BY_HEADER_YEAR = {2024: 18_048, 2025: 16_215, 2026: 1_128}
N_MEDICINES, N_STATIONS = 31, 47

# ------------------------------------------------------------------------------ window stage
# Appendix A counts of the cleaned window table, in the order the log lists them
WINDOW = {
    "window blocks": 729,
    "window cells": 34_263,
    "stations": N_STATIONS,
    "medicines": N_MEDICINES,
    "distributed numeric": 31_934,
    "distributed Out of Stock": 2_326,
    "distributed Refused": 3,
    "Out of Stock with positive allocation": 2_323,
    "allocation numeric": 34_263,
    "allocation positive": 24_350,
    "distributed equals allocation (both numeric)": 31_888,
    "both numeric (distributed, allocation)": 31_934,
    "registered zero where allocation zero": 9_880,
    "allocation zero": 9_913,
    "registered numeric": 34_213,
    "registered positive": 24_317,
    "blank or non-numeric registered": 50,
}
# Appendix A: share of window cells with a positive allocation, in percent
ALLOCATION_POSITIVE_SHARE = 71.1
# Ch3 Table 3.1: the two medicines whose series does not cover the whole window
ASPIRIN_LAST_MONTH = "2025-09"
AMLODIPINE_FIRST_MONTH = "2025-01"
# plan 05: the flagged Telmisartan 40mg 2025-10 block is blank for every one of the 47 stations
TELMISARTAN_BLANK_CELLS = 47

# ------------------------------------------------------------------------------- tier stage
# Ch3 3.3.4: per tier, (lowest zero share %, highest zero share %, stations)
TIER_RANGES = {"high": (6.4, 18.0, 16), "medium": (18.2, 25.4, 15), "low": (27.7, 91.6, 16)}
# Table 3.2: pooled supplied share per tier
TIER_SUPPLIED = {"high": 0.878, "medium": 0.791, "low": 0.469}
# the tier sizes the two references above assume (high, medium, low)
DEFAULT_TIER_SIZES = (16, 15, 16)
# App A and noniid.txt: station zero-allocation share min, median and max, in percent
ZERO_SHARE_SPREAD = (6.4, 20.3, 91.6)
# Ch1 1.2: fewest and most of the 729 records with no allocation at one station
ZERO_ALLOCATION_RECORDS_SPREAD = (47, 668)


# ------------------------------------------------------------------------------ label stage
@dataclass(frozen=True)
class LabelReference:
    """A reference row: labelled targets per split and n(s) min/median/max.

    Attributes:
        train: Labelled training months.
        val: Labelled validation months.
        test: Labelled test months.
        history: Labelled 2024 history months, or None when the reference gives none.
        n_train: Training rows per station as (min, median, max).
        train_shares: Training class shares below usual, usual and surge in percent, or None.
    """

    train: int
    val: int
    test: int
    history: int | None
    n_train: tuple[int, float, int]
    train_shares: tuple[float, float, float] | None = None  # below, usual, surge (%)


# keyed by (labels.series, labels.min_positive_history, labels.zero_current)
LABEL_REFERENCES: dict[tuple[str, int, str], LabelReference] = {
    ("registered", 6, "exclude"): LabelReference(
        8_009, 2_058, 2_066, 5_459, (18, 191, 231), (1.5, 84.8, 13.7)
    ),
    ("allocation", 6, "exclude"): LabelReference(
        8_013, 2_094, 2_068, 5_453, (18, 192, 231), (1.1, 90.0, 8.8)
    ),
    ("registered", 1, "exclude"): LabelReference(
        8_508, 2_120, 2_115, 10_425, (23, 201, 237), (1.6, 85.2, 13.2)
    ),
    ("registered", 1, "label"): LabelReference(
        8_762, 2_171, 2_171, 10_494, (31, 205, 239), (4.4, 82.7, 12.9)
    ),
}
# the label variant the Ch1 references below were computed for
DEFAULT_LABEL_KEY = ("registered", 6, "exclude")
# the label settings every reference row assumes: 12-month lookback, cut-offs 0.7 and 1.5
DEFAULT_LOOKBACK_MONTHS = 12
DEFAULT_LOWER_RATIO, DEFAULT_UPPER_RATIO = 0.7, 1.5
# Ch1: 2025 months without a label, per reason (default variant)
DEFAULT_2025_EXCLUSIONS = {"zero_excluded": 4_428, "no_history": 733, "blank_current": 49}
# Ch1: stations with no below-usual month, over the 2025 months and over training months only
STATIONS_NO_BELOW_USUAL = (10, 14)
# Ch1: stations with fewer than five below-usual months in 2025
STATIONS_FEW_BELOW_USUAL = 31
