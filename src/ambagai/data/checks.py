"""Count assertions and data-quality checks (plan chapter 05, stage 10).

Every check is recorded, including checks that found nothing, and the build stops when any
assertion fails (agent rule 7). A check either compares a found value with the expected value
from plan 05 "Expected counts", or only records a finding (``expected`` is None).

Expected counts describe the delivered workbooks under the Ch3 rules. Window counts are asserted
only when the ``data`` config is the default one (another relabel choice changes them by design);
label counts are asserted only for the label variants that have a reference row in
``docs/plan/reference/ch3_labels_now_output.txt``. A skipped assertion is logged as skipped.

Each public ``check_*`` function covers one stage of the build and only decides which checks run
and in which order. The private helpers under it each record one check or one small group of
checks that share their inputs, so the order of the cleaning log can be read off the stage
function from top to bottom.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import cast

import pandas as pd

from ambagai.config.schema import DataConfig, LabelsConfig, TiersConfig
from ambagai.data.labels import CLASS_NAMES

PASS, FAIL, INFO, SKIP = "pass", "fail", "info", "skipped"


class DataCheckError(RuntimeError):
    """At least one expected count did not match; the message lists every failure."""


@dataclass
class Check:
    """One check: what was looked for, what was expected and what was found.

    Attributes:
        stage: Build stage the check belongs to (``ingest``, ``window``, ``labels`` and so on).
        name: Short description of what was counted or compared.
        expected: Reference value, or None for a finding that is only recorded.
        found: Value computed from this build, or None for a skipped assertion.
        status: One of ``PASS``, ``FAIL``, ``INFO`` or ``SKIP``.
        source: Where the expected value comes from (plan section, Ch3 table, reference file).
        note: Free-text remark, or the reason an assertion was skipped.
    """

    stage: str
    name: str
    expected: object
    found: object
    status: str
    source: str = ""
    note: str = ""


@dataclass
class CheckLog:
    """The cleaning log: every check of a build, in order.

    Attributes:
        checks: The recorded checks in the order they ran.
    """

    checks: list[Check] = field(default_factory=list)

    def expect(
        self,
        stage: str,
        name: str,
        expected: object,
        found: object,
        source: str = "",
        compare: Callable[[object, object], bool] | None = None,
        note: str = "",
    ) -> Check:
        """Record an assertion that passes when ``found`` matches ``expected``.

        Args:
            stage: Build stage of the check.
            name: What was counted or compared.
            expected: Reference value.
            found: Value from this build.
            source: Where the reference value comes from.
            compare: ``compare(expected, found)`` returns True on a match; equality when None.
            note: Free-text remark.

        Returns:
            The recorded check, with status ``PASS`` or ``FAIL``.
        """
        same = compare(expected, found) if compare else expected == found
        check = Check(stage, name, expected, found, PASS if same else FAIL, source, note)
        self.checks.append(check)
        return check

    def info(self, stage: str, name: str, found: object, note: str = "") -> Check:
        """Record a finding with no expected value (it still appears when it is empty).

        Args:
            stage: Build stage of the finding.
            name: What was looked at.
            found: What was found (an empty list or dict when nothing was found).
            note: Free-text remark.

        Returns:
            The recorded check, with status ``INFO``.
        """
        check = Check(stage, name, None, found, INFO, "", note)
        self.checks.append(check)
        return check

    def skip(self, stage: str, name: str, expected: object, why: str, source: str = "") -> Check:
        """Record an assertion that does not apply to this config.

        Args:
            stage: Build stage of the check.
            name: What would have been compared.
            expected: The reference value that was not checked.
            why: Reason the assertion does not apply (stored as the note).
            source: Where the reference value comes from.

        Returns:
            The recorded check, with status ``SKIP`` and no found value.
        """
        check = Check(stage, name, expected, None, SKIP, source, why)
        self.checks.append(check)
        return check

    @property
    def failures(self) -> list[Check]:
        """The failed assertions, in the order they were recorded."""
        return [c for c in self.checks if c.status == FAIL]

    def raise_if_failed(self) -> None:
        """Stop the build when any assertion failed.

        Raises:
            DataCheckError: At least one check failed; the message gives the number of failures
                and one line per failure with its stage, name, expected and found value.
        """
        if self.failures:
            lines = [_failure_line(c) for c in self.failures]
            raise DataCheckError(
                f"{len(lines)} data check(s) failed (see the cleaning log):\n" + "\n".join(lines)
            )

    def counts(self) -> dict[str, int]:
        """Number of checks per status.

        Returns:
            A dict with the keys ``PASS``, ``FAIL``, ``INFO`` and ``SKIP`` (always all four, in
            that order, so the JSON log has a fixed shape).
        """
        out = {PASS: 0, FAIL: 0, INFO: 0, SKIP: 0}
        for check in self.checks:
            out[check.status] += 1
        return out

    def to_json(self, path: Path) -> None:
        """Write the log as JSON: the status counts and every check as a dict.

        Tuples become lists, and values that JSON cannot hold (numpy scalars, for example) are
        written through ``str``.

        Args:
            path: File to write (``cleaning_log.json``).
        """
        payload = {"counts": self.counts(), "checks": [asdict(c) for c in self.checks]}
        path.write_text(json.dumps(payload, indent=2, default=str) + "\n")

    def to_markdown(self, path: Path) -> None:
        """Write the log as a Markdown page: a one-line summary and a table of every check.

        Args:
            path: File to write (``cleaning_log.md``).
        """
        lines = [*_markdown_header(self.counts()), *(_markdown_row(c) for c in self.checks)]
        path.write_text("\n".join(lines) + "\n")


def _failure_line(check: Check) -> str:
    """One line of the failure message: ``stage: name: expected X, found Y``."""
    return f"{check.stage}: {check.name}: expected {check.expected}, found {check.found}"


def _markdown_header(counts: dict[str, int]) -> list[str]:
    """Title, summary sentence and table header of the Markdown log.

    Args:
        counts: Number of checks per status, from ``CheckLog.counts``.

    Returns:
        The lines that come before the first table row.
    """
    return [
        "# Data build cleaning log",
        "",
        f"{counts[PASS]} checks passed, {counts[FAIL]} failed, {counts[INFO]} findings "
        f"recorded and {counts[SKIP]} skipped. Every check is listed, including the ones "
        "that found nothing.",
        "",
        "| stage | check | expected | found | status | source | note |",
        "|---|---|---|---|---|---|---|",
    ]


def _markdown_row(check: Check) -> str:
    """One table row of the Markdown log.

    A ``|`` inside a cell would end the cell early, so it is written as ``/``.

    Args:
        check: The check to show.

    Returns:
        The row, starting and ending with ``|``.
    """
    cells = [
        check.stage,
        check.name,
        _fmt(check.expected),
        _fmt(check.found),
        check.status,
        check.source,
        check.note,
    ]
    return "| " + " | ".join(cell.replace("|", "/") for cell in cells) + " |"


def _fmt(value: object) -> str:
    """Format a value for a Markdown cell.

    None becomes an empty cell. A float is written with at most four decimals and no trailing
    zeros, so 0.878 stays ``0.878``, 71.1 is ``71.1`` and 2.0 is ``2``. Anything else goes
    through ``str``.

    Args:
        value: The expected or found value of a check.

    Returns:
        The cell text.
    """
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def _round1(value: float) -> float:
    """Turn a share into a percentage with one decimal.

        percent = round(100 x share, 1)

    A share of 0.71067 gives 100 x 0.71067 = 71.067, which rounds to 71.1.

    Args:
        value: A share between 0 and 1.

    Returns:
        The percentage, rounded to one decimal place.
    """
    return round(100 * value, 1)


def _join_key(key: object) -> str:
    """Join the parts of a pandas group key with spaces (``("Aspirin 80mg", "2025-10")``)."""
    return " ".join(str(part) for part in cast(tuple[object, ...], key))


_PATH_FIELDS = {"raw_dir", "medicine_groups_file"}


def default_data_rules(data: DataConfig) -> bool:
    """True when the data config applies the Ch3 rules (where the files live does not matter).

    Args:
        data: The ``data`` section of the build config.

    Returns:
        True when every field except the two file locations equals the default ``DataConfig``.
    """
    return data.model_dump(exclude=_PATH_FIELDS) == DataConfig().model_dump(exclude=_PATH_FIELDS)


APPENDIX = "App A"
REFERENCE_LABELS = "reference/ch3_labels_now_output.txt"
REFERENCE_CH1 = "reference/data-check-outputs/ch1_class_shares.txt"

# --------------------------------------------------------------------------------- raw stage
RAW_BLOCKS, RAW_CELLS = 753, 35_391
RAW_BY_HEADER_YEAR = {2024: 18_048, 2025: 16_215, 2026: 1_128}
N_MEDICINES, N_STATIONS = 31, 47

_INGEST = "ingest"
_BLOCK_KEYS = ["medicine", "sheet", "band", "position", "row0", "col0"]


def check_raw(
    log: CheckLog,
    cells: pd.DataFrame,
    file_hashes: dict[str, str],
    manifest: dict[str, object] | None,
) -> None:
    """Raw cell table: blocks, cells, header years, 47 rows per block, file hashes.

    Args:
        log: The cleaning log to add to.
        cells: The raw cell table from ingestion (all years, before the window cut).
        file_hashes: SHA-256 of each workbook, keyed by medicine.
        manifest: Parsed ``data/lrd-manifest.json``, or None when the file is missing.
    """
    _check_raw_counts(log, cells, file_hashes)
    _record_stock_balance(log, cells)
    _check_manifest(log, file_hashes, manifest)


def _check_raw_counts(log: CheckLog, cells: pd.DataFrame, file_hashes: dict[str, str]) -> None:
    """Assert the Appendix A raw counts: workbooks, blocks, cells and cells per header year.

    A block is one (medicine, sheet, band, position, row0, col0) group; plan 05 section 1 says
    every block lists all 47 stations.

    Args:
        log: The cleaning log to add to.
        cells: The raw cell table.
        file_hashes: SHA-256 of each workbook (one entry per workbook read).
    """
    blocks = cells.groupby(_BLOCK_KEYS).size()
    log.expect(_INGEST, "workbooks", N_MEDICINES, len(file_hashes), APPENDIX)
    log.expect(_INGEST, "raw blocks", RAW_BLOCKS, int(len(blocks)), APPENDIX)
    log.expect(_INGEST, "raw cells", RAW_CELLS, int(len(cells)), APPENDIX)
    log.expect(_INGEST, "blocks without 47 stations", 0, int((blocks != N_STATIONS).sum()), "05")
    log.expect(
        _INGEST, "raw cells by header year", RAW_BY_HEADER_YEAR, _header_years(cells), APPENDIX
    )


def _header_years(cells: pd.DataFrame) -> dict[int, int]:
    """Count raw cells per header year, read from the last word of the header (``May 2025``).

    Args:
        cells: The raw cell table with its ``header`` column.

    Returns:
        Cells per year, sorted by year.
    """
    years = cells["header"].str.split().str[-1].astype(int).value_counts().to_dict()
    return cast(dict[int, int], dict(sorted(years.items())))


def _record_stock_balance(log: CheckLog, cells: pd.DataFrame) -> None:
    """Record how many Stock Balance cells hold a value (the column is expected to be blank).

    Args:
        log: The cleaning log to add to.
        cells: The raw cell table with its ``stock_balance_raw`` column.
    """
    log.info(
        _INGEST,
        "stock balance cells with a value",
        int(cells["stock_balance_raw"].notna().sum()),
        "the Stock Balance column (block offset +8) is blank throughout",
    )


def _check_manifest(
    log: CheckLog, file_hashes: dict[str, str], manifest: dict[str, object] | None
) -> None:
    """Assert that every workbook hash is listed in ``data/lrd-manifest.json``.

    Args:
        log: The cleaning log to add to.
        file_hashes: SHA-256 of each workbook, keyed by medicine.
        manifest: The parsed manifest, or None (the check is then logged as skipped).
    """
    if manifest is None:
        log.skip(
            _INGEST,
            "workbook hashes match data/lrd-manifest.json",
            N_MEDICINES,
            "no manifest found",
        )
        return
    # the manifest lists one {"sha256": ...} entry per delivered workbook
    files = cast(list[dict[str, str]], manifest.get("files", []))
    listed = {f["sha256"] for f in files}
    unknown = sorted(m for m, h in file_hashes.items() if h not in listed)
    log.expect(_INGEST, "workbooks not in data/lrd-manifest.json", [], unknown, "manifest")


# ------------------------------------------------------------------------------ window stage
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

_RELABEL, _WINDOW = "relabel", "window"


def window_counts(window: pd.DataFrame) -> dict[str, int]:
    """The plan 05 counts that describe the window table.

    Args:
        window: The cleaned window table (one row per station, medicine and month).

    Returns:
        One count per key of ``WINDOW``, in the same order.
    """
    both = window["allocation"].notna() & window["distributed"].notna()
    zero_alloc = window["allocation"] == 0
    return {
        "window blocks": int(window.groupby(["medicine", "period"]).ngroups),
        "window cells": len(window),
        "stations": int(window["station_id"].nunique()),
        "medicines": int(window["medicine"].nunique()),
        "distributed numeric": int(window["distributed"].notna().sum()),
        "distributed Out of Stock": int(window["out_of_stock"].sum()),
        "distributed Refused": int(window["refused"].sum()),
        "Out of Stock with positive allocation": int(
            (window["out_of_stock"] & (window["allocation"] > 0)).sum()
        ),
        "allocation numeric": int(window["allocation"].notna().sum()),
        "allocation positive": int((window["allocation"] > 0).sum()),
        "distributed equals allocation (both numeric)": int(
            (both & (window["allocation"] == window["distributed"])).sum()
        ),
        "both numeric (distributed, allocation)": int(both.sum()),
        "registered zero where allocation zero": int(
            (zero_alloc & (window["registered"] == 0)).sum()
        ),
        "allocation zero": int(zero_alloc.sum()),
        "registered numeric": int(window["registered"].notna().sum()),
        "registered positive": int((window["registered"] > 0).sum()),
        "blank or non-numeric registered": int(window["registered"].isna().sum()),
    }


def check_window(
    log: CheckLog, relabelled: pd.DataFrame, window: pd.DataFrame, data: DataConfig
) -> None:
    """Window counts, relabels, misspellings, artefacts and month coverage.

    The reference values hold for the Ch3 default data rules only, so under another data config
    the window counts are logged as skipped and the other reference checks are left out.

    Args:
        log: The cleaning log to add to.
        relabelled: The cell table after the month and year relabels, before the window cut.
        window: The cleaned window table.
        data: The ``data`` section of the build config.
    """
    default = default_data_rules(data)
    _record_relabels(log, relabelled)
    found = window_counts(window)
    _check_window_counts(log, found, default)
    if default:
        _check_allocation_share(log, found)
        _check_month_coverage(log, window)
    _record_blank_registered(log, window)
    if default:
        _check_telmisartan_blank(log, window)
    _record_metformin_copy(log, window)


def _record_relabels(log: CheckLog, relabelled: pd.DataFrame) -> None:
    """Assert no header-month mismatch, then record the misspellings and year relabels fixed.

    The month of a block comes from its position (plan 05 section 1), so a header that names
    another month is counted once per (medicine, band, position) block.

    Args:
        log: The cleaning log to add to.
        relabelled: The relabelled cell table with its flag columns.
    """
    blocks = relabelled.drop_duplicates(["medicine", "band", "position"])
    log.expect(
        _RELABEL,
        "blocks whose header month differs from their position",
        0,
        int(blocks["month_header_mismatch"].sum()),
        "05",
    )
    misspelled_rows = relabelled.loc[relabelled["header_misspelled"], ["medicine", "header"]]
    misspelled = sorted(set(map(tuple, misspelled_rows.to_numpy())))
    log.info(_RELABEL, "misspelled headers fixed", misspelled)
    relabels = (
        relabelled[relabelled["year_relabelled"]]
        .groupby(["medicine", "band", "header_year", "year"])
        .size()
    )
    log.info(
        _RELABEL,
        "bands relabelled (medicine, band, header year, year: cells)",
        {_join_key(k): int(v) for k, v in relabels.items()},
    )


def _check_window_counts(log: CheckLog, found: dict[str, int], default: bool) -> None:
    """Assert each ``WINDOW`` count, or log it as skipped under a non-default data config.

    Args:
        log: The cleaning log to add to.
        found: The counts from ``window_counts``.
        default: Whether the data config applies the Ch3 rules.
    """
    for name, expected in WINDOW.items():
        if default:
            log.expect(_WINDOW, name, expected, found[name], APPENDIX)
        else:
            log.skip(_WINDOW, name, expected, "data config differs from the Ch3 default", APPENDIX)


def _check_allocation_share(log: CheckLog, found: dict[str, int]) -> None:
    """Assert the share of window cells with a positive allocation (App A: 71.1%).

        share (%) = round(100 x positive cells / window cells, 1)

    With 24,350 positive cells of 34,263 the share is 100 x 24350 / 34263 = 71.07, so 71.1. The
    divisor is at least 1 so an empty window gives 0 instead of a division error.

    Args:
        log: The cleaning log to add to.
        found: The counts from ``window_counts``.
    """
    share = _round1(found["allocation positive"] / max(found["window cells"], 1))
    log.expect(_WINDOW, "allocation positive share (%)", 71.1, share, APPENDIX)


def _check_month_coverage(log: CheckLog, window: pd.DataFrame) -> None:
    """Assert the two medicines with a short series (Ch3 Table 3.1).

    Aspirin 80mg stops after September 2025 and Amlodipine 10mg starts in January 2025. A
    medicine missing from the window gives None as the found month.

    Args:
        log: The cleaning log to add to.
        window: The cleaned window table.
    """
    aspirin = window.loc[window["medicine"] == "Aspirin 80mg", "period"]
    amlo = window.loc[window["medicine"] == "Amlodipine 10mg", "period"]
    log.expect(
        _WINDOW,
        "Aspirin 80mg last month",
        "2025-09",
        aspirin.max() if len(aspirin) else None,
        "Ch3 Table 3.1",
    )
    log.expect(
        _WINDOW,
        "Amlodipine 10mg first month",
        "2025-01",
        amlo.min() if len(amlo) else None,
        "Ch3 Table 3.1",
    )


def _record_blank_registered(log: CheckLog, window: pd.DataFrame) -> None:
    """Record the blank registered cells per (medicine, month) block.

    Blank is kept apart from zero (plan 05 section 2), so these cells never count as 0 patients.

    Args:
        log: The cleaning log to add to.
        window: The cleaned window table.
    """
    blank = window[window["registered"].isna()].groupby(["medicine", "period"]).size()
    log.info(
        _WINDOW,
        "blank registered cells by block",
        {_join_key(k): int(n) for k, n in blank.items()},
        "never read as zero; Telmisartan 40mg 2025-10 is the known blank block",
    )


def _check_telmisartan_blank(log: CheckLog, window: pd.DataFrame) -> None:
    """Assert that all 47 cells of the flagged Telmisartan 40mg 2025-10 block are blank.

    Args:
        log: The cleaning log to add to.
        window: The cleaned window table with its ``artefact_registered_blank`` flag.
    """
    telmisartan = window[window["artefact_registered_blank"]]
    log.expect(
        _WINDOW,
        "Telmisartan 40mg 2025-10 flagged cells with blank registered",
        47,
        int(telmisartan["registered"].isna().sum()),
        "05",
    )


def _record_metformin_copy(log: CheckLog, window: pd.DataFrame) -> None:
    """Record the stations where Metformin 500mg 2025-05 repeats registered as distributed.

    Only rows with a positive registered count are counted, since 0 = 0 says nothing about a
    copied column.

    Args:
        log: The cleaning log to add to.
        window: The cleaned window table with its ``artefact_distributed_copy`` flag.
    """
    copy = window[window["artefact_distributed_copy"]]
    same = copy[(copy["registered"] > 0) & (copy["distributed"] == copy["registered"])]
    log.info(
        _WINDOW,
        "Metformin 500mg 2025-05: stations where distributed repeats registered",
        int(len(same)),
        "spreadsheet artefact; distributed is not used",
    )


# ------------------------------------------------------------------------------- tier stage
TIER_RANGES = {"high": (6.4, 18.0, 16), "medium": (18.2, 25.4, 15), "low": (27.7, 91.6, 16)}
TIER_SUPPLIED = {"high": 0.878, "medium": 0.791, "low": 0.469}

_TIERS = "tiers"


def check_tiers(
    log: CheckLog,
    tiers: pd.DataFrame,
    summary: pd.DataFrame,
    data: DataConfig,
    tier_config: TiersConfig,
) -> None:
    """Ch3 3.3.4 tier ranges, Table 3.2 pooled shares and the zero-share spread.

    Args:
        log: The cleaning log to add to.
        tiers: One row per station with its zero-allocation share and tier.
        summary: One row per tier, from ``tier_summary``.
        data: The ``data`` section of the build config.
        tier_config: The ``tiers`` section of the build config.
    """
    if not _default_tiers(data, tier_config):
        log.skip(_TIERS, "tier ranges", TIER_RANGES, "data or tier config differs from default")
        return
    _check_tier_rows(log, summary)
    _check_zero_share_spread(log, tiers)


def _default_tiers(data: DataConfig, tier_config: TiersConfig) -> bool:
    """True when the tier references apply: Ch3 data rules and tier sizes 16 / 15 / 16."""
    return default_data_rules(data) and tier_config.sizes == [16, 15, 16]


def _check_tier_rows(log: CheckLog, summary: pd.DataFrame) -> None:
    """Assert each tier's station count, zero-share range and pooled supplied share.

    The range is the lowest and highest station zero-allocation share in the tier, in percent
    (Ch3 3.3.4); the pooled supplied share is checked to three decimals (Table 3.2).

    Args:
        log: The cleaning log to add to.
        summary: One row per tier, from ``tier_summary``.
    """
    for row in summary.to_dict("records"):
        tier = str(row["tier"])
        low, high, n = TIER_RANGES[tier]
        found = (
            int(row["stations"]),
            _round1(float(row["zero_share_min"])),
            _round1(float(row["zero_share_max"])),
        )
        log.expect(
            _TIERS, f"{tier} tier stations and range (%)", (n, low, high), found, "Ch3 3.3.4"
        )
        log.expect(
            _TIERS,
            f"{tier} tier pooled supplied share",
            TIER_SUPPLIED[tier],
            round(float(row["pooled_supplied_share"]), 3),
            "Table 3.2",
        )


def _check_zero_share_spread(log: CheckLog, tiers: pd.DataFrame) -> None:
    """Assert the spread of station zero-allocation shares and records (App A, Ch1 1.2).

    Args:
        log: The cleaning log to add to.
        tiers: One row per station with ``zero_share`` and ``zero_allocation_records``.
    """
    shares = tiers["zero_share"]
    log.expect(
        _TIERS,
        "station zero-allocation share min/median/max (%)",
        (6.4, 20.3, 91.6),
        (_round1(shares.min()), _round1(shares.median()), _round1(shares.max())),
        "App A, noniid.txt",
    )
    records = tiers["zero_allocation_records"]
    log.expect(
        _TIERS,
        "fewest / most records with no allocation (of 729)",
        (47, 668),
        (int(records.min()), int(records.max())),
        "Ch1 1.2",
    )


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
DEFAULT_2025_EXCLUSIONS = {"zero_excluded": 4_428, "no_history": 733, "blank_current": 49}

_LABELS = "labels"
_SPLITS = ("history", "train", "val", "test")
_TARGET_SPLITS = ["train", "val", "test"]  # the 2025 months that carry targets
_DEFAULT_LABEL_KEY = ("registered", 6, "exclude")


def check_labels(
    log: CheckLog,
    labelled: pd.DataFrame,
    labels: LabelsConfig,
    data: DataConfig,
    station_ids: list[str],
) -> None:
    """Labelled counts per split against the reference variants; per-station checks.

    The findings (series, months per split, reasons for no label) are always recorded. The
    assertions run only when the label variant has a reference row and the data rules and the
    12-month lookback are the Ch3 defaults; the class shares and the Ch1 checks also need the
    default cut-off ratios 0.7 and 1.5.

    Args:
        log: The cleaning log to add to.
        labelled: The window table with ``y``, ``split`` and ``label_reason``.
        labels: The ``labels`` section of the build config.
        data: The ``data`` section of the build config.
        station_ids: All station ids, so a station with no row counts as 0.
    """
    lab = labelled[labelled["y"].notna()]
    split_counts = _labelled_per_split(lab)
    reasons = _unlabelled_reasons(labelled)
    _record_label_findings(log, labels.series, split_counts, reasons)
    key = _label_key(labels)
    reference = _usable_reference(labels, data)
    if reference is None:
        log.skip(
            _LABELS,
            "labelled targets per split",
            None,
            f"no reference row for {key} under this data config",
            REFERENCE_LABELS,
        )
        return
    _check_split_counts(log, reference, split_counts)
    _check_training_rows_per_station(log, lab, reference, station_ids)
    default_ratios = labels.lower_ratio == 0.7 and labels.upper_ratio == 1.5
    if reference.train_shares is not None and default_ratios:
        _check_train_shares(log, lab, reference.train_shares)
    if key == _DEFAULT_LABEL_KEY and default_ratios:
        _check_default_exclusions(log, reasons)
        _check_below_usual_months(log, lab, station_ids)


def _labelled_per_split(lab: pd.DataFrame) -> dict[str, int]:
    """Count labelled months in each split (0 for a split with none).

    Args:
        lab: The labelled rows only (``y`` not null).

    Returns:
        Months per split, keyed history, train, val, test in that order.
    """
    per_split = lab["split"].value_counts().to_dict()
    return {s: int(per_split.get(s, 0)) for s in _SPLITS}


def _unlabelled_reasons(labelled: pd.DataFrame) -> dict[str, int]:
    """Count the 2025 months without a label by ``label_reason``, most common first.

    Args:
        labelled: The full labelled table, labelled and unlabelled rows.

    Returns:
        Months per reason, ``labelled`` left out.
    """
    reasons = labelled[labelled["split"].isin(_TARGET_SPLITS)]["label_reason"]
    return {cast(str, k): int(v) for k, v in reasons.value_counts().items() if k != "labelled"}


def _record_label_findings(
    log: CheckLog, series: str, split_counts: dict[str, int], reasons: dict[str, int]
) -> None:
    """Record the label series, the labelled months per split and the reasons for no label.

    Args:
        log: The cleaning log to add to.
        series: The configured label series.
        split_counts: Labelled months per split.
        reasons: Unlabelled 2025 months per reason.
    """
    log.info(_LABELS, "label series", series)
    log.info(_LABELS, "labelled months per split", split_counts)
    log.info(_LABELS, "2025 months without a label, by reason", reasons)


def _label_key(labels: LabelsConfig) -> tuple[str, int, str]:
    """The ``LABEL_REFERENCES`` key of a label config: series, min history, zero rule."""
    return (labels.series, labels.min_positive_history, labels.zero_current)


def _usable_reference(labels: LabelsConfig, data: DataConfig) -> LabelReference | None:
    """The reference row that applies to this build, if any.

    Args:
        labels: The ``labels`` section of the build config.
        data: The ``data`` section of the build config.

    Returns:
        The reference row for the label variant when the data rules are the Ch3 default and the
        lookback is 12 months; None otherwise or when the variant has no row.
    """
    if not default_data_rules(data) or labels.lookback_months != 12:
        return None
    return LABEL_REFERENCES.get(_label_key(labels))


def _check_split_counts(
    log: CheckLog, reference: LabelReference, split_counts: dict[str, int]
) -> None:
    """Assert labelled targets per 2025 split and labelled history months.

    Args:
        log: The cleaning log to add to.
        reference: The reference row of this label variant.
        split_counts: Labelled months per split.
    """
    found = (split_counts["train"], split_counts["val"], split_counts["test"])
    expected = (reference.train, reference.val, reference.test)
    log.expect(_LABELS, "labelled targets train/val/test", expected, found, REFERENCE_LABELS)
    log.expect(
        _LABELS,
        "labelled history months",
        reference.history,
        split_counts["history"],
        REFERENCE_LABELS,
    )


def _per_station(rows: pd.DataFrame, station_ids: list[str]) -> pd.Series:
    """Count rows per station over every station id, 0 for a station with no row.

    Args:
        rows: Rows with a ``station_id`` column.
        station_ids: All station ids, in the order to return them.

    Returns:
        Row count per station id.
    """
    return rows.groupby("station_id").size().reindex(station_ids, fill_value=0)


def _check_training_rows_per_station(
    log: CheckLog, lab: pd.DataFrame, reference: LabelReference, station_ids: list[str]
) -> None:
    """Assert the spread of training rows per station, n(s), and that no station has none.

    Args:
        log: The cleaning log to add to.
        lab: The labelled rows only.
        reference: The reference row of this label variant.
        station_ids: All station ids.
    """
    train = _per_station(lab[lab["split"] == "train"], station_ids)
    log.expect(
        _LABELS,
        "training rows per station min/median/max",
        reference.n_train,
        (int(train.min()), float(median(train.tolist())), int(train.max())),
        REFERENCE_LABELS,
    )
    log.expect(
        _LABELS, "stations with no training row", 0, int((train == 0).sum()), REFERENCE_LABELS
    )


def _check_train_shares(
    log: CheckLog, lab: pd.DataFrame, expected: tuple[float, float, float]
) -> None:
    """Assert the training class shares below usual, usual and surge, in percent.

        share of class c (%) = round(100 x training months with y = c / training months, 1)

    For example 120 below-usual months out of 8,009 training months give
    100 x 120 / 8009 = 1.498, which rounds to 1.5.

    Args:
        log: The cleaning log to add to.
        lab: The labelled rows only.
        expected: The reference shares, in class code order.
    """
    tr = lab[lab["split"] == "train"]["y"]
    shares = tuple(_round1(float((tr == code).mean())) for code in range(len(CLASS_NAMES)))
    log.expect(_LABELS, "train shares below/usual/surge (%)", expected, shares, REFERENCE_LABELS)


def _check_default_exclusions(log: CheckLog, reasons: dict[str, int]) -> None:
    """Assert the Ch1 counts of 2025 months without a label, per reason (default variant).

    Args:
        log: The cleaning log to add to.
        reasons: Unlabelled 2025 months per reason (a missing reason counts as 0).
    """
    found = {k: reasons.get(k, 0) for k in DEFAULT_2025_EXCLUSIONS}
    log.expect(
        _LABELS,
        "2025 months without a label, by reason",
        DEFAULT_2025_EXCLUSIONS,
        found,
        REFERENCE_CH1,
    )


def _check_below_usual_months(log: CheckLog, lab: pd.DataFrame, station_ids: list[str]) -> None:
    """Assert the Ch1 counts of stations with few below-usual months (default variant).

    Below usual is class code 0. The counts cover the labelled 2025 months, and the first check
    also counts the training months on their own.

    Args:
        log: The cleaning log to add to.
        lab: The labelled rows only.
        station_ids: All station ids.
    """
    y25 = lab[lab["split"].isin(_TARGET_SPLITS)]
    below = y25[y25["y"] == 0]
    below_all = _per_station(below, station_ids)
    below_train = _per_station(below[below["split"] == "train"], station_ids)
    log.expect(
        _LABELS,
        "stations with no below-usual month: 2025 / training months",
        (10, 14),
        (int((below_all == 0).sum()), int((below_train == 0).sum())),
        REFERENCE_CH1,
    )
    log.expect(
        _LABELS,
        "stations with fewer than five below-usual months in 2025",
        31,
        int((below_all < 5).sum()),
        REFERENCE_CH1,
    )


# ----------------------------------------------------------------------------- client stage
_CLIENTS = "clients"


def check_clients(log: CheckLog, manifest: dict[str, object], flat: pd.DataFrame) -> None:
    """47 clients, a training row each, pooled sets keep station_id.

    Args:
        log: The cleaning log to add to.
        manifest: The parsed client manifest with ``n_clients`` and ``n_train`` per client.
        flat: The pooled flat feature table.

    Raises:
        AssertionError: ``n_train`` in the manifest is not a dict.
    """
    n_train = manifest["n_train"]
    assert isinstance(n_train, dict)
    n_clients = int(cast(int, manifest["n_clients"]))
    log.expect(_CLIENTS, "client datasets", N_STATIONS, n_clients, "05")
    log.expect(
        _CLIENTS,
        "clients with no training row",
        0,
        sum(1 for v in n_train.values() if v == 0),
        "05",
    )
    log.expect(
        _CLIENTS, "feature rows without station_id", 0, int(flat["station_id"].isna().sum()), "05"
    )
    log.expect(
        _CLIENTS,
        "feature rows outside train/val/test",
        0,
        int((~flat["split"].isin(_TARGET_SPLITS)).sum()),
        "05",
    )
