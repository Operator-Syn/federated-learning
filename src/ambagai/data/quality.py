"""Find hand-typed mistakes in the workbooks and report them (M1).

The workbooks are typed by hand, so the build looks for typical slips before using the data:

* **Stops** (the build cannot go on until someone decides): a header whose month cannot be read,
  and a station name the other blocks do not use. Each message names the workbook, the sheet,
  the cell, the closest known spelling and where the fix goes.
* **To look at** (listed in ``data/processed/quality_report.md``, values kept as typed): text
  where a count belongs, and a negative or fractional count.
* **For information** (listed in the same report, nothing to do): a block's medicine label that
  matches neither its file name nor the committed names in ``data/reference/medicine_groups.csv``
  (one workbook holds one medicine, named by its file), and a count far above that station's
  usual level for that medicine. Counts are the stations' own entries and are used as entered
  (Yash, Dec 26); an unusually high one is reported, not treated as a mistake.

Nothing is fixed silently. A value changes only through a ``correct`` entry in the corrections
file (see :mod:`ambagai.data.corrections`), for example when the health office itself sends a
correction; ``accept`` marks a reported cell as checked. Every later build applies the same
decisions.

"Far above usual" is judged on one station and one medicine at a time, because the stations
differ a lot in size (the data is non-IID): a count v of month t is flagged when

    v > count_ratio * median { x(u) : u != t, x(u) > 0 }   and   v >= count_min_value

With the defaults 5 and 20: if a station's other months for a medicine read 3, 4, 5, 4, 3 and
4, the median is 4, the cut-off is 5 x 4 = 20, so 21 is listed and 19 is not. A pair needs
``count_min_history`` other positive months to be judged; with fewer it is counted as "not
judged" and never listed. The minimum of 20 keeps small stations, whose median is often 1 or 2,
from being listed for ordinary counts such as 15 (the report gives the rates per tier). This is
not the surge label: a surge is more than 1.5 times the median of the previous 12 months and is
valid data, and so is an unusually high count unless its source says otherwise. Each check reads one
station's own rows only, so it can run at a station on its own data.
"""

from __future__ import annotations

import difflib
import json
import math
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from ambagai.config.schema import DataConfig, QualityConfig
from ambagai.data.addresses import BLOCK_KEY, field_addresses
from ambagai.data.corrections import Correction
from ambagai.data.relabel import MONTHS

STOP_KINDS = (
    "unreadable_header",
    "header_month_mismatch",
    "unknown_station",
    "repeated_station",
    "unreadable_correction",
)
# Cell-table columns that hold counts; a correction to one of these can move a count total.
COUNT_COLUMNS = ("allocation_raw", "distributed_raw", "registered_raw")
FLAG_KINDS = ("medicine_label", "unexpected_text", "odd_number", "far_above_usual")
# Reported for information only: nothing waits on a person (Yash, Dec 26).
INFO_KINDS = ("medicine_label", "far_above_usual")
OPEN, CONFIRMED = "open", "confirmed"


class QualityError(RuntimeError):
    """A cell the build cannot read without a person's decision; the message says which."""


@dataclass(frozen=True)
class Flag:
    """One suspicious cell, where it is, and what a person might do about it."""

    kind: str
    workbook: str
    sheet: str
    cell: str
    value: str
    message: str
    suggestion: str
    status: str = OPEN
    medicine: str = ""
    station_id: str = ""
    period: str = ""

    @property
    def key(self) -> tuple[str, str, str]:
        """(workbook, sheet, cell), matched against the corrections file."""
        return (self.workbook, self.sheet, self.cell.upper())


def _closest(word: str, known: Iterable[str], cutoff: float) -> str:
    """The known spelling closest to ``word`` (difflib ratio at least ``cutoff``), or ""."""
    match = difflib.get_close_matches(word, list(known), n=1, cutoff=cutoff)
    return match[0] if match else ""


# ------------------------------------------------------------------------------ stops
def _header_is_readable(header: str, misspellings: dict[str, str]) -> bool:
    """True for "<Month> <year>" with a known month name or a listed misspelling."""
    parts = header.split()
    if len(parts) != 2 or not parts[1].isdigit():
        return False
    return misspellings.get(parts[0], parts[0]) in MONTHS


def header_month_year(header: str, misspellings: dict[str, str]) -> tuple[int, int] | None:
    """(month number, year) of a readable "<Month> <year>" header, or None when unreadable.

    Args:
        header: The header text.
        misspellings: Known misspellings of month names (``data.month_misspellings``).

    Returns:
        ``(1..12, year)`` or None.
    """
    if not _header_is_readable(header, misspellings):
        return None
    word, year = header.split()
    return MONTHS.index(misspellings.get(word, word)) + 1, int(year)


def _header_text(value: object) -> str:
    """A header cell as trimmed text; a blank cell (None or NaN) is ""."""
    if value is None or (isinstance(value, float) and value != value):
        return ""
    return str(value).strip()


def misplaced_headers(cells: pd.DataFrame, data: DataConfig) -> list[Flag]:
    """Readable headers whose month is not the month of the block's place in its band.

    Blocks run January to December from left to right, so a header that names another month
    is a typing slip in the header (the counts below it belong to the month of the position).

    Args:
        cells: The cell table (after any corrections).
        data: The ``data`` config.

    Returns:
        One flag per such header, suggesting the month of its position.
    """
    blocks = cells.drop_duplicates(BLOCK_KEY)
    addresses = field_addresses(blocks, "header")
    flags = []
    for (_, block), address in zip(blocks.iterrows(), addresses, strict=True):
        header = _header_text(block["header"])
        parsed = header_month_year(header, data.month_misspellings)
        expected = int(block["position"]) + 1
        if parsed is None or parsed[0] == expected:
            continue
        flags.append(
            Flag(
                kind="header_month_mismatch",
                workbook=str(block["file"]),
                sheet=str(block["sheet"]),
                cell=address,
                value=header,
                message=f"this block sits in the place of {MONTHS[expected - 1]} but its header "
                "names another month",
                suggestion=f"did you mean '{MONTHS[expected - 1]} {parsed[1]}'? record a "
                "correction for this cell in the corrections file",
                medicine=str(block["medicine"]),
            )
        )
    return flags


def unreadable_headers(cells: pd.DataFrame, data: DataConfig) -> list[Flag]:
    """Blocks whose month-year header cannot be read (one per block).

    Args:
        cells: The cell table (after any corrections).
        data: The ``data`` config (its ``month_misspellings`` count as known spellings).

    Returns:
        One flag per unreadable header, with the closest month name as the suggestion.
    """
    blocks = cells.drop_duplicates(BLOCK_KEY)
    addresses = field_addresses(blocks, "header")
    flags = []
    for (_, block), address in zip(blocks.iterrows(), addresses, strict=True):
        header = "" if pd.isna(block["header"]) else str(block["header"]).strip()
        if _header_is_readable(header, data.month_misspellings):
            continue
        word = header.split()[0] if header else ""
        guess = _closest(word, MONTHS, data.quality.suggestion_cutoff)
        flags.append(
            Flag(
                kind="unreadable_header",
                workbook=str(block["file"]),
                sheet=str(block["sheet"]),
                cell=address,
                value=header,
                message="the month and year of this block cannot be read",
                suggestion=(f"did you mean {guess!r}? " if guess else "")
                + "add the spelling to data.month_misspellings in configs/base.yaml (a general "
                "fix, committed) or record a correction for this cell in the corrections file",
                medicine=str(block["medicine"]),
            )
        )
    return flags


def known_station_names(cells: pd.DataFrame, min_share: float) -> set[str]:
    """Station names that appear in at least ``min_share`` of the blocks.

    The workbooks list every station in every block, so a real station's name appears in all of
    them, while a typo appears in one or a few. Taking the known list from the workbooks keeps
    station names out of the repository.
    """
    names = cells["station_raw"].astype("string").str.strip()
    blocks_per_name = (
        cells.assign(name=names)
        .groupby("name")[BLOCK_KEY]
        .apply(lambda frame: len(frame.drop_duplicates()))
    )
    n_blocks = len(cells.drop_duplicates(BLOCK_KEY))
    return {str(name) for name, n in blocks_per_name.items() if n >= min_share * n_blocks}


def unknown_stations(cells: pd.DataFrame, quality: QualityConfig) -> list[Flag]:
    """Station-name cells whose name is not one of the known stations (one flag per cell)."""
    known = known_station_names(cells, quality.station_min_block_share)
    names = cells["station_raw"].astype("string").str.strip()
    odd = cells[~names.isin(known)]
    if odd.empty:
        return []
    addresses = field_addresses(cells, "station_raw").loc[odd.index]
    flags = []
    for (_, row), address in zip(odd.iterrows(), addresses, strict=True):
        name = str(row["station_raw"]).strip()
        guess = _closest(name, known, quality.suggestion_cutoff)
        flags.append(
            Flag(
                kind="unknown_station",
                workbook=str(row["file"]),
                sheet=str(row["sheet"]),
                cell=address,
                value=name,
                message="this station name does not appear in the other blocks",
                suggestion=(f"did you mean {guess!r}? " if guess else "")
                + "record a correction for this cell in the corrections file",
                medicine=str(row["medicine"]),
            )
        )
    return flags


def repeated_stations(cells: pd.DataFrame, quality: QualityConfig) -> list[Flag]:
    """Station names listed twice in one block (one station typed as another).

    Each repeated cell is flagged, and the suggestion names the known stations the block lacks,
    since one of those is most likely what was meant.

    Args:
        cells: The cell table (after any corrections).
        quality: The ``data.quality`` config.

    Returns:
        One flag per repeated cell.
    """
    names = cells["station_raw"].astype("string").str.strip()
    repeated = names.groupby([cells[k] for k in BLOCK_KEY]).transform(
        lambda block: block.duplicated(keep=False)
    )
    rows = cells[repeated.astype(bool)]
    if rows.empty:
        return []
    known = known_station_names(cells, quality.station_min_block_share)
    addresses = field_addresses(cells, "station_raw").loc[rows.index]
    flags = []
    for (_, row), address in zip(rows.iterrows(), addresses, strict=True):
        block = names[(cells[BLOCK_KEY] == row[BLOCK_KEY]).all(axis=1)]
        missing = sorted(known - set(block.dropna()))
        flags.append(
            Flag(
                kind="repeated_station",
                workbook=str(row["file"]),
                sheet=str(row["sheet"]),
                cell=address,
                value=str(row["station_raw"]).strip(),
                message="this station name appears twice in the block",
                suggestion=(
                    f"the block has no row for {', '.join(map(repr, missing))}; " if missing else ""
                )
                + "record a correction for the cell that should name another station",
                medicine=str(row["medicine"]),
            )
        )
    return flags


def is_finite_number(text: str) -> bool:
    """True when ``text`` reads as an ordinary number ("12", "2.5"), not "inf" or "nan"."""
    try:
        return math.isfinite(float(text))
    except ValueError:
        return False


def _reads_as_number(text: str) -> bool:
    """True when Python can read ``text`` as a number at all, "inf" and "nan" included."""
    try:
        float(text.strip())
        return True
    except ValueError:
        return False


def _is_readable_count(value: str, field: str, data: DataConfig) -> bool:
    """True when ``value`` is blank, a finite number, or (distributed only) "Out of Stock" or
    "Refused"."""
    text = value.strip()
    if text == "" or is_finite_number(text):
        return True
    if field != "distributed_raw":
        return False
    folded = text.casefold()
    refused = {v.casefold() for v in data.refused_values}
    return data.out_of_stock_match.casefold() in folded or folded in refused


def _period_in_window(month: int, year: int, data: DataConfig) -> bool:
    """True when ``year-month`` lies inside ``data.window`` (both ends included)."""
    period = f"{year}-{month:02d}"
    return data.window[0] <= period <= data.window[1]


def _correction_problem(
    correction: Correction, field: str, cells: pd.DataFrame, data: DataConfig
) -> str:
    """Why a ``correct`` entry's new value cannot be used, or "" when it can.

    Args:
        correction: The entry.
        field: The cell-table column it changes.
        cells: The corrected cell table (for the known station names).
        data: The ``data`` config.

    Returns:
        A short reason, or "".
    """
    value = correction.value or ""
    if field == "header":
        parsed = header_month_year(value.strip(), data.month_misspellings)
        if parsed is None:
            return "the new header cannot be read as '<Month> <year>'"
        if not _period_in_window(*parsed, data):
            start, end = data.window
            return f"the new header falls outside the study window {start} to {end}"
        return ""
    if field == "station_raw":
        known = known_station_names(cells, data.quality.station_min_block_share)
        return "" if value.strip() in known else "the new station name is not a known station"
    if field in COUNT_COLUMNS and not _is_readable_count(value, field, data):
        return (
            "the new value is not a finite number"
            if _reads_as_number(value)
            else ("the new value is not a number")
        )
    return ""


def unreadable_corrections(
    corrected: pd.DataFrame,
    applied: list[Correction],
    fields: dict[tuple[str, str, str], str],
    data: DataConfig,
) -> list[Flag]:
    """``correct`` entries whose new value would itself be a slip (refused before it is used).

    Args:
        corrected: The cell table with the corrections applied.
        applied: The ``correct`` entries.
        fields: Entry key to the column it changes, from
            :func:`~ambagai.data.corrections.corrected_fields`.
        data: The ``data`` config.

    Returns:
        One flag per refused entry.
    """
    flags = []
    for correction in applied:
        problem = _correction_problem(correction, fields[correction.key], corrected, data)
        if problem:
            flags.append(
                Flag(
                    kind="unreadable_correction",
                    workbook=correction.workbook,
                    sheet=correction.sheet,
                    cell=correction.cell,
                    value=correction.value or "",
                    message=(
                        f"the corrections file sets this cell to {correction.value!r}: {problem}"
                    ),
                    suggestion="fix the value in the corrections file",
                )
            )
    return flags


def raise_on_stops(flags: list[Flag]) -> None:
    """Stop the build when any open flag is a stop kind, listing each with its fix.

    Raises:
        QualityError: With one line per cell.
    """
    stops = [f for f in flags if f.kind in STOP_KINDS and f.status == OPEN]
    if not stops:
        return
    lines = [f"{len(stops)} cell(s) need a decision before the build can go on:"]
    for flag in stops:
        lines.append(
            f"  - {flag.workbook}, {flag.sheet}!{flag.cell} reads {flag.value!r}: "
            f"{flag.message}; {flag.suggestion}"
        )
    raise QualityError("\n".join(lines))


# ------------------------------------------------------------------------------ flags
def _normalise(text: str) -> str:
    """Lower-case letters and digits only, so "Losartan 50mg" and "losartan50MG" compare equal."""
    return re.sub(r"[^0-9a-z.]", "", text.casefold())


def medicine_label_flags(cells: pd.DataFrame, groups: pd.DataFrame) -> list[Flag]:
    """Block labels that match neither the file's medicine nor its committed names.

    One workbook holds one medicine and its file name says which (Yash, Dec 26), so a flag here
    is only a note: the medicine is never changed and the build never stops for it. Known names
    for a medicine are its file-name spelling, its ``display_name`` and any ``label_aliases``
    (separated by ``;``) in ``medicine_groups.csv``. One flag per (workbook, label text), at the
    first block that shows it.
    """
    known: dict[str, set[str]] = {}
    for row in groups.to_dict("records"):
        names = {str(row["medicine"]), str(row["display_name"])}
        aliases = row.get("label_aliases")
        if isinstance(aliases, str) and aliases.strip():
            names.update(alias.strip() for alias in aliases.split(";"))
        known[str(row["medicine"])] = {_normalise(name) for name in names}
    blocks = cells.drop_duplicates(BLOCK_KEY)
    blocks = blocks.assign(address=field_addresses(blocks, "med_label"))
    flags = []
    for (medicine, label), part in blocks.groupby(["medicine", "med_label"], sort=True):
        if _normalise(str(label)) in known.get(str(medicine), {_normalise(str(medicine))}):
            continue
        first = part.iloc[0]
        flags.append(
            Flag(
                kind="medicine_label",
                workbook=str(first["file"]),
                sheet=str(first["sheet"]),
                cell=str(first["address"]),
                value=str(label),
                message=f"the label inside the workbook differs from {medicine!r} "
                f"({len(part)} block(s))",
                suggestion="nothing changes: one workbook holds one medicine and its file "
                "name says which; to stop this note, add the label to label_aliases in "
                "data/reference/medicine_groups.csv (a general fix, committed)",
                medicine=str(medicine),
            )
        )
    return flags


def _row_flag(row: pd.Series, field: str, kind: str, message: str, suggestion: str) -> Flag:
    """A flag for one station-row cell of the window table (which carries its address)."""
    return Flag(
        kind=kind,
        workbook=str(row["file"]),
        sheet=str(row["sheet"]),
        cell=str(row[f"address_{field}"]),
        value=str(row[f"{field}_raw"]),
        message=message,
        suggestion=suggestion,
        medicine=str(row["medicine"]),
        station_id=str(row["station_id"]),
        period=str(row["period"]),
    )


def unexpected_text_flags(window: pd.DataFrame) -> list[Flag]:
    """Text where a count belongs: allocation or registered, or distributed text that is not
    "Out of Stock" or "Refused" (those two are known and flagged by the cleaning stage)."""
    flags = []
    for field in ("allocation", "registered", "distributed"):
        odd = window[f"is_text_{field}"]
        if field == "distributed":
            odd = odd & ~window["out_of_stock"] & ~window["refused"]
        for _, row in window[odd].iterrows():
            flags.append(
                _row_flag(
                    row,
                    field,
                    "unexpected_text",
                    f"text where the {field} count belongs",
                    "if it is a number, record a correction for this cell",
                )
            )
    return flags


def odd_number_flags(window: pd.DataFrame) -> list[Flag]:
    """Counts below zero or with a fractional part (boxes and patients are whole numbers)."""
    flags = []
    for field in ("allocation", "registered", "distributed"):
        values = window[field]
        odd = values.notna() & ((values < 0) | (values != values.round()))
        for _, row in window[odd].iterrows():
            flags.append(
                _row_flag(
                    row,
                    field,
                    "odd_number",
                    f"the {field} count is negative or not a whole number",
                    "kept as entered; if the health office sends a correction, record it with "
                    "`ambagai data correct`",
                )
            )
    return flags


def far_above_usual(values: np.ndarray, quality: QualityConfig) -> tuple[np.ndarray, np.ndarray]:
    """Judge one station-medicine series: which months are far above that pair's usual level.

    Args:
        values: The pair's counts, one per month (NaN where blank).
        quality: The ``data.quality`` config.

    Returns:
        ``(flagged, judged)`` boolean arrays per month. ``judged`` is False where the month's
        count is not positive or the other months hold fewer than ``count_min_history``
        positive values.
    """
    positive = np.nan_to_num(values, nan=0.0) > 0
    flagged = np.zeros(len(values), dtype=bool)
    judged = np.zeros(len(values), dtype=bool)
    for t in np.flatnonzero(positive):
        others = values[positive & (np.arange(len(values)) != t)]
        if len(others) < quality.count_min_history:
            continue
        judged[t] = True
        usual = float(np.median(others))
        flagged[t] = (
            values[t] > quality.count_ratio * usual and values[t] >= quality.count_min_value
        )
    return flagged, judged


def count_flags(window: pd.DataFrame, quality: QualityConfig) -> tuple[list[Flag], pd.DataFrame]:
    """Counts far above usual for every configured field, pair by pair.

    Returns:
        ``(flags, judged)``: the flags, and per (station_id, field) how many positive counts
        were judged and how many were not (too little history), for the report.
    """
    flags: list[Flag] = []
    tallies = []
    for field in quality.count_fields:
        for (station, _medicine), pair in window.groupby(["station_id", "medicine"], sort=True):
            pair = pair.sort_values("period")
            flagged, judged = far_above_usual(pair[field].to_numpy(dtype="float64"), quality)
            positive = int((pair[field] > 0).sum())
            tallies.append(
                {
                    "station_id": station,
                    "field": field,
                    "positive": positive,
                    "judged": int(judged.sum()),
                    "flagged": int(flagged.sum()),
                }
            )
            for _, row in pair[flagged].iterrows():
                flags.append(
                    _row_flag(
                        row,
                        field,
                        "far_above_usual",
                        f"unusually high, kept as entered: {row[field]:g} is more than "
                        f"{quality.count_ratio:g} times this station's usual {field} for this "
                        "medicine",
                        "no action needed; if the health office sends a correction for this "
                        "cell, record it with `ambagai data correct`",
                    )
                )
    judged_table = pd.DataFrame(tallies).groupby(["station_id", "field"], as_index=False).sum()
    return flags, judged_table


def window_addresses(window: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """Add ``address_<field>`` columns to the window rows, from the cell table they came from."""
    keys = [*BLOCK_KEY, "station_raw"]
    lookup = cells[keys].copy()
    for field in ("allocation", "distributed", "registered"):
        lookup[f"address_{field}"] = field_addresses(cells, f"{field}_raw")
    return window.merge(lookup, on=keys, how="left", validate="1:1")


def mark_confirmed(flags: list[Flag], corrections: list[Correction]) -> list[Flag]:
    """Mark the flags whose cell was accepted in the corrections file.

    Only ``accept`` confirms a cell. A ``correct`` entry confirms nothing about its new value,
    so the corrected cell is judged again like any other and stays listed if it still looks odd.
    """
    decided = {c.key for c in corrections if c.action == "accept"}
    return [replace(f, status=CONFIRMED) if f.key in decided else f for f in flags]


# ------------------------------------------------------------------------------ report
def summarize(
    flags: list[Flag],
    judged: pd.DataFrame,
    tiers: pd.DataFrame,
    applied: list[Correction],
    corrections_file: Path | None,
) -> dict[str, object]:
    """Counts for the cleaning log and the report: flags by kind and status, rates per tier."""
    by_kind = {kind: {OPEN: 0, CONFIRMED: 0} for kind in (*STOP_KINDS, *FLAG_KINDS)}
    for flag in flags:
        by_kind[flag.kind][flag.status] += 1
    tier_of = tiers.set_index("station_id")["tier"]
    per_tier: dict[str, dict[str, int]] = {}
    far = [f for f in flags if f.kind == "far_above_usual"]
    for tier in tier_of.unique():
        stations = set(tier_of[tier_of == tier].index)
        part = judged[judged["station_id"].isin(stations)]
        per_tier[str(tier)] = {
            "positive_counts": int(part["positive"].sum()),
            "judged": int(part["judged"].sum()),
            "not_judged": int((part["positive"] - part["judged"]).sum()),
            "flagged": sum(1 for f in far if f.station_id in stations),
        }
    return {
        "corrections_file": str(corrections_file) if corrections_file else None,
        "corrections_applied": len(applied),
        "flags": by_kind,
        "far_above_usual_by_tier": per_tier,
    }


def _tier_lines(summary: dict[str, object]) -> list[str]:
    """The report's per-tier table of the far-above-usual rule, with how to read it.

    Each station is judged against its own history, so the rule can run at one station alone.
    Stations with small usual counts reach ten times their usual level with fewer patients, so a
    tier can show a higher flag rate; the table makes that visible instead of hiding it.

    Args:
        summary: The output of :func:`summarize`.

    Returns:
        Markdown lines (a heading, a table and a note), empty when no tiers were given.
    """
    per_tier = summary["far_above_usual_by_tier"]
    assert isinstance(per_tier, dict)
    if not per_tier:
        return []
    lines = [
        "",
        "## Far above usual, by station tier",
        "",
        "| tier | positive counts | judged | not judged (too little history) | flagged | "
        "flagged per 1,000 judged |",
        "|---|---|---|---|---|---|",
    ]
    for tier, n in per_tier.items():
        rate = 1000 * n["flagged"] / n["judged"] if n["judged"] else 0.0
        lines.append(
            f"| {tier} | {n['positive_counts']} | {n['judged']} | {n['not_judged']} | "
            f"{n['flagged']} | {rate:.2f} |"
        )
    lines += [
        "",
        "Each count is compared with the same station's other months for the same medicine, "
        "never with other stations. Stations with small usual counts reach the ratio with fewer "
        "patients, so their tier can show a higher rate. These counts are reported for "
        "information and used as entered; they were not compared with paper records.",
    ]
    return lines


def _flag_table(title: str, flags: list[Flag]) -> list[str]:
    """One report section: a heading and a table of flags, or "none" when there are none.

    Args:
        title: The section heading.
        flags: The flags to list.

    Returns:
        Markdown lines.
    """
    lines = ["", f"## {title}", ""]
    if not flags:
        return [*lines, "None."]
    lines += [
        "| kind | workbook | cell | value | station | month | what | note |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for f in flags:
        cells = [
            f.kind,
            f.workbook,
            f"{f.sheet}!{f.cell}",
            f.value,
            f.station_id,
            f.period,
            f.message,
            f.suggestion,
        ]
        lines.append("| " + " | ".join(c.replace("|", "/") for c in cells) + " |")
    return lines


def write_report(folder: Path, flags: list[Flag], summary: dict[str, object]) -> Path:
    """Write ``quality_report.json`` and ``quality_report.md`` (git-ignored: names stations).

    Returns:
        The Markdown path.
    """
    payload = {"summary": summary, "flags": [asdict(f) for f in flags]}
    (folder / "quality_report.json").write_text(json.dumps(payload, indent=2) + "\n")
    to_look_at = [f for f in flags if f.status == OPEN and f.kind not in INFO_KINDS]
    for_information = [f for f in flags if f.status == OPEN and f.kind in INFO_KINDS]
    decided = len(flags) - len(to_look_at) - len(for_information)
    lines = [
        "# Data quality report",
        "",
        f"{len(to_look_at)} cell(s) to look at, {len(for_information)} note(s) for information, "
        f"{decided} with a recorded decision. Counts are used as entered; a value changes only "
        "when a correction is recorded in the corrections file "
        f"({summary['corrections_file'] or 'none found in the dataset folder'}; "
        f"{summary['corrections_applied']} correction(s) applied).",
    ]
    lines += _flag_table("To look at", to_look_at)
    lines += _flag_table("For information (kept as entered, nothing to do)", for_information)
    lines.extend(_tier_lines(summary))
    path = folder / "quality_report.md"
    path.write_text("\n".join(lines) + "\n")
    return path
