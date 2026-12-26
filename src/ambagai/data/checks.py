"""Count assertions and data-quality checks (plan chapter 05, stage 10).

Every check is recorded, including checks that found nothing, and the build stops when any
assertion fails (agent rule 7). A check either compares a found value with the expected value
from plan 05 "Expected counts", or only records a finding (``expected`` is None).

Expected counts describe the delivered workbooks under the Ch3 rules. Window counts are asserted
only when the ``data`` config is the default one (another relabel choice changes them by design);
label counts are asserted only for the label variants that have a reference row in
``docs/plan/reference/ch3_labels_now_output.txt``. A skipped assertion is logged as skipped.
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
    """One check: what was looked for, what was expected and what was found."""

    stage: str
    name: str
    expected: object
    found: object
    status: str
    source: str = ""
    note: str = ""


@dataclass
class CheckLog:
    """The cleaning log: every check of a build, in order."""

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
        """Record an assertion; ``compare`` defaults to equality."""
        same = compare(expected, found) if compare else expected == found
        check = Check(stage, name, expected, found, PASS if same else FAIL, source, note)
        self.checks.append(check)
        return check

    def info(self, stage: str, name: str, found: object, note: str = "") -> Check:
        """Record a finding with no expected value (it still appears when it is empty)."""
        check = Check(stage, name, None, found, INFO, "", note)
        self.checks.append(check)
        return check

    def skip(self, stage: str, name: str, expected: object, why: str, source: str = "") -> Check:
        """Record an assertion that does not apply to this config."""
        check = Check(stage, name, expected, None, SKIP, source, why)
        self.checks.append(check)
        return check

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if c.status == FAIL]

    def raise_if_failed(self) -> None:
        if self.failures:
            lines = [f"{c.stage}: {c.name}: expected {c.expected}, found {c.found}" for c in
                     self.failures]
            raise DataCheckError(
                f"{len(lines)} data check(s) failed (see the cleaning log):\n" + "\n".join(lines)
            )

    def counts(self) -> dict[str, int]:
        out = {PASS: 0, FAIL: 0, INFO: 0, SKIP: 0}
        for check in self.checks:
            out[check.status] += 1
        return out

    def to_json(self, path: Path) -> None:
        payload = {"counts": self.counts(), "checks": [asdict(c) for c in self.checks]}
        path.write_text(json.dumps(payload, indent=2, default=str) + "\n")

    def to_markdown(self, path: Path) -> None:
        counts = self.counts()
        lines = [
            "# Data build cleaning log",
            "",
            f"{counts[PASS]} checks passed, {counts[FAIL]} failed, {counts[INFO]} findings "
            f"recorded and {counts[SKIP]} skipped. Every check is listed, including the ones "
            "that found nothing.",
            "",
            "| stage | check | expected | found | status | source | note |",
            "|---|---|---|---|---|---|---|",
        ]
        for c in self.checks:
            cells = [c.stage, c.name, _fmt(c.expected), _fmt(c.found), c.status, c.source, c.note]
            lines.append("| " + " | ".join(cell.replace("|", "/") for cell in cells) + " |")
        path.write_text("\n".join(lines) + "\n")


def _fmt(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def _close(tolerance: float) -> Callable[[object, object], bool]:
    def compare(expected: object, found: object) -> bool:
        return abs(float(found) - float(expected)) <= tolerance  # type: ignore[arg-type]

    return compare


def _round1(value: float) -> float:
    return round(100 * value, 1)


_PATH_FIELDS = {"raw_dir", "medicine_groups_file"}


def default_data_rules(data: DataConfig) -> bool:
    """True when the data config applies the Ch3 rules (where the files live does not matter)."""
    return data.model_dump(exclude=_PATH_FIELDS) == DataConfig().model_dump(exclude=_PATH_FIELDS)


APPENDIX = "App A"
REFERENCE_LABELS = "reference/ch3_labels_now_output.txt"
REFERENCE_CH1 = "reference/data-check-outputs/ch1_class_shares.txt"

# --------------------------------------------------------------------------------- raw stage
RAW_BLOCKS, RAW_CELLS = 753, 35_391
RAW_BY_HEADER_YEAR = {2024: 18_048, 2025: 16_215, 2026: 1_128}
N_MEDICINES, N_STATIONS = 31, 47


def check_raw(
    log: CheckLog,
    cells: pd.DataFrame,
    file_hashes: dict[str, str],
    manifest: dict[str, object] | None,
) -> None:
    """Raw cell table: blocks, cells, header years, 47 rows per block, file hashes."""
    stage = "ingest"
    keys = ["medicine", "sheet", "band", "position", "row0", "col0"]
    blocks = cells.groupby(keys).size()
    log.expect(stage, "workbooks", N_MEDICINES, len(file_hashes), APPENDIX)
    log.expect(stage, "raw blocks", RAW_BLOCKS, int(len(blocks)), APPENDIX)
    log.expect(stage, "raw cells", RAW_CELLS, int(len(cells)), APPENDIX)
    log.expect(stage, "blocks without 47 stations", 0, int((blocks != N_STATIONS).sum()), "05")
    years = cells["header"].str.split().str[-1].astype(int).value_counts().to_dict()
    log.expect(stage, "raw cells by header year", RAW_BY_HEADER_YEAR, dict(sorted(years.items())),
               APPENDIX)
    log.info(stage, "stock balance cells with a value",
             int(cells["stock_balance_raw"].notna().sum()),
             "the Stock Balance column (block offset +8) is blank throughout")
    if manifest is None:
        log.skip(stage, "workbook hashes match data/lrd-manifest.json", N_MEDICINES,
                 "no manifest found")
        return
    listed = {f["sha256"] for f in manifest.get("files", [])}  # type: ignore[union-attr]
    unknown = sorted(m for m, h in file_hashes.items() if h not in listed)
    log.expect(stage, "workbooks not in data/lrd-manifest.json", [], unknown, "manifest")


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


def window_counts(window: pd.DataFrame) -> dict[str, int]:
    """The plan 05 counts that describe the window table."""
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
        "registered zero where allocation zero": int((zero_alloc & (window["registered"] == 0))
                                                     .sum()),
        "allocation zero": int(zero_alloc.sum()),
        "registered numeric": int(window["registered"].notna().sum()),
        "registered positive": int((window["registered"] > 0).sum()),
        "blank or non-numeric registered": int(window["registered"].isna().sum()),
    }


def check_window(log: CheckLog, relabelled: pd.DataFrame, window: pd.DataFrame,
                 data: DataConfig) -> None:
    """Window counts, relabels, misspellings, artefacts and month coverage."""
    stage = "window"
    default = default_data_rules(data)
    log.expect("relabel", "blocks whose header month differs from their position", 0,
               int(relabelled.drop_duplicates(["medicine", "band", "position"])
                   ["month_header_mismatch"].sum()), "05")
    misspelled = sorted(set(map(tuple, relabelled.loc[relabelled["header_misspelled"],
                                                        ["medicine", "header"]].to_numpy())))
    log.info("relabel", "misspelled headers fixed", misspelled)
    relabels = (relabelled[relabelled["year_relabelled"]]
                .groupby(["medicine", "band", "header_year", "year"]).size())
    log.info("relabel", "bands relabelled (medicine, band, header year, year: cells)",
             {" ".join(str(part) for part in cast(tuple[object, ...], k)): int(v)
              for k, v in relabels.items()})
    found = window_counts(window)
    for name, expected in WINDOW.items():
        if default:
            log.expect(stage, name, expected, found[name], APPENDIX)
        else:
            log.skip(stage, name, expected, "data config differs from the Ch3 default", APPENDIX)
    share = _round1(found["allocation positive"] / max(found["window cells"], 1))
    if default:
        log.expect(stage, "allocation positive share (%)", 71.1, share, APPENDIX)
    aspirin = window.loc[window["medicine"] == "Aspirin 80mg", "period"]
    amlo = window.loc[window["medicine"] == "Amlodipine 10mg", "period"]
    if default:
        log.expect(stage, "Aspirin 80mg last month", "2025-09",
                   aspirin.max() if len(aspirin) else None, "Ch3 Table 3.1")
        log.expect(stage, "Amlodipine 10mg first month", "2025-01",
                   amlo.min() if len(amlo) else None, "Ch3 Table 3.1")
    blank = window[window["registered"].isna()].groupby(["medicine", "period"]).size()
    log.info(stage, "blank registered cells by block",
             {" ".join(str(part) for part in cast(tuple[object, ...], k)): int(n)
              for k, n in blank.items()},
             "never read as zero; Telmisartan 40mg 2025-10 is the known blank block")
    telmisartan = window[window["artefact_registered_blank"]]
    if default:
        log.expect(stage, "Telmisartan 40mg 2025-10 flagged cells with blank registered", 47,
                   int(telmisartan["registered"].isna().sum()), "05")
    copy = window[window["artefact_distributed_copy"]]
    same = copy[(copy["registered"] > 0) & (copy["distributed"] == copy["registered"])]
    log.info(stage, "Metformin 500mg 2025-05: stations where distributed repeats registered",
             int(len(same)), "spreadsheet artefact; distributed is not used")


# ------------------------------------------------------------------------------- tier stage
TIER_RANGES = {"high": (6.4, 18.0, 16), "medium": (18.2, 25.4, 15), "low": (27.7, 91.6, 16)}
TIER_SUPPLIED = {"high": 0.878, "medium": 0.791, "low": 0.469}


def check_tiers(log: CheckLog, tiers: pd.DataFrame, summary: pd.DataFrame, data: DataConfig,
                tier_config: TiersConfig) -> None:
    """Ch3 3.3.4 tier ranges, Table 3.2 pooled shares and the zero-share spread."""
    stage = "tiers"
    if not default_data_rules(data) or tier_config.sizes != [16, 15, 16]:
        log.skip(stage, "tier ranges", TIER_RANGES, "data or tier config differs from default")
        return
    for row in summary.to_dict("records"):
        tier = str(row["tier"])
        low, high, n = TIER_RANGES[tier]
        found = (int(row["stations"]), _round1(float(row["zero_share_min"])),
                 _round1(float(row["zero_share_max"])))
        log.expect(stage, f"{tier} tier stations and range (%)", (n, low, high), found,
                   "Ch3 3.3.4")
        log.expect(stage, f"{tier} tier pooled supplied share", TIER_SUPPLIED[tier],
                   round(float(row["pooled_supplied_share"]), 3), "Table 3.2")
    shares = tiers["zero_share"]
    log.expect(stage, "station zero-allocation share min/median/max (%)", (6.4, 20.3, 91.6),
               (_round1(shares.min()), _round1(shares.median()), _round1(shares.max())),
               "App A, noniid.txt")
    log.expect(stage, "fewest / most records with no allocation (of 729)", (47, 668),
               (int(tiers["zero_allocation_records"].min()),
                int(tiers["zero_allocation_records"].max())), "Ch1 1.2")


# ------------------------------------------------------------------------------ label stage
@dataclass(frozen=True)
class LabelReference:
    """A reference row: labelled targets per split and n(s) min/median/max."""

    train: int
    val: int
    test: int
    history: int | None
    n_train: tuple[int, float, int]
    train_shares: tuple[float, float, float] | None = None  # below, usual, surge (%)


LABEL_REFERENCES: dict[tuple[str, int, str], LabelReference] = {
    ("registered", 6, "exclude"): LabelReference(8_009, 2_058, 2_066, 5_459, (18, 191, 231),
                                                 (1.5, 84.8, 13.7)),
    ("allocation", 6, "exclude"): LabelReference(8_013, 2_094, 2_068, 5_453, (18, 192, 231),
                                                 (1.1, 90.0, 8.8)),
    ("registered", 1, "exclude"): LabelReference(8_508, 2_120, 2_115, 10_425, (23, 201, 237),
                                                 (1.6, 85.2, 13.2)),
    ("registered", 1, "label"): LabelReference(8_762, 2_171, 2_171, 10_494, (31, 205, 239),
                                               (4.4, 82.7, 12.9)),
}
DEFAULT_2025_EXCLUSIONS = {"zero_excluded": 4_428, "no_history": 733, "blank_current": 49}


def check_labels(log: CheckLog, labelled: pd.DataFrame, labels: LabelsConfig, data: DataConfig,
                 station_ids: list[str]) -> None:
    """Labelled counts per split against the reference variants; per-station checks."""
    stage = "labels"
    lab = labelled[labelled["y"].notna()]
    per_split = lab["split"].value_counts().to_dict()
    log.info(stage, "label series", labels.series)
    log.info(stage, "labelled months per split", {s: int(per_split.get(s, 0))
                                                  for s in ("history", "train", "val", "test")})
    reasons = labelled[labelled["split"].isin(["train", "val", "test"])]["label_reason"]
    reasons = {k: int(v) for k, v in reasons.value_counts().items() if k != "labelled"}
    log.info(stage, "2025 months without a label, by reason", reasons)
    key = (labels.series, labels.min_positive_history, labels.zero_current)
    reference = LABEL_REFERENCES.get(key)
    usable = default_data_rules(data) and labels.lookback_months == 12 and reference is not None
    if not usable or reference is None:
        log.skip(stage, "labelled targets per split", None,
                 f"no reference row for {key} under this data config", REFERENCE_LABELS)
        return
    found = (int(per_split.get("train", 0)), int(per_split.get("val", 0)),
             int(per_split.get("test", 0)))
    log.expect(stage, "labelled targets train/val/test", (reference.train, reference.val,
                                                          reference.test), found,
               REFERENCE_LABELS)
    log.expect(stage, "labelled history months", reference.history,
               int(per_split.get("history", 0)), REFERENCE_LABELS)
    train = lab[lab["split"] == "train"].groupby("station_id").size()
    train = train.reindex(station_ids, fill_value=0)
    log.expect(stage, "training rows per station min/median/max", reference.n_train,
               (int(train.min()), float(median(train.tolist())), int(train.max())),
               REFERENCE_LABELS)
    log.expect(stage, "stations with no training row", 0, int((train == 0).sum()),
               REFERENCE_LABELS)
    default_ratios = labels.lower_ratio == 0.7 and labels.upper_ratio == 1.5
    if reference.train_shares is not None and default_ratios:
        tr = lab[lab["split"] == "train"]["y"]
        shares = tuple(_round1(float((tr == code).mean())) for code in range(len(CLASS_NAMES)))
        log.expect(stage, "train shares below/usual/surge (%)", reference.train_shares, shares,
                   REFERENCE_LABELS)
    if key == ("registered", 6, "exclude") and default_ratios:
        log.expect(stage, "2025 months without a label, by reason", DEFAULT_2025_EXCLUSIONS,
                   {k: reasons.get(k, 0) for k in DEFAULT_2025_EXCLUSIONS}, REFERENCE_CH1)
        y25 = lab[lab["split"].isin(["train", "val", "test"])]
        below_all = y25[y25["y"] == 0].groupby("station_id").size().reindex(station_ids,
                                                                             fill_value=0)
        below_train = (y25[(y25["y"] == 0) & (y25["split"] == "train")].groupby("station_id")
                       .size().reindex(station_ids, fill_value=0))
        log.expect(stage, "stations with no below-usual month: 2025 / training months", (10, 14),
                   (int((below_all == 0).sum()), int((below_train == 0).sum())), REFERENCE_CH1)
        log.expect(stage, "stations with fewer than five below-usual months in 2025", 31,
                   int((below_all < 5).sum()), REFERENCE_CH1)


# ----------------------------------------------------------------------------- client stage
def check_clients(log: CheckLog, manifest: dict[str, object], flat: pd.DataFrame) -> None:
    """47 clients, a training row each, pooled sets keep station_id."""
    stage = "clients"
    n_train = manifest["n_train"]
    assert isinstance(n_train, dict)
    log.expect(stage, "client datasets", N_STATIONS, int(manifest["n_clients"]), "05")  # type: ignore[arg-type]
    log.expect(stage, "clients with no training row", 0,
               sum(1 for v in n_train.values() if v == 0), "05")
    log.expect(stage, "feature rows without station_id", 0, int(flat["station_id"].isna().sum()),
               "05")
    log.expect(stage, "feature rows outside train/val/test", 0,
               int((~flat["split"].isin(["train", "val", "test"])).sum()), "05")
