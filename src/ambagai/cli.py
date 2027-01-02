"""``ambagai`` command line (Typer).

``config show`` (M0), ``data build``, ``data report``, ``data correct`` and ``data accept`` (M1),
``run`` (M3), ``exp`` for tuning, pilot and exp1, ``validate check1``, ``validate check2`` and
``results report`` for exp1 (M4), ``validate check3`` and ``validate check4`` (M5), and ``exp`` and
``results report`` for exp2 and exp3, ``results check`` and ``results collect`` (M6), and
``results all`` and ``results verify`` (M7), and ``results archive``, ``results trace`` and
``results export`` (M9) do real work.
Every other command exists so that the interface is fixed and discoverable: it validates its config
options (when it takes any), then exits with status 1 and a message naming the milestone that
implements it. A stub never exits 0.

Exit statuses: 0 success, 1 command not implemented yet, 2 usage or configuration error,
3 data error (raw workbooks missing or unreadable, a data check failed, or prepared data or runs
that cannot be used), 4 a check that ran to its end and did not pass (``validate``,
``results check``, ``results verify`` and ``results trace``), 5 an experiment that is not finished
(the same command goes on where it stopped) or results that are not all there, 6 results that do not
say what their runs say (``results verify``), 130 stopped with Ctrl+C, 143 stopped by the computer
(:mod:`ambagai.stop_signal`).

Config options shared by the commands that take them:

``--experiment/-e NAME``  an experiment overlay from ``configs/experiments/``.
``--config/-c PATH``      an extra YAML overlay, applied after the experiment.
``--set/-s key=value``    repeatable override of any config key, applied last (``--set fl.K=5``).

Each command's ``--help`` text is passed as ``help=`` where the command is registered, so its
docstring can document the arguments for readers of the code without showing up in ``--help``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NoReturn

import typer

from ambagai.config.loader import ConfigError, load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.logging.command_log import LogFolderError, command_log
from ambagai.logging.outputs import detach, show_on_screen
from ambagai.stop_signal import stops_in_good_order

if TYPE_CHECKING:
    from ambagai.data.pipeline import BuildResult
    from ambagai.experiments.completeness import Completeness
    from ambagai.experiments.planner import Job
    from ambagai.experiments.validation import CheckResult
    from ambagai.logging.summary import RunSummary

app = typer.Typer(
    name="ambagai",
    help="Inclusion-aware federated learning simulation: data, runs, experiments and results.",
    no_args_is_help=True,
    add_completion=False,
    # After a crash Typer would print every local value, and those can hold the stations' ids.
    pretty_exceptions_show_locals=False,
)
config_app = typer.Typer(help="Inspect the layered configuration.", no_args_is_help=True)
data_app = typer.Typer(help="Build and report on the prepared dataset.", no_args_is_help=True)
results_app = typer.Typer(
    help="Check, collect and report experiment results.", no_args_is_help=True
)
validate_app = typer.Typer(help="Validation checks 1 to 4 (Ch3 3.5.5).", no_args_is_help=True)


@app.callback()
def every_command(ctx: typer.Context) -> None:
    """Have the computer's stop signal end every command in good order, with the reason in its log.

    Args:
        ctx: what Typer knows about this use of the program. It closes what is given to it when the
            command ends, however that happens.
    """
    ctx.with_resource(stops_in_good_order())


app.add_typer(config_app, name="config")
app.add_typer(data_app, name="data")
app.add_typer(results_app, name="results")
app.add_typer(validate_app, name="validate")

EXIT_NOT_IMPLEMENTED = 1
EXIT_USAGE = 2
EXIT_DATA = 3
EXIT_CHECK_FAILED = 4
EXIT_UNFINISHED = 5
EXIT_RESULTS_DIFFER = 6

ExperimentOption = Annotated[
    str | None, typer.Option("--experiment", "-e", help="Experiment name in configs/experiments/.")
]
ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", "-c", help="Extra YAML overlay, applied after the experiment."),
]
SetOption = Annotated[
    list[str] | None,
    typer.Option("--set", "-s", help="Override a config key, e.g. --set fl.K=5. Repeatable."),
]
SeedOption = Annotated[int | None, typer.Option("--seed", min=0, help="Run a single seed.")]
VerboseOption = Annotated[
    bool, typer.Option("--verbose", "-v", help="Also show on the screen what the log is told.")
]


class ConfigFormat(StrEnum):
    """Output format of ``config show``."""

    yaml = "yaml"
    json = "json"


def _fail(message: str, code: int) -> NoReturn:
    """Print ``ambagai: <message>`` to stderr and exit with ``code``.

    Args:
        message: the error text.
        code: the exit status (``EXIT_NOT_IMPLEMENTED``, ``EXIT_USAGE`` or ``EXIT_DATA``).

    Raises:
        typer.Exit: always, carrying ``code``.
    """
    typer.echo(f"ambagai: {message}", err=True)
    raise typer.Exit(code)


def _resolve(
    experiment: str | None, config: Path | None, overrides: list[str] | None
) -> ResolvedConfig:
    """Load the layered config, turning a config error into exit status 2.

    Args:
        experiment: experiment overlay name from ``--experiment``, or None.
        config: extra YAML overlay from ``--config``, or None.
        overrides: ``key=value`` strings from ``--set``, or None for none.

    Returns:
        The resolved config.

    Raises:
        typer.Exit: with ``EXIT_USAGE`` when the config cannot be loaded or validated.
    """
    try:
        return load_config(experiment=experiment, config=config, overrides=overrides or [])
    except ConfigError as error:
        _fail(str(error), EXIT_USAGE)


@contextmanager
def _logged(
    output: Path,
    command: str,
    config: ResolvedConfig,
    options: Mapping[str, object],
    data_errors: tuple[type[Exception], ...],
    verbose: bool = False,
) -> Iterator[None]:
    """Run a data command with a log, and end it with a short message when the data is the problem.

    A person without programming background can act on such a message; the log has the details. Any
    other error is a bug and keeps its traceback.

    Args:
        output: the folder with the command's output; the log goes under it.
        command: the command's name, for the log folder.
        config: the resolved config.
        options: the command's other options, for the log.
        data_errors: the errors that mean a problem with the data.
        verbose: also show the log's events on the screen (``--verbose``).

    Yields:
        Nothing; the command runs inside the block.

    Raises:
        typer.Exit: with ``EXIT_DATA`` on a data error, or when the log has no place to go.
    """
    if verbose:
        show_on_screen(logging.INFO)
    folder: Path | None = None
    try:
        with command_log(output, command, config, options) as folder:
            yield
    except LogFolderError as error:
        _fail(str(error), EXIT_DATA)
    except data_errors as error:
        _fail(f"{error}\nlog: {folder}", EXIT_DATA)
    typer.echo(f"log: {folder}")


@config_app.command(
    "show",
    help="Print the resolved config (base, experiment, --config, --set) with derived values.",
)
def config_show(
    experiment: ExperimentOption = None,
    config: ConfigOption = None,
    set_: SetOption = None,
    output_format: Annotated[
        ConfigFormat, typer.Option("--format", help="Output format.")
    ] = ConfigFormat.yaml,
) -> None:
    """Print the resolved config (base, experiment, --config, --set) with derived values.

    Args:
        experiment: experiment overlay name (``--experiment``).
        config: extra YAML overlay (``--config``).
        set_: ``key=value`` overrides (``--set``).
        output_format: ``yaml`` (default) or ``json`` (``--format``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error.
    """
    resolved = _resolve(experiment, config, set_)
    if output_format is ConfigFormat.json:
        typer.echo(resolved.model_dump_json(indent=2))
    else:
        typer.echo(resolved.to_yaml(), nl=False)


@data_app.command(
    "build",
    help="Build interim and processed data from data/raw and assert every expected count (M1).",
)
def data_build(
    config: ConfigOption = None,
    set_: SetOption = None,
    force: Annotated[bool, typer.Option(help="Rebuild even if outputs exist.")] = False,
    verbose: VerboseOption = False,
) -> None:
    """Build interim and processed data from data/raw and assert every expected count (M1).

    Runs the stage chain of ``ambagai.data.pipeline.build`` from the current folder (the
    repository root) and prints what ran and the check counts. Its log goes into a folder of its own
    under ``data/processed/logs/``.

    Args:
        config: extra YAML overlay (``--config``).
        set_: ``key=value`` overrides (``--set``).
        force: rebuild every stage even when its outputs are up to date (``--force``).
        verbose: also show the log on the screen (``--verbose``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error, or ``EXIT_DATA`` when the raw
            workbooks are missing, renamed or unreadable, a recorded correction no longer
            matches its cell, or a data check failed.
    """
    # Imported here so that commands which never touch the data stay quick to start.
    from ambagai.data.checks import DataCheckError
    from ambagai.data.clients import ClientError
    from ambagai.data.corrections import CorrectionError
    from ambagai.data.ingest import IngestError
    from ambagai.data.paths import DataPaths
    from ambagai.data.pipeline import build
    from ambagai.data.quality import QualityError
    from ambagai.data.relabel import RelabelError
    from ambagai.data.window import DuplicateCellError

    data_errors = (
        DataCheckError,
        IngestError,
        CorrectionError,
        QualityError,
        RelabelError,
        DuplicateCellError,
        ClientError,
    )

    resolved = _resolve(None, config, set_)
    output = DataPaths.from_config(resolved, Path.cwd()).processed
    options = {"config": config, "set": set_, "force": force}
    with _logged(output, "data-build", resolved, options, data_errors, verbose):
        result = build(resolved, Path.cwd(), force=force)
        _echo_build_summary(result)


def _echo_build_summary(result: BuildResult) -> None:
    """Print the stages run and skipped, the check counts and the main output paths.

    Args:
        result: what ``build`` returned.
    """
    counts = result.log.counts()
    typer.echo(f"stages run: {', '.join(result.ran) or 'none'}")
    typer.echo(f"stages up to date: {', '.join(result.skipped) or 'none'}")
    typer.echo(
        f"checks: {counts['pass']} passed, {counts['fail']} failed, {counts['info']} findings, "
        f"{counts['skipped']} skipped"
    )
    typer.echo(f"features: {result.outputs['features']}")
    typer.echo(f"cleaning log: {result.outputs['cleaning_log']}")


@data_app.command(
    "report",
    help="Write the prepared-dataset summary and characterization tables, T-data-1 to 3 (M1).",
)
def data_report(
    config: ConfigOption = None,
    set_: SetOption = None,
    verbose: VerboseOption = False,
) -> None:
    """Write the prepared-dataset summary and characterization tables, T-data-1 to 3 (M1).

    Reads the outputs of ``data build`` and writes each table under ``results/tables/`` as
    Markdown and CSV, with a ``.meta.json`` that names the build, printing one line per table.

    Args:
        config: extra YAML overlay (``--config``).
        set_: ``key=value`` overrides (``--set``).
        verbose: also show the log on the screen (``--verbose``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error, or ``EXIT_DATA`` when ``data build``
            has not been run yet.
    """
    # Imported here for the same start-up reason as in ``data_build``.
    from ambagai.data.paths import DataPaths
    from ambagai.data.pipeline import ReportError, report
    from ambagai.reporting.data_tables import record_data_tables

    resolved = _resolve(None, config, set_)
    output = DataPaths.from_config(resolved, Path.cwd()).tables
    options = {"config": config, "set": set_}
    with _logged(output, "data-report", resolved, options, (ReportError,), verbose):
        tables = report(resolved, Path.cwd())
        record_data_tables(tables, resolved, Path.cwd())
        for path in tables.values():
            typer.echo(f"wrote {path} (and .csv, .meta.json)")


WorkbookArgument = Annotated[
    str, typer.Argument(help="Workbook file name, as the quality report shows it.")
]
CellArgument = Annotated[str, typer.Argument(help="Cell address, such as P6.")]
NoteOption = Annotated[
    str, typer.Option("--note", help="Why, for example: checked the paper logbook.")
]
SheetOption = Annotated[
    str | None, typer.Option("--sheet", help="Sheet name, needed only if the workbook has several.")
]


@data_app.command(
    "correct",
    help="Record a confirmed fix of a typing slip in one workbook cell (applied by data build).",
)
def data_correct(
    workbook: WorkbookArgument,
    cell: CellArgument,
    value: Annotated[str, typer.Argument(help="The corrected value, as it should be typed.")],
    note: NoteOption,
    sheet: SheetOption = None,
    config: ConfigOption = None,
    set_: SetOption = None,
) -> None:
    """Record a confirmed fix of a typing slip in one workbook cell.

    Writes one entry to the corrections file inside the dataset folder; the next ``data build``
    applies it. The workbook itself is never changed.

    Args:
        workbook: workbook file name.
        cell: cell address.
        value: the corrected value.
        note: why the fix was made (``--note``).
        sheet: sheet name (``--sheet``), when the workbook has more than one.
        config: extra YAML overlay (``--config``).
        set_: ``key=value`` overrides (``--set``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error, or ``EXIT_DATA`` when the cell
            cannot be found.
    """
    _record(workbook, cell, value, note, sheet, config, set_)


@data_app.command(
    "accept",
    help="Record that a flagged workbook cell is right as typed (it is then no longer flagged).",
)
def data_accept(
    workbook: WorkbookArgument,
    cell: CellArgument,
    note: NoteOption,
    sheet: SheetOption = None,
    config: ConfigOption = None,
    set_: SetOption = None,
) -> None:
    """Record that a flagged workbook cell is right as typed.

    Args:
        workbook: workbook file name.
        cell: cell address.
        note: why the value is right (``--note``).
        sheet: sheet name (``--sheet``), when the workbook has more than one.
        config: extra YAML overlay (``--config``).
        set_: ``key=value`` overrides (``--set``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error, or ``EXIT_DATA`` when the cell
            cannot be found.
    """
    _record(workbook, cell, None, note, sheet, config, set_)


def _record(
    workbook: str,
    cell: str,
    value: str | None,
    note: str,
    sheet: str | None,
    config: Path | None,
    set_: list[str] | None,
) -> None:
    """Write one decision with ``record_decision`` and print what was recorded and where.

    Args:
        workbook: workbook file name.
        cell: cell address.
        value: the corrected value, or None to accept the cell as typed.
        note: why the decision was made.
        sheet: sheet name, or None for the workbook's only sheet.
        config: extra YAML overlay, or None.
        set_: ``key=value`` overrides, or None.

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error, or ``EXIT_DATA`` when the cell
            cannot be found or there is no cell table yet.
    """
    # Imported here for the same start-up reason as in ``data_build``.
    from ambagai.data.corrections import CorrectionError
    from ambagai.data.decide import record_decision
    from ambagai.data.ingest import medicine_from_filename
    from ambagai.data.paths import DataPaths

    resolved = _resolve(None, config, set_)
    output = DataPaths.from_config(resolved, Path.cwd()).processed
    command = "data-accept" if value is None else "data-correct"
    # By its medicine, because the file name can hold the name of the person who sent it.
    medicine = medicine_from_filename(Path(workbook))
    options = {"medicine": medicine, "sheet": sheet, "cell": cell, "value": value, "note": note}
    with _logged(output, command, resolved, options, (CorrectionError,)):
        path, decision = record_decision(
            resolved, Path.cwd(), workbook, cell, value=value, note=note, sheet=sheet
        )
        what = "accepted as typed" if value is None else f"corrected to {value!r}"
        typer.echo(
            f"{decision.workbook}, {decision.sheet}!{decision.cell}: {decision.original!r} {what}"
        )
        typer.echo(f"recorded in {path}; run `ambagai data build` to apply it")


@app.command("run", help="Run one federated simulation for a config and seed.")
def run(
    config: Annotated[Path, typer.Option("--config", "-c", help="Run config YAML.")],
    seed: Annotated[int, typer.Option("--seed", min=0, help="Seed for this run.")],
    set_: SetOption = None,
    out_dir: Annotated[
        Path | None,
        typer.Option(
            "--out-dir", help="Run folder. Default: runs/<config name>/<condition>/seed_<seed>."
        ),
    ] = None,
    verbose: VerboseOption = False,
) -> None:
    """Run one federated simulation for a config and seed.

    Reads the prepared data of the current folder (the repository root), plays the T rounds and
    writes one run folder. The config file's name is the experiment's name in the folder path.

    Args:
        config: the run config YAML (``--config``).
        seed: the seed for this run (``--seed``).
        set_: ``key=value`` overrides (``--set``).
        out_dir: the run folder (``--out-dir``).
        verbose: also show the log on the screen as the run goes on (``--verbose``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` when a setting or the run folder cannot be used,
            ``EXIT_DATA`` when the prepared data is missing, stale or unusable, or
            ``EXIT_NOT_IMPLEMENTED`` when the engine, mechanism or floor is not built yet.
    """
    # Imported here so that commands which never train stay quick to start.
    from ambagai.availability.scenarios import ScenarioError
    from ambagai.engine.conditions import StationOrderError
    from ambagai.engine.evaluate import EvaluationError
    from ambagai.engine.launch import build_engine, choose_run_folder
    from ambagai.logging.provenance import ProvenanceError
    from ambagai.logging.run_folder import RunFolderError
    from ambagai.timing.draws import TimingError
    from ambagai.training.examples import ExamplesError
    from ambagai.training.prepared import PreparedDataError
    from ambagai.training.sgd import TrainingError

    # Expected problems end as one message. Anything else is a bug and keeps its traceback.
    data_errors = (
        PreparedDataError,
        ExamplesError,
        StationOrderError,
        EvaluationError,
        ProvenanceError,
    )
    setting_errors = (ScenarioError, TimingError, TrainingError)

    resolved = _resolve(None, config, set_)
    root = Path.cwd()
    if verbose:
        show_on_screen(logging.INFO)
    try:
        engine = build_engine(resolved, root)
        folder = choose_run_folder(resolved, seed, config.stem, root, out_dir)
    except NotImplementedError as error:
        _fail(str(error), EXIT_NOT_IMPLEMENTED)
    except RunFolderError as error:
        _fail(str(error), EXIT_USAGE)
    try:
        summary = engine.run(resolved, seed, folder)
    except RunFolderError as error:
        # Said without a log, because the folder may be another run's.
        _fail(str(error), EXIT_USAGE)
    except NotImplementedError as error:
        _fail(_with_log(error, folder), EXIT_NOT_IMPLEMENTED)
    except data_errors as error:
        _fail(_with_log(error, folder), EXIT_DATA)
    except setting_errors as error:
        _fail(_with_log(error, folder), EXIT_USAGE)
    _echo_run_summary(summary, folder)


def _with_log(error: Exception, folder: Path) -> str:
    """Add to an error's message where the log of the stopped run is.

    Args:
        error: what stopped the run.
        folder: the run's final folder.

    Returns:
        The message, with a second line when there is a log.
    """
    from ambagai.logging.run_folder import log_of_stopped_run

    log = log_of_stopped_run(folder)
    return str(error) if log is None else f"{error}\nlog: {log}"


def _echo_run_summary(summary: RunSummary, folder: Path) -> None:
    """Print where a finished run is and its main numbers.

    Args:
        summary: what the engine returned.
        folder: the run folder.
    """
    metrics = summary.metrics
    typer.echo(f"finished {summary.condition_id}, seed {summary.seed}: {summary.T} rounds")
    typer.echo(f"balanced accuracy, validation: {metrics['overall_val_ba_final']:.3f}")
    typer.echo(f"balanced accuracy, test: {metrics['overall_test_ba']:.3f}")
    if summary.failures.attempts:
        typer.echo(
            f"failed trainings: {summary.failures.recovered} recovered, "
            f"{summary.failures.skipped} skipped"
        )
    typer.echo(f"final model: {summary.final_model_hash}")
    typer.echo(f"run folder: {folder}")


@app.command("exp", help="Run every condition and seed of a named experiment, or go on with it.")
def exp(
    name: Annotated[str, typer.Argument(help="Experiment name, e.g. tuning, exp2 or exp3.")],
    set_: SetOption = None,
    dry_run: Annotated[bool, typer.Option(help="List the runs without doing them.")] = False,
    workers: Annotated[
        int | None,
        typer.Option(min=1, help="Runs side by side. Default: what cores and free memory allow."),
    ] = None,
    freeze: Annotated[
        bool,
        typer.Option(help="Write the chosen settings to configs/base.yaml and docs/decisions.md."),
    ] = False,
) -> None:
    """Run every condition and seed of a named experiment, or go on with it.

    Finished runs are kept, so the same command goes on after a stop. The tables go to
    ``results/<name>/``, the runs and the log to ``runs/<name>/``.

    Args:
        name: the experiment name, also of its YAML in ``configs/experiments/``.
        set_: ``key=value`` overrides (``--set``). With any but ``engine.*`` and ``log.*`` the
            tables are marked as a trial and go to ``results/<name>/trial/``.
        dry_run: list the runs without doing them (``--dry-run``).
        workers: runs side by side (``--workers``).
        freeze: write what the experiment chose into the base config (``--freeze``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error or an unknown experiment, ``EXIT_DATA``
            when the prepared data cannot be used, or ``EXIT_UNFINISHED`` when the experiment could
            not be finished.
    """
    _resolve(name, None, set_)
    # Imported here so that commands which never train stay quick to start.
    from ambagai.experiments.planner import PlanError
    from ambagai.experiments.runner import plan_jobs, run_experiment, why_trial
    from ambagai.training.prepared import PreparedDataError

    _known_experiment(name)
    overrides, root = set_ or [], Path.cwd()
    try:
        if freeze and why_trial(name, overrides):
            _fail("--freeze does not go with a changed setting (--set)", EXIT_USAGE)
        if dry_run:
            _echo_plan(plan_jobs(name, root, overrides))
            return
        with _progress_on_screen():
            conclusion, log = run_experiment(name, root, overrides, workers, freeze)
    except ConfigError as error:
        _fail(str(error), EXIT_USAGE)
    except PlanError as error:
        _fail(str(error), EXIT_UNFINISHED)
    except (PreparedDataError, LogFolderError) as error:
        _fail(str(error), EXIT_DATA)
    for line in [*conclusion.lines, *(f"wrote {path}" for path in conclusion.files)]:
        typer.echo(line)
    typer.echo(f"log: {log}")


@contextmanager
def _progress_on_screen() -> Iterator[None]:
    """Show what a plan does while it works, because it can take hours.

    Yields:
        Nothing; the screen is taken off again at the end.
    """
    screen = show_on_screen(logging.INFO)
    try:
        yield
    finally:
        detach(screen)


def _echo_plan(jobs: Sequence[Job]) -> None:
    """Print the conditions of a plan and how many of their runs have a finished folder.

    Args:
        jobs: the runs.
    """
    by_condition: dict[str, list[Job]] = {}
    for job in jobs:
        by_condition.setdefault(job.condition.label, []).append(job)
    for label, runs in by_condition.items():
        done = sum(job.folder.is_dir() for job in runs)
        typer.echo(f"{runs[0].config.condition_id()}  {done} of {len(runs)} seeds  {label}")
    done = sum(job.folder.is_dir() for job in jobs)
    typer.echo(f"{len(by_condition)} conditions, {len(jobs)} runs, {done} of them done")


ExperimentArgument = Annotated[str, typer.Argument(help="Experiment name, e.g. exp1.")]


def _check_runs(experiment: str, config: Path | None, overrides: Sequence[str]) -> Completeness:
    """Run the completeness check inside a command's log, and print what it found.

    Args:
        experiment: experiment name.
        config: extra YAML overlay.
        overrides: ``key=value`` overrides.

    Returns:
        What it found.
    """
    from ambagai.experiments.completeness import check_completeness
    from ambagai.experiments.completeness_events import log_completeness
    from ambagai.experiments.completeness_text import describe

    result = check_completeness(experiment, Path.cwd(), overrides, config)
    log_completeness(result)
    for line in describe(result):
        typer.echo(line)
    return result


def _known_experiment(experiment: str) -> None:
    """End the command when there is no experiment with this name.

    Args:
        experiment: experiment name.

    Raises:
        typer.Exit: with ``EXIT_USAGE``.
    """
    from ambagai.config.registry import UnknownOptionError
    from ambagai.experiments.catalog import EXPERIMENTS

    try:
        EXPERIMENTS.validate(experiment)
    except UnknownOptionError as error:
        _fail(str(error), EXIT_USAGE)


@results_app.command(
    "check", help="Check that every run of an experiment is there, whole and comparable (M6)."
)
def results_check(
    experiment: ExperimentArgument,
    config: ConfigOption = None,
    set_: SetOption = None,
    verbose: VerboseOption = False,
) -> None:
    """Check that every run of an experiment is there, whole and comparable (M6).

    Trains nothing and changes no run. Settings that were changed for the runs have to be given here
    too. A set with other settings than the experiment's own can pass only as a small version.

    Args:
        experiment: experiment name.
        config: extra YAML overlay (``--config``).
        set_: ``key=value`` overrides (``--set``).
        verbose: also show the log on the screen (``--verbose``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error or an unknown experiment, ``EXIT_DATA``
            when the plan itself cannot be made, or ``EXIT_CHECK_FAILED`` when the check does not
            pass.
    """
    # Imported here for the same start-up reason as in ``data_build``.
    from ambagai.experiments.planner import PlanError
    from ambagai.training.prepared import PreparedDataError

    _known_experiment(experiment)
    resolved = _resolve(experiment, config, set_)
    output = Path.cwd() / "results" / experiment
    options = {"experiment": experiment, "config": config, "set": set_}
    errors = (PlanError, PreparedDataError)
    with _logged(output, "results-check", resolved, options, errors, verbose):
        result = _check_runs(experiment, config, set_ or [])
    if not result.passed:
        raise typer.Exit(EXIT_CHECK_FAILED)


@results_app.command(
    "collect", help="Gather the runs of an experiment into one table, one row per run (M6)."
)
def results_collect(
    experiment: ExperimentArgument,
    config: ConfigOption = None,
    set_: SetOption = None,
    out_dir: Annotated[
        Path | None,
        typer.Option(help="Where the table goes. Default: results/<experiment>."),
    ] = None,
    verbose: VerboseOption = False,
) -> None:
    """Gather the runs of an experiment into one table, one row per run (M6).

    Writes ``runs.parquet`` from the runs that are there. The ones that are missing or damaged are
    named, and the table then goes into the folder ``trial``.

    Args:
        experiment: experiment name.
        config: extra YAML overlay (``--config``).
        set_: ``key=value`` overrides (``--set``).
        out_dir: where the table goes (``--out-dir``).
        verbose: also show the log on the screen (``--verbose``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error or an unknown experiment, or ``EXIT_DATA``
            when the plan itself cannot be made or no run can be read.
    """
    # Imported here for the same start-up reason as in ``data_build``.
    from ambagai.experiments.planner import PlanError
    from ambagai.logging.finished_run import FinishedRunError
    from ambagai.reporting.run_table import write_run_table
    from ambagai.training.prepared import PreparedDataError

    _known_experiment(experiment)
    resolved = _resolve(experiment, config, set_)
    output = out_dir or Path.cwd() / "results" / experiment
    options = {"experiment": experiment, "config": config, "set": set_, "out_dir": out_dir}
    errors = (PlanError, PreparedDataError, FinishedRunError)
    with _logged(output, "results-collect", resolved, options, errors, verbose):
        result = _check_runs(experiment, config, set_ or [])
        table = write_run_table(output, result)
        if table:
            typer.echo(f"wrote {table.path}: {table.rows} of {len(result.checked)} planned runs")
    if table is None:
        _fail("no run can be read, so no table was written", EXIT_DATA)


@results_app.command(
    "report", help="Write the tables and figures of an experiment from its finished runs (M4)."
)
def results_report(
    experiment: Annotated[
        str, typer.Option("--experiment", "-e", help="Experiment name, e.g. exp1.")
    ],
    config: ConfigOption = None,
    set_: SetOption = None,
    out_dir: Annotated[
        Path | None,
        typer.Option(help="Where tables and figures go. Default: results/<experiment>."),
    ] = None,
    verbose: VerboseOption = False,
) -> None:
    """Write the tables and figures of an experiment from its finished runs (M4).

    Trains nothing. The completeness check looks at the runs first: damaged runs and runs that
    cannot be compared stop the report, and with missing ones it is a trial. Settings that were
    changed for the runs with ``--set`` have to be given here too, because only runs with exactly
    these settings are used. Numbers that are not results yet go into a folder ``trial`` and are
    marked.

    Args:
        experiment: experiment name (``--experiment``).
        config: extra YAML overlay (``--config``).
        set_: ``key=value`` overrides (``--set``).
        out_dir: where tables and figures go (``--out-dir``).
        verbose: also show the log on the screen (``--verbose``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error or for an experiment without a report, or
            ``EXIT_DATA`` when the finished runs are missing, damaged or cannot be compared.
    """
    # Imported here for the same start-up reason as in ``data_build``.
    from ambagai.config.registry import UnknownOptionError
    from ambagai.experiments.planner import PlanError
    from ambagai.logging.finished_run import FinishedRunError
    from ambagai.reporting.catalog import REPORTS, write_report
    from ambagai.reporting.checked import UncheckedRunsError, read_checked_input
    from ambagai.reporting.run_groups import GroupError
    from ambagai.stats.pairs import PairError
    from ambagai.training.prepared import PreparedDataError

    try:
        REPORTS.validate(experiment)
    except UnknownOptionError as error:
        _fail(str(error), EXIT_USAGE)
    resolved = _resolve(experiment, config, set_)
    output = out_dir or Path.cwd() / "results" / experiment
    options = {"experiment": experiment, "config": config, "set": set_, "out_dir": out_dir}
    # A plan error here means that an earlier experiment has not decided a setting yet.
    errors = (
        UncheckedRunsError,
        FinishedRunError,
        GroupError,
        PairError,
        PlanError,
        PreparedDataError,
    )
    with _logged(output, "results-report", resolved, options, errors, verbose):
        data = read_checked_input(experiment, Path.cwd(), config, set_ or [])
        for path in write_report(experiment, output, data):
            typer.echo(f"wrote {path}")


@results_app.command(
    "all", help="Make every table and figure of the study again from the runs (M7, M8)."
)
def results_all(
    config: ConfigOption = None,
    set_: SetOption = None,
    verbose: VerboseOption = False,
) -> None:
    """Make every table and figure of the study again from the finished runs (M7, M8).

    Trains nothing. The experiments come in the order of the study, with what one hands to the
    next: ``results/tau.json`` and ``results/exp2_choice.json``. The sensitivity runs follow as soon
    as one of them is there, and then the robustness tables, which put them beside Experiment 3. One
    that lacks runs is named with what it leaves open, and the others are made all the same.

    Args:
        config: extra YAML overlay (``--config``), for all three.
        set_: ``key=value`` overrides (``--set``), for all three. With them it is a small version.
        verbose: also show the log on the screen (``--verbose``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error, ``EXIT_DATA`` when the runs of an
            experiment cannot be used, or ``EXIT_UNFINISHED`` when some are missing.
    """
    # Imported here for the same start-up reason as in ``data_build``.
    from ambagai.study.remake import State, remake_study
    from ambagai.study.remake_text import describe_remade
    from ambagai.study.robustness import make_robustness

    resolved, root = _resolve(None, config, set_), Path.cwd()
    results = root / "results"
    with _logged(results, "results-all", resolved, {"config": config, "set": set_}, (), verbose):
        remade = remake_study(root, results, set_ or [], config)
        robustness = make_robustness(remade, results, set_ or [], config)
        for line in describe_remade(remade, root, robustness):
            typer.echo(line)
    is_unusable = robustness is not None and robustness.is_unusable
    if is_unusable or any(one.state is State.unusable for one in remade):
        raise typer.Exit(EXIT_DATA)
    if not all(one.is_whole for one in remade):
        raise typer.Exit(EXIT_UNFINISHED)


@results_app.command(
    "verify", help="Check that the results of the study match their runs (M7, M8)."
)
def results_verify(
    config: ConfigOption = None,
    set_: SetOption = None,
    verbose: VerboseOption = False,
) -> None:
    """Check that the results of the study match their runs (M7, M8).

    Changes nothing in ``results/``. Makes every file again in a folder that is thrown away and
    compares them value by value, works the main numbers out once more straight from the run
    folders, and asks whether the runs come from a clean checkout with the frozen settings.

    Args:
        config: extra YAML overlay (``--config``), for all three.
        set_: ``key=value`` overrides (``--set``), for all three, as they were for the runs.
        verbose: also show the log on the screen (``--verbose``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error, ``EXIT_RESULTS_DIFFER`` when a file does
            not say what the runs say, ``EXIT_CHECK_FAILED`` when the runs are not from a clean
            checkout with the frozen settings, or ``EXIT_UNFINISHED`` when an experiment could not
            be checked because its runs are not all here.
    """
    # Imported here for the same start-up reason as in ``data_build``.
    from ambagai.study.verify import verify_study
    from ambagai.study.verify_text import describe_verified

    resolved, root = _resolve(None, config, set_), Path.cwd()
    results = root / "results"
    with _logged(results, "results-verify", resolved, {"config": config, "set": set_}, (), verbose):
        found = verify_study(root, results, set_ or [], config)
        for line in describe_verified(found):
            typer.echo(line)
    if found.differences:
        raise typer.Exit(EXIT_RESULTS_DIFFER)
    if not found.origin.is_clean:
        raise typer.Exit(EXIT_CHECK_FAILED)
    if found.not_checked or found.robustness_open:
        raise typer.Exit(EXIT_UNFINISHED)


TrialOption = Annotated[
    bool, typer.Option("--trial", help="For a small version: look at the trials too.")
]


@results_app.command(
    "archive", help="Keep the summaries of every run that the results name, and list them (M9)."
)
def results_archive(
    trial: TrialOption = False,
    verbose: VerboseOption = False,
) -> None:
    """Keep the summaries of every run that the results name, and list them (M9).

    Writes one archive and one list for each experiment into ``results/run-summaries/``. The list
    is for the repository and the archive is not. An archive from before stays when some of its runs
    are not on this computer.

    Args:
        trial: archive the runs of the trials instead, into a folder ``trial`` (``--trial``).
        verbose: also show the log on the screen (``--verbose``).

    Raises:
        typer.Exit: with ``EXIT_DATA`` when a list from before is damaged, or ``EXIT_UNFINISHED``
            when there are no results yet, or runs that they name are not to be found.
    """
    # Imported here for the same start-up reason as in ``data_build``.
    from ambagai.trace.archive import archive_runs
    from ambagai.trace.check_text import describe_archive
    from ambagai.trace.run_lists import RunListError

    resolved, root = _resolve(None, None, None), Path.cwd()
    results = root / "results"
    with _logged(results, "results-archive", resolved, {"trial": trial}, (RunListError,), verbose):
        result = archive_runs(root, results, trial)
        for line in describe_archive(result, root):
            typer.echo(line)
    if result.lost or not result.outputs:
        raise typer.Exit(EXIT_UNFINISHED)


@results_app.command(
    "trace", help="Check that every table, figure and quoted number leads back to its runs (M9)."
)
def results_trace(
    chapter: Annotated[
        Path | None,
        typer.Option(help="A text file, such as the results chapter: look for its numbers too."),
    ] = None,
    table: Annotated[
        list[str] | None,
        typer.Option(
            help="With --chapter: only look in this table, such as exp3/tables/T-exp3. Repeatable."
        ),
    ] = None,
    trial: TrialOption = False,
    verbose: VerboseOption = False,
) -> None:
    """Check that every table, figure and quoted number leads back to its runs (M9).

    Changes nothing. Every output in ``results/`` needs a row in ``results/README.md`` and a
    ``.meta.json`` whose runs are known, from their folders or from the lists of archived runs. With
    a text, each of its numbers is looked for in the tables.

    Args:
        chapter: a plain text file whose numbers are looked for (``--chapter``).
        table: the tables that the text is about; all when left out (``--table``).
        trial: look at the trials as well (``--trial``).
        verbose: also show the log on the screen (``--verbose``).

    Raises:
        typer.Exit: with ``EXIT_DATA`` when the guide, a list, a result file or the text cannot be
            read, ``EXIT_CHECK_FAILED`` when something does not lead back to its runs, or
            ``EXIT_UNFINISHED`` when something that the guide names is missing.
    """
    # Imported here for the same start-up reason as in ``data_build``.
    from ambagai.study.file_values import UnreadableFileError
    from ambagai.trace import events
    from ambagai.trace.chapter import ChapterError, only_from, trace_chapter
    from ambagai.trace.check import trace_results
    from ambagai.trace.check_text import describe_chapter, describe_trace
    from ambagai.trace.guide import GuideError
    from ambagai.trace.run_lists import RunListError

    if table and not chapter:
        raise typer.BadParameter("it needs --chapter FILE, the text to hold against the table")
    resolved, root = _resolve(None, None, None), Path.cwd()
    results = root / "results"
    options = {"chapter": chapter.name if chapter else None, "table": table or [], "trial": trial}
    errors = (GuideError, RunListError, UnreadableFileError, ChapterError)
    with _logged(results, "results-trace", resolved, options, errors, verbose):
        found = trace_results(root, results, trial)
        events.log_traced(found)
        text = None
        if chapter:
            outputs = only_from([one.output for one in found.outputs], table or [])
            text = trace_chapter(chapter, results, outputs)
            events.log_chapter(text)
        for line in [*(describe_chapter(text) if text else []), *describe_trace(found)]:
            typer.echo(line)
    if not found.is_sound or (text and text.not_found):
        raise typer.Exit(EXIT_CHECK_FAILED)
    if found.waiting:
        raise typer.Exit(EXIT_UNFINISHED)


@results_app.command(
    "export", help="Put every table and figure on one page in the look of the thesis (M9)."
)
def results_export(
    trial: TrialOption = False,
    verbose: VerboseOption = False,
) -> None:
    """Put every table and figure on one page in the look of the thesis (M9).

    Writes ``results/thesis-tables.html``. A browser opens it, and a table can be copied from there
    into the thesis document. It calculates nothing.

    Args:
        trial: show the trials instead, each marked, on a page of their own (``--trial``).
        verbose: also show the log on the screen (``--verbose``).

    Raises:
        typer.Exit: with ``EXIT_DATA`` when the guide or a table cannot be read, or
            ``EXIT_UNFINISHED`` when there is nothing to show or something had to stay out.
    """
    # Imported here for the same start-up reason as in ``data_build``.
    from ambagai.export.shown_table import ShownTableError
    from ambagai.export.thesis_page import export_page
    from ambagai.trace.check_text import describe_made_before
    from ambagai.trace.guide import GuideError
    from ambagai.trace.outputs import NO_HASHES

    resolved, root = _resolve(None, None, None), Path.cwd()
    results = root / "results"
    errors = (GuideError, ShownTableError)
    with _logged(results, "results-export", resolved, {"trial": trial}, errors, verbose):
        done = export_page(results, trial)
        typer.echo(f"{done.tables} tables and {done.figures} figures on one page")
        typer.echo(f"wrote {done.path.relative_to(root).as_posix()}")
        for place, why in done.left_out.items():
            # Those from before the hashes get one line together.
            if reasons := [reason for reason in why if reason != NO_HASHES]:
                typer.echo(f"left out: {place}: {'; '.join(reasons)}")
        for line in describe_made_before(done.made_before):
            typer.echo(f"left out: {line}")
    if done.left_out or not done.tables + done.figures:
        raise typer.Exit(EXIT_UNFINISHED)


WorkersOption = Annotated[
    int | None,
    typer.Option(
        "--workers",
        min=1,
        help="Trainings side by side. Default: what cores and free memory allow.",
    ),
]


@validate_app.command(
    "check1", help="Compare federated training of all stations with pooled training (M4)."
)
def validate_check1(
    config: ConfigOption = None,
    set_: SetOption = None,
    seed: SeedOption = None,
    workers: WorkersOption = None,
) -> None:
    """Run validation check 1 and write its report under ``results/validation/``.

    Finished trainings in ``runs/validation_check1/`` are used again, so a stopped check goes on
    where it was.

    Args:
        config: extra YAML overlay (``--config``).
        set_: ``key=value`` overrides (``--set``).
        seed: a single seed for a quick try (``--seed``); all of ``exp.seeds`` by default.
        workers: how many trainings at once (``--workers``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error, ``EXIT_DATA`` when the prepared data
            cannot be used, ``EXIT_UNFINISHED`` when a training could not be finished, or
            ``EXIT_CHECK_FAILED`` when the check does not pass.
    """
    # Imported here so that commands which never validate stay quick to start.
    from ambagai.experiments.check1.run import run_check1
    from ambagai.experiments.planner import PlanError
    from ambagai.experiments.validation import validation_folder
    from ambagai.training.prepared import PreparedDataError

    resolved, root = _resolve("validation_check1", config, set_), Path.cwd()
    seeds = resolved.exp.seeds if seed is None else [seed]
    options = {"config": config, "set": set_, "seeds": seeds, "workers": workers}
    folder = validation_folder(root)
    try:
        # The trainings take minutes, so their progress is always shown.
        with (
            _progress_on_screen(),
            _logged(folder, "validate-check1", resolved, options, (PreparedDataError,)),
        ):
            result = run_check1(resolved, seeds, root, workers)
            _echo_check(result)
    except PlanError as error:
        _fail(str(error), EXIT_UNFINISHED)
    if not result.passed:
        raise typer.Exit(EXIT_CHECK_FAILED)


@validate_app.command(
    "check2", help="Compare observed with assigned availability in every scenario (M4)."
)
def validate_check2(
    config: ConfigOption = None,
    set_: SetOption = None,
    seed: SeedOption = None,
    verbose: VerboseOption = False,
) -> None:
    """Run validation check 2 and write its report under ``results/validation/``.

    Args:
        config: extra YAML overlay (``--config``).
        set_: ``key=value`` overrides (``--set``).
        seed: the seed to draw with (``--seed``); the first of ``exp.seeds`` by default.
        verbose: also show the log on the screen (``--verbose``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error, ``EXIT_DATA`` when the prepared data
            cannot be used, or ``EXIT_CHECK_FAILED`` when the check does not pass.
    """
    # Imported here so that commands which never validate stay quick to start.
    from ambagai.experiments.check2.run import run_check2
    from ambagai.experiments.validation import validation_folder
    from ambagai.training.prepared import PreparedDataError

    resolved, root = _resolve("validation_check2", config, set_), Path.cwd()
    chosen = resolved.exp.seeds[0] if seed is None else seed
    options = {"config": config, "set": set_, "seed": chosen}
    folder = validation_folder(root)
    with _logged(folder, "validate-check2", resolved, options, (PreparedDataError,), verbose):
        result = run_check2(resolved, chosen, root)
        _echo_check(result)
    if not result.passed:
        raise typer.Exit(EXIT_CHECK_FAILED)


@validate_app.command(
    "check3", help="Work the participation floor out again from what the runs wrote down (M5)."
)
def validate_check3(
    config: ConfigOption = None,
    set_: SetOption = None,
    seed: SeedOption = None,
    workers: WorkersOption = None,
) -> None:
    """Run validation check 3 and write its report under ``results/validation/``.

    Finished runs in ``runs/validation_check3/`` are used again, so a stopped check goes on where it
    was.

    Args:
        config: extra YAML overlay (``--config``).
        set_: ``key=value`` overrides (``--set``).
        seed: a single seed for a quick try (``--seed``); all of ``exp.seeds`` by default.
        workers: how many runs at once (``--workers``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error or without a floor, ``EXIT_DATA`` when the
            prepared data cannot be used, ``EXIT_UNFINISHED`` when a run could not be finished, or
            ``EXIT_CHECK_FAILED`` when the check does not pass.
    """
    # Imported here so that commands which never validate stay quick to start.
    from ambagai.experiments.check3.run import NoFloorError, run_check3
    from ambagai.experiments.planner import PlanError
    from ambagai.experiments.validation import validation_folder
    from ambagai.training.prepared import PreparedDataError

    resolved, root = _resolve("validation_check3", config, set_), Path.cwd()
    seeds = resolved.exp.seeds if seed is None else [seed]
    options = {"config": config, "set": set_, "seeds": seeds, "workers": workers}
    folder = validation_folder(root)
    try:
        # The runs take minutes, so their progress is always shown.
        with (
            _progress_on_screen(),
            _logged(folder, "validate-check3", resolved, options, (PreparedDataError,)),
        ):
            result = run_check3(resolved, seeds, root, workers)
            _echo_check(result)
    except NoFloorError as error:
        _fail(str(error), EXIT_USAGE)
    except PlanError as error:
        _fail(str(error), EXIT_UNFINISHED)
    if not result.passed:
        raise typer.Exit(EXIT_CHECK_FAILED)


@validate_app.command(
    "check4", help="Compare every selection mechanism with its paper on made-up stations (M5)."
)
def validate_check4(
    config: ConfigOption = None,
    set_: SetOption = None,
    seed: SeedOption = None,
    verbose: VerboseOption = False,
) -> None:
    """Run validation check 4 and write its report under ``results/validation/``.

    It needs no prepared data.

    Args:
        config: extra YAML overlay (``--config``).
        set_: ``key=value`` overrides (``--set``).
        seed: the seed to draw with (``--seed``); the first of ``exp.seeds`` by default.
        verbose: also show the log on the screen (``--verbose``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error, or ``EXIT_CHECK_FAILED`` when the check
            does not pass.
    """
    # Imported here so that commands which never validate stay quick to start.
    from ambagai.experiments.check4.run import run_check4
    from ambagai.experiments.validation import validation_folder

    resolved, root = _resolve("validation_check4", config, set_), Path.cwd()
    chosen = resolved.exp.seeds[0] if seed is None else seed
    options = {"config": config, "set": set_, "seed": chosen}
    with _logged(validation_folder(root), "validate-check4", resolved, options, (), verbose):
        result = run_check4(resolved, chosen, root)
        _echo_check(result)
    if not result.passed:
        raise typer.Exit(EXIT_CHECK_FAILED)


def _echo_check(result: CheckResult) -> None:
    """Print the outcome of a validation check and where its report is.

    Args:
        result: the finished check.
    """
    from ambagai.experiments.validation import verdict_word

    for rule in result.rules:
        typer.echo(f"{verdict_word(rule.passed)}: {rule.name}: {rule.found} (limit: {rule.limit})")
    typer.echo(f"{result.check} {verdict_word(result.passed)}; report: {result.files[0]}")


def main() -> None:
    """Run the Typer app; the ``ambagai`` console script points here."""
    app()


if __name__ == "__main__":
    main()
