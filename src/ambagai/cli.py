"""``ambagai`` command line (Typer).

``config show`` (M0) and ``data build`` / ``data report`` (M1) do real work. Every other command
exists so that the interface is fixed and discoverable: it validates its config options (when it
takes any), then exits with status 1 and a message naming the milestone that implements it. A stub
never exits 0.

Exit statuses: 0 success, 1 command not implemented yet, 2 usage or configuration error,
3 data error (raw workbooks missing or unreadable, or a data check failed).

Config options shared by the commands that take them:

``--experiment/-e NAME``  an experiment overlay from ``configs/experiments/``.
``--config/-c PATH``      an extra YAML overlay, applied after the experiment.
``--set/-s key=value``    repeatable override of any config key, applied last (``--set fl.K=5``).

Each command's ``--help`` text is passed as ``help=`` where the command is registered, so its
docstring can document the arguments for readers of the code without showing up in ``--help``.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NoReturn

import typer

from ambagai.config.loader import ConfigError, load_config
from ambagai.config.schema import ResolvedConfig

if TYPE_CHECKING:
    from ambagai.data.pipeline import BuildResult

app = typer.Typer(
    name="ambagai",
    help="Inclusion-aware federated learning simulation: data, runs, experiments and results.",
    no_args_is_help=True,
    add_completion=False,
)
config_app = typer.Typer(help="Inspect the layered configuration.", no_args_is_help=True)
data_app = typer.Typer(help="Build and report on the prepared dataset.", no_args_is_help=True)
results_app = typer.Typer(
    help="Check, collect and report experiment results.", no_args_is_help=True
)
validate_app = typer.Typer(help="Validation checks 1 to 4 (Ch3 3.5.5).", no_args_is_help=True)
app.add_typer(config_app, name="config")
app.add_typer(data_app, name="data")
app.add_typer(results_app, name="results")
app.add_typer(validate_app, name="validate")

EXIT_NOT_IMPLEMENTED = 1
EXIT_USAGE = 2
EXIT_DATA = 3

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


def _not_implemented(command: str, milestone: str) -> NoReturn:
    """Exit with status 1 and a message naming the milestone that will implement ``command``.

    Args:
        command: the command as typed, for example ``run`` or ``validate check1``.
        milestone: the milestone that implements it, for example ``M3``.

    Raises:
        typer.Exit: always, with ``EXIT_NOT_IMPLEMENTED``.
    """
    _fail(f"`{command}` is not implemented yet (planned for {milestone})", EXIT_NOT_IMPLEMENTED)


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
) -> None:
    """Build interim and processed data from data/raw and assert every expected count (M1).

    Runs the stage chain of ``ambagai.data.pipeline.build`` from the current folder (the
    repository root) and prints what ran and the check counts.

    Args:
        config: extra YAML overlay (``--config``).
        set_: ``key=value`` overrides (``--set``).
        force: rebuild every stage even when its outputs are up to date (``--force``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error, or ``EXIT_DATA`` when the raw
            workbooks are missing or unreadable or a data check failed.
    """
    # Imported here so that commands which never touch the data stay quick to start.
    from ambagai.data.checks import DataCheckError
    from ambagai.data.ingest import IngestError
    from ambagai.data.pipeline import build

    resolved = _resolve(None, config, set_)
    try:
        result = build(resolved, Path.cwd(), force=force)
    except (DataCheckError, IngestError) as error:
        _fail(str(error), EXIT_DATA)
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
) -> None:
    """Write the prepared-dataset summary and characterization tables, T-data-1 to 3 (M1).

    Reads the outputs of ``data build`` and writes each table under ``results/tables/`` as
    Markdown and CSV, printing one line per table.

    Args:
        config: extra YAML overlay (``--config``).
        set_: ``key=value`` overrides (``--set``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error, or ``EXIT_DATA`` when ``data build``
            has not been run yet.
    """
    # Imported here for the same start-up reason as in ``data_build``.
    from ambagai.data.pipeline import ReportError, report

    resolved = _resolve(None, config, set_)
    try:
        written = report(resolved, Path.cwd())
    except ReportError as error:
        _fail(str(error), EXIT_DATA)
    for path in written.values():
        typer.echo(f"wrote {path} (and .csv)")


@app.command("run", help="Run one federated simulation for a config and seed (M3).")
def run(
    config: Annotated[Path, typer.Option("--config", "-c", help="Run config YAML.")],
    seed: Annotated[int, typer.Option("--seed", help="Seed for this run.")],
    set_: SetOption = None,
    out_dir: Annotated[Path | None, typer.Option("--out-dir", help="Run folder.")] = None,
) -> None:
    """Run one federated simulation for a config and seed (M3).

    A stub until M3: it validates the config, then exits with status 1.

    Args:
        config: the run config YAML (``--config``).
        seed: the seed for this run (``--seed``).
        set_: ``key=value`` overrides (``--set``).
        out_dir: the run folder (``--out-dir``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error, otherwise ``EXIT_NOT_IMPLEMENTED``.
    """
    _resolve(None, config, set_)
    _not_implemented("run", "M3")


@app.command("exp", help="Plan and run every condition and seed of a named experiment (M4 onward).")
def exp(
    name: Annotated[str, typer.Argument(help="Experiment name, e.g. exp1 or sensitivity_surge13.")],
    set_: SetOption = None,
    dry_run: Annotated[bool, typer.Option(help="Plan the runs without executing them.")] = False,
    workers: Annotated[int | None, typer.Option(help="Parallel runs.")] = None,
) -> None:
    """Plan and run every condition and seed of a named experiment (M4 onward).

    A stub until M4: it validates the experiment config, then exits with status 1.

    Args:
        name: the experiment name, also used as the experiment overlay.
        set_: ``key=value`` overrides (``--set``).
        dry_run: plan the runs without executing them (``--dry-run``).
        workers: parallel runs (``--workers``).

    Raises:
        typer.Exit: with ``EXIT_USAGE`` on a config error, otherwise ``EXIT_NOT_IMPLEMENTED``.
    """
    _resolve(name, None, set_)
    _not_implemented(f"exp {name}", "M4")


@results_app.command("check", help="Check that the expected runs are complete and consistent (M4).")
def results_check(
    experiment: ExperimentOption = None,
    runs_dir: Annotated[Path | None, typer.Option(help="Folder with run outputs.")] = None,
) -> None:
    """Check that the expected runs are complete and consistent (M4).

    A stub until M4: it exits with status 1.

    Args:
        experiment: experiment name (``--experiment``).
        runs_dir: folder with run outputs (``--runs-dir``).

    Raises:
        typer.Exit: always, with ``EXIT_NOT_IMPLEMENTED``.
    """
    _not_implemented("results check", "M4")


@results_app.command(
    "collect", help="Aggregate run outputs into result tables with the named collectors (M4 to M6)."
)
def results_collect(
    collectors: Annotated[
        list[str] | None,
        typer.Argument(help="Collector names, e.g. participation balanced_accuracy duration."),
    ] = None,
    experiment: ExperimentOption = None,
    runs_dir: Annotated[Path | None, typer.Option(help="Folder with run outputs.")] = None,
) -> None:
    """Aggregate run outputs into result tables with the named collectors (M4 to M6).

    A stub until M4: it exits with status 1.

    Args:
        collectors: collector names, for example ``participation``.
        experiment: experiment name (``--experiment``).
        runs_dir: folder with run outputs (``--runs-dir``).

    Raises:
        typer.Exit: always, with ``EXIT_NOT_IMPLEMENTED``.
    """
    _not_implemented("results collect", "M4")


@results_app.command("report", help="Render tables and figures from collected results (M6).")
def results_report(
    experiment: ExperimentOption = None,
    out_dir: Annotated[Path | None, typer.Option(help="Where tables and figures go.")] = None,
) -> None:
    """Render tables and figures from collected results (M6).

    A stub until M6: it exits with status 1.

    Args:
        experiment: experiment name (``--experiment``).
        out_dir: where tables and figures go (``--out-dir``).

    Raises:
        typer.Exit: always, with ``EXIT_NOT_IMPLEMENTED``.
    """
    _not_implemented("results report", "M6")


def _validate_command(check: str, milestone: str) -> Callable[..., None]:
    """Make the stub command for one validation check (Ch3 3.5.5).

    The four checks share their options and behaviour, so one factory builds all of them.

    Args:
        check: the check name, ``check1`` to ``check4``; its config overlay is
            ``validation_<check>``.
        milestone: the milestone that implements the check.

    Returns:
        The command function; its help text is set where it is registered.
    """

    def command(
        config: ConfigOption = None,
        set_: SetOption = None,
        seed: Annotated[int | None, typer.Option("--seed", help="Run a single seed.")] = None,
    ) -> None:
        """Validate the check's config, then exit with status 1.

        Args:
            config: extra YAML overlay (``--config``).
            set_: ``key=value`` overrides (``--set``).
            seed: run a single seed (``--seed``).

        Raises:
            typer.Exit: with ``EXIT_USAGE`` on a config error, otherwise
                ``EXIT_NOT_IMPLEMENTED``.
        """
        _resolve(f"validation_{check}", config, set_)
        _not_implemented(f"validate {check}", milestone)

    return command


# Register validate check1 to check4 with the milestone that implements each.
for _check, _milestone in (("check1", "M4"), ("check2", "M4"), ("check3", "M5"), ("check4", "M5")):
    validate_app.command(_check, help=f"Run validation {_check} (needs {_milestone}).")(
        _validate_command(_check, _milestone)
    )


def main() -> None:
    """Run the Typer app; the ``ambagai`` console script points here."""
    app()


if __name__ == "__main__":
    main()
