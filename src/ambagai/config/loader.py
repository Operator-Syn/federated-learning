"""Layered YAML configuration loader.

Layers, lowest to highest precedence (later layers override earlier ones key by key; mappings
merge recursively, lists and scalars are replaced):

1. ``configs/base.yaml`` - every default.
2. ``configs/experiments/<experiment>.yaml`` - selected with ``experiment=``/``--experiment``.
3. an explicit overlay file - ``config=``/``--config PATH``.
4. ``--set key=value`` overrides, applied in the order given.

A YAML layer may start with a top-level ``extends`` key naming other layers that are merged
*before* it (so an experiment can build on a fragment or another experiment instead of copying
it). A bare name (``exp3``) means ``configs/experiments/<name>.yaml``; a name with a slash
(``scenarios/S2``, ``mechanisms/f3ast``, ``models/lstm``, ``data/default``) means
``configs/<name>.yaml``. ``extends`` is consumed by the loader and never reaches the schema.

Full configs versus fragments: only ``base.yaml`` is a complete config. Everything under
``scenarios/``, ``mechanisms/``, ``models/``, ``data/`` is a *fragment*: it carries only its own
section keys and is meant for ``extends``/``--config``. Experiment files are overlays that carry
just what the experiment changes.

The merged mapping is validated by :class:`ambagai.config.schema.ResolvedConfig`, so unknown
keys (in a file or in ``--set``), bad values and derived-value conflicts all raise
:class:`ConfigError` with a message naming the key. ``timing.model_size`` is derived from the
model (see :mod:`ambagai.models.params`) and a hand-set value is rejected here.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from ambagai.config.schema import ResolvedConfig, find_field_problem, settings_hash

CONFIG_DIR_ENV = "AMBAGAI_CONFIG_DIR"
RESOLVED_FILENAME = "config.resolved.yaml"
_DERIVED_NOT_SETTABLE = {
    "timing.model_size": "it is derived from the model (n_parameters * 4 bytes); "
    "it is set when a model is built, not in a config"
}


class ConfigError(ValueError):
    """A configuration could not be loaded or failed validation. The message says why."""


def config_dir() -> Path:
    """Directory holding ``base.yaml``: ``$AMBAGAI_CONFIG_DIR`` or ``<repo>/configs``."""
    override = os.environ.get(CONFIG_DIR_ENV)
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[3] / "configs"


def list_experiments() -> list[str]:
    """Names of the available ``configs/experiments/*.yaml`` files."""
    return sorted(path.stem for path in (config_dir() / "experiments").glob("*.yaml"))


def deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``base`` with ``overlay`` merged in; mappings recurse, everything else replaces."""
    merged = copy.deepcopy(dict(base))
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read one YAML file.

    Args:
        path: The file.

    Returns:
        Its content; empty when the file is empty.

    Raises:
        ConfigError: when the file is missing, is not valid YAML or holds no mapping.
    """
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ConfigError(f"{path} is not valid YAML: {error}") from error
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ConfigError(
            f"{path} must hold a mapping at the top level, got {type(loaded).__name__}"
        )
    return loaded


def _extends_path(name: str) -> Path:
    """Find the file that an ``extends`` name means.

    Args:
        name: ``exp3`` for an experiment, or a name with a slash such as ``scenarios/S2``.

    Returns:
        The path under the config folder; the file need not exist.
    """
    base = config_dir()
    path = base / f"{name}.yaml" if "/" in name else base / "experiments" / f"{name}.yaml"
    return path


def _load_layer(path: Path, trail: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Read one YAML layer, merging whatever it ``extends`` underneath it."""
    resolved = path.resolve()
    if resolved in trail:
        cycle = " -> ".join(p.name for p in (*trail, resolved))
        raise ConfigError(f"circular 'extends': {cycle}")
    raw = _read_yaml(path)
    parents = raw.pop("extends", [])
    if isinstance(parents, str):
        parents = [parents]
    if not isinstance(parents, list) or not all(isinstance(p, str) for p in parents):
        raise ConfigError(f"{path}: 'extends' must be a name or a list of names")
    merged: dict[str, Any] = {}
    for parent in parents:
        merged = deep_merge(merged, _load_layer(_extends_path(parent), (*trail, resolved)))
    return deep_merge(merged, raw)


def parse_override(text: str) -> tuple[str, Any]:
    """Split ``key=value``; the value is parsed as YAML (``5``, ``0.1``, ``true``, ``[1, 2]``)."""
    key, separator, raw_value = text.partition("=")
    key = key.strip()
    if not separator or not key:
        raise ConfigError(f"bad --set {text!r}: expected key=value, e.g. --set fl.K=5")
    try:
        value = yaml.safe_load(raw_value)
    except yaml.YAMLError as error:
        raise ConfigError(f"bad --set {text!r}: value is not valid YAML ({error})") from error
    return key, value


def apply_override(data: dict[str, Any], key: str, value: Any) -> None:
    """Set the dotted ``key`` in ``data`` after checking it is a real config key."""
    problem = find_field_problem(key)
    if problem is not None:
        raise ConfigError(f"bad --set {key}=...: {problem}")
    if key in _DERIVED_NOT_SETTABLE:
        raise ConfigError(f"bad --set {key}=...: {_DERIVED_NOT_SETTABLE[key]}")
    node = data
    *parents, leaf = key.split(".")
    for part in parents:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    node[leaf] = value


def _format_validation_error(error: ValidationError, layers: Sequence[str]) -> str:
    """Turn a schema error into a message that names every bad key.

    Args:
        error: What the schema raised.
        layers: The layers that were merged, for the first line.

    Returns:
        One line for the layers and one per problem.
    """
    lines = [f"invalid configuration (layers: {', '.join(layers)}):"]
    for item in error.errors():
        where = ".".join(str(part) for part in item["loc"]) or "<config>"
        message = item["msg"].removeprefix("Value error, ")
        lines.append(f"  - {where}: {message}")
    return "\n".join(lines)


def build_config(
    data: Mapping[str, Any],
    layers: Sequence[str] = ("<dict>",),
    allow_derived: bool = False,
) -> ResolvedConfig:
    """Validate a merged mapping into a :class:`ResolvedConfig` (raises :class:`ConfigError`).

    ``allow_derived`` lets a previously *resolved* config (with ``timing.model_size`` filled in)
    be read back; hand-written layers never get it.
    """
    for path, reason in _DERIVED_NOT_SETTABLE.items():
        section, _, key = path.partition(".")
        section_data = data.get(section)
        if (
            not allow_derived
            and isinstance(section_data, Mapping)
            and section_data.get(key) is not None
        ):
            raise ConfigError(f"{path} must not be set: {reason}")
    try:
        return ResolvedConfig.model_validate(dict(data))
    except ValidationError as error:
        raise ConfigError(_format_validation_error(error, layers)) from error


def load_config(
    experiment: str | None = None,
    config: str | os.PathLike[str] | None = None,
    overrides: Sequence[str] = (),
) -> ResolvedConfig:
    """Resolve base -> experiment -> config file -> ``--set`` overrides into a validated config."""
    layers = ["base"]
    data = _load_layer(config_dir() / "base.yaml")
    if experiment is not None:
        path = config_dir() / "experiments" / f"{experiment}.yaml"
        if not path.is_file():
            raise ConfigError(
                f"unknown experiment {experiment!r}; available: {', '.join(list_experiments())}"
            )
        data = deep_merge(data, _load_layer(path))
        layers.append(f"experiment:{experiment}")
    if config is not None:
        data = deep_merge(data, _load_layer(Path(config)))
        layers.append(f"config:{config}")
    for text in overrides:
        key, value = parse_override(text)
        apply_override(data, key, value)
        layers.append(f"--set {key}")
    return build_config(data, layers)


def given_settings(
    config: str | os.PathLike[str] | None = None, overrides: Sequence[str] = ()
) -> dict[str, Any]:
    """Return only what the user gave, without the defaults beneath it.

    A resolved config no longer shows whether a value was given by hand when it equals the default.

    Args:
        config: the user's config file.
        overrides: ``--set`` values.

    Returns:
        The given settings, nested as in a config.

    Raises:
        ConfigError: when the file cannot be read, or a key is not one of a config.
    """
    data = {} if config is None else _load_layer(Path(config))
    for text in overrides:
        apply_override(data, *parse_override(text))
    return data


# -- identity and persistence -----------------------------------------------------------------
def config_hash(config: ResolvedConfig) -> str:
    """Stable SHA-256 of the canonical (sorted-key) JSON of the resolved config."""
    return config.config_hash()


def condition_id(config: ResolvedConfig) -> str:
    """Readable condition name plus the config hash, e.g. ``f3ast_S2_K10_rho0.1_1a2b3c4d``."""
    return config.condition_id()


def dump_resolved_yaml(config: ResolvedConfig, path: str | os.PathLike[str] | None = None) -> str:
    """Return the resolved config as YAML; also write it to ``path`` when given."""
    text = config.to_yaml()
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


def resolved_config_path(run_dir: str | os.PathLike[str]) -> Path:
    """Where a run folder keeps its resolved config: ``<run_dir>/config.resolved.yaml``."""
    return Path(run_dir) / RESOLVED_FILENAME


def save_resolved_config(config: ResolvedConfig, run_dir: str | os.PathLike[str]) -> Path:
    """Write the resolved config into ``run_dir`` (created if needed) and return its path."""
    target = resolved_config_path(run_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    dump_resolved_yaml(config, target)
    return target


def load_resolved_config(path: str | os.PathLike[str]) -> ResolvedConfig:
    """Read a saved ``config.resolved.yaml`` back into a validated config."""
    return build_config(_read_yaml(Path(path)), [str(path)], allow_derived=True)


def stored_config_hash(path: str | os.PathLike[str]) -> str:
    """Work out the config hash of a saved ``config.resolved.yaml`` from the file alone.

    Args:
        path: the file.

    Returns:
        The hash of the settings as they stand in the file, also for a file from before the schema
        got its newest keys.

    Raises:
        ConfigError: when the file is missing, is no YAML, or is not a complete config.
    """
    try:
        return settings_hash(_read_yaml(Path(path)))
    except (KeyError, TypeError) as error:
        raise ConfigError(f"{path} is not a complete config ({error!r})") from error
