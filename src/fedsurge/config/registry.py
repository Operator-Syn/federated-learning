"""Registries of named options: config string -> one entry.

Every pluggable choice in the config (selection mechanism, model, engine, timing option,
availability scenario, label series, feature scaling) is a string. A :class:`Registry` maps
each valid string to a single :class:`Entry` naming where its implementation lives
(``"package.module:attribute"``). Consequences:

* Adding an option is **one** ``register`` call (or one line in the tables below); the schema
  validators read the live registry, so no ``Literal`` needs editing.
* An unknown string fails with a message that lists every valid option.
* Implementations are imported lazily by :meth:`Entry.resolve`, so this module (and therefore
  the config layer) imports neither torch nor Flower. Targets that are not implemented yet
  (M1+) are still *registered*; resolving them raises a clear ``NotImplementedError``.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any


class UnknownOptionError(ValueError):
    """An option string is not registered. The message lists the valid options."""


@dataclass(frozen=True)
class Entry:
    """One registered option: ``target`` is ``"package.module:attribute"``."""

    name: str
    target: str
    doc: str = ""

    def resolve(self) -> Any:
        """Import and return the implementation (class or factory)."""
        module_name, _, attribute = self.target.partition(":")
        try:
            module = importlib.import_module(module_name)
            return getattr(module, attribute)
        except (ImportError, AttributeError) as error:
            raise NotImplementedError(
                f"option {self.name!r} is registered as {self.target!r} but that implementation "
                f"is not available yet ({error})"
            ) from error


class Registry(Mapping[str, Entry]):
    """A named mapping ``option name -> Entry`` that explains itself when a lookup fails."""

    def __init__(self, kind: str, config_key: str) -> None:
        self.kind = kind
        self.config_key = config_key
        self._entries: dict[str, Entry] = {}

    def register(self, name: str, target: str, doc: str = "") -> Entry:
        """Add (or replace) an option; this is the whole cost of a new mechanism or model."""
        entry = Entry(name=name, target=target, doc=doc)
        self._entries[name] = entry
        return entry

    def unregister(self, name: str) -> None:
        """Remove an option (used by tests to undo a temporary registration)."""
        self._entries.pop(name, None)

    def names(self) -> list[str]:
        """Valid option names in registration order."""
        return list(self._entries)

    def validate(self, name: str) -> str:
        """Return ``name`` if registered, otherwise raise :class:`UnknownOptionError`."""
        if name not in self._entries:
            raise UnknownOptionError(
                f"unknown {self.kind} {name!r} for {self.config_key}; "
                f"valid options: {', '.join(self.names())}"
            )
        return name

    def get_entry(self, name: str) -> Entry:
        """Return the entry for ``name`` or raise :class:`UnknownOptionError`."""
        return self._entries[self.validate(name)]

    def __getitem__(self, name: str) -> Entry:
        return self.get_entry(name)

    def __contains__(self, name: object) -> bool:
        return name in self._entries

    def get(self, name: str, default: Any = None) -> Any:
        return self._entries.get(name, default)

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __eq__(self, other: object) -> bool:  # identity: a registry is a singleton namespace
        return self is other

    def __hash__(self) -> int:
        return id(self)

    def __repr__(self) -> str:
        return f"Registry({self.config_key}: {', '.join(self.names())})"


def _build(kind: str, config_key: str, items: dict[str, str]) -> Registry:
    registry = Registry(kind, config_key)
    for name, target in items.items():
        registry.register(name, target)
    return registry


MECHANISMS = _build(
    "selection mechanism",
    "selection.mechanism",
    {
        "baseline_fedavg": "fedsurge.selection.baseline:BaselineFedAvg",
        "f3ast": "fedsurge.selection.f3ast:F3AST",
        "rbcs_f": "fedsurge.selection.rbcs_f:RBCSF",
        "e3cs": "fedsurge.selection.e3cs:E3CS",
    },
)
MODELS = _build(
    "model",
    "model.name",
    {"mlp": "fedsurge.models.mlp:MLP", "lstm": "fedsurge.models.lstm:LSTMClassifier"},
)
ENGINES = _build(
    "engine",
    "engine.name",
    {
        "flower": "fedsurge.engine.flower_adapter:FlowerEngine",
        "native": "fedsurge.engine.native:NativeEngine",
        "nvflare": "fedsurge.engine.nvflare_adapter:NvflareEngine",
    },
)
TIMING_OPTIONS = _build(
    "timing option",
    "timing.option",
    {
        "lognormal": "fedsurge.timing.draws:LognormalTiming",
        "trace": "fedsurge.timing.draws:TraceTiming",
    },
)
DEADLINE_RULES = _build(
    "deadline rule",
    "timing.deadline_rule",
    {
        "fixed_p90": "fedsurge.timing.round_time:FixedP90Rule",
        "predicted": "fedsurge.timing.round_time:PredictedDeadlineRule",
    },
)
SCENARIOS = _build(
    "availability scenario",
    "availability.scenario",
    {name: f"fedsurge.availability.scenarios:{name}" for name in ("S0", "S1", "S2", "S3", "S4")},
)
LABEL_SERIES = _build(
    "label series",
    "labels.series",
    {
        "registered": "fedsurge.data.labels:RegisteredSeries",
        "allocation": "fedsurge.data.labels:AllocationSeries",
    },
)
FEATURE_SCALINGS = _build(
    "feature scaling",
    "features.scaling",
    {
        "log1p": "fedsurge.data.features:log1p_scaling",
        "client_zscore": "fedsurge.data.features:client_zscore_scaling",
        "global_zscore": "fedsurge.data.features:global_zscore_scaling",
    },
)

ALL_REGISTRIES: dict[str, Registry] = {
    registry.config_key: registry
    for registry in (
        MECHANISMS,
        MODELS,
        ENGINES,
        TIMING_OPTIONS,
        DEADLINE_RULES,
        SCENARIOS,
        LABEL_SERIES,
        FEATURE_SCALINGS,
    )
}
