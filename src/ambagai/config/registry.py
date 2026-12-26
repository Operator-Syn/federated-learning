"""Registries of named options: config string -> one entry.

Every pluggable choice in the config (selection mechanism, model, engine, timing option,
deadline rule, availability scenario, label series, feature scaling, class weights, loss
reduction) is a string. A :class:`Registry` maps each valid string to a single :class:`Entry`
naming where its implementation lives (``"package.module:attribute"``). Consequences:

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
        """Start an empty registry.

        Args:
            kind: What the options are, for messages.
            config_key: The config key that picks one.
        """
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
        """Return the entry for ``name``, as :meth:`get_entry` does."""
        return self.get_entry(name)

    def __contains__(self, name: object) -> bool:
        """Say whether ``name`` is registered, without raising for an unknown one."""
        return name in self._entries

    def get(self, name: str, default: Any = None) -> Any:
        """Return the entry for ``name``, or ``default`` when it is not registered.

        ``Mapping.get`` expects a ``KeyError`` for an unknown name, and ``registry[name]`` raises
        :class:`UnknownOptionError` instead, so the lookup is written out here.
        """
        return self._entries.get(name, default)

    def __iter__(self) -> Iterator[str]:
        """Go through the option names in registration order."""
        return iter(self._entries)

    def __len__(self) -> int:
        """Count the options."""
        return len(self._entries)

    def __eq__(self, other: object) -> bool:  # identity: a registry is a singleton namespace
        """Say whether ``other`` is this same registry; equal content is not enough."""
        return self is other

    def __hash__(self) -> int:
        """Hash by identity, to match :meth:`__eq__`."""
        return id(self)

    def __repr__(self) -> str:
        """Show the config key and its options."""
        return f"Registry({self.config_key}: {', '.join(self.names())})"


def _build(kind: str, config_key: str, items: dict[str, str]) -> Registry:
    """Make a registry and register its options.

    Args:
        kind: What the options are, for messages.
        config_key: The config key that picks one.
        items: Option name to ``"package.module:attribute"``.

    Returns:
        The registry, with the options in the given order.
    """
    registry = Registry(kind, config_key)
    for name, target in items.items():
        registry.register(name, target)
    return registry


MECHANISMS = _build(
    "selection mechanism",
    "selection.mechanism",
    {
        "baseline_fedavg": "ambagai.selection.baseline:BaselineFedAvg",
        "f3ast": "ambagai.selection.f3ast:F3AST",
        "rbcs_f": "ambagai.selection.rbcs_f:RBCSF",
        "e3cs": "ambagai.selection.e3cs:E3CS",
    },
)
MODELS = _build(
    "model",
    "model.name",
    {"mlp": "ambagai.models.mlp:MLP", "lstm": "ambagai.models.lstm:LSTMClassifier"},
)
ENGINES = _build(
    "engine",
    "engine.name",
    {
        "flower": "ambagai.engine.flower_adapter:FlowerEngine",
        "native": "ambagai.engine.native:NativeEngine",
        "nvflare": "ambagai.engine.nvflare_adapter:NvflareEngine",
    },
)
TIMING_OPTIONS = _build(
    "timing option",
    "timing.option",
    {
        "lognormal": "ambagai.timing.draws:LognormalTiming",
        "trace": "ambagai.timing.draws:TraceTiming",
    },
)
DEADLINE_RULES = _build(
    "deadline rule",
    "timing.deadline_rule",
    {
        "fixed_p90": "ambagai.timing.round_time:FixedP90Rule",
        "predicted": "ambagai.timing.round_time:PredictedDeadlineRule",
    },
)
SCENARIOS = _build(
    "availability scenario",
    "availability.scenario",
    {name: f"ambagai.availability.scenarios:{name}" for name in ("S0", "S1", "S2", "S3", "S4")},
)
LABEL_SERIES = _build(
    "label series",
    "labels.series",
    {
        "registered": "ambagai.data.labels:RegisteredSeries",
        "allocation": "ambagai.data.labels:AllocationSeries",
    },
)
FEATURE_SCALINGS = _build(
    "feature scaling",
    "features.scaling",
    {
        "log1p": "ambagai.data.features:log1p_scaling",
        "client_zscore": "ambagai.data.features:client_zscore_scaling",
        "global_zscore": "ambagai.data.features:global_zscore_scaling",
    },
)
CLASS_WEIGHTINGS = _build(
    "class weighting",
    "train.class_weights",
    {
        "per_station_balanced": "ambagai.training.class_weights:balanced_weights",
        "none": "ambagai.training.class_weights:equal_weights",
    },
)
LOSS_REDUCTIONS = _build(
    "loss reduction",
    "train.loss_reduction",
    {
        "rows": "ambagai.training.loss_divisors:row_count",
        "weights": "ambagai.training.loss_divisors:weight_sum",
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
        CLASS_WEIGHTINGS,
        LOSS_REDUCTIONS,
    )
}
