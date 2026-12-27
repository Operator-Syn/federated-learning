"""Say in what a config differs from the base config, so a log shows a run's own settings first."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ambagai.config.loader import load_config
from ambagai.config.schema import ResolvedConfig


def flat_settings(section: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Give every setting its dotted key.

    Args:
        section: a config as nested dicts.
        prefix: the key of the section itself, with its dot.

    Returns:
        ``{"fl.K": 10, ...}``.
    """
    flat: dict[str, Any] = {}
    for key, value in section.items():
        if isinstance(value, Mapping) and value:
            flat |= flat_settings(value, f"{prefix}{key}.")
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def changed_settings(config: ResolvedConfig) -> dict[str, dict[str, Any]]:
    """List every setting that is not the one in ``configs/base.yaml``.

    Args:
        config: the resolved config of a command.

    Returns:
        For each dotted key its ``base`` and its ``used`` value; a key that only one of them has is
        None on the other side. Derived values are listed too when they changed.
    """
    base, used = flat_settings(load_config().to_dict()), flat_settings(config.to_dict())
    return {
        key: {"base": base.get(key), "used": used.get(key)}
        for key in sorted(base.keys() | used.keys())
        if base.get(key) != used.get(key)
    }
