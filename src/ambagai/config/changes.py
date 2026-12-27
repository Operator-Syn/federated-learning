"""Say in what two configs differ."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from ambagai.config.loader import load_config
from ambagai.config.schema import ResolvedConfig

# Worked out from other settings (plan chapter 04) and never set by hand, so naming them beside the
# setting they follow from says nothing new.
_FOLLOW_FROM_OTHERS = ("selection.f3ast.beta", "selection.f3ast.r0", "timing.model_size")


Differences = dict[str, tuple[Any, Any]]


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


def _differences(left: Mapping[str, Any], right: Mapping[str, Any]) -> Differences:
    """List the dotted keys whose values differ, with both values; None where one lacks the key."""
    one, other = flat_settings(left), flat_settings(right)
    return {
        key: (one.get(key), other.get(key))
        for key in sorted(one.keys() | other.keys())
        if one.get(key) != other.get(key)
    }


def _without_followers(found: Differences) -> Differences:
    """Leave out the settings that follow from others."""
    return {key: values for key, values in found.items() if key not in _FOLLOW_FROM_OTHERS}


def hash_differences(one: ResolvedConfig, other: ResolvedConfig) -> Differences:
    """List every setting that keeps two configs from having the same config hash.

    Args:
        one: a config.
        other: another one.

    Returns:
        For each dotted key the value in ``one`` and in ``other``.
    """
    # The hash is made from exactly this text, so what it leaves out is no difference here either.
    return _without_followers(
        _differences(json.loads(one.canonical_json()), json.loads(other.canonical_json()))
    )


def setting_differences(one: ResolvedConfig, other: ResolvedConfig) -> Differences:
    """List every setting that is not the same in two configs, whether the hash has it or not.

    The hash describes a single run. Settings that say which runs there are, such as the seeds, can
    be left out of it and still decide what a table shows.

    Args:
        one: a config.
        other: another one.

    Returns:
        For each dotted key the value in ``one`` and in ``other``.
    """
    return _without_followers(_differences(one.to_dict(), other.to_dict()))


def changed_settings(config: ResolvedConfig) -> dict[str, dict[str, Any]]:
    """List every setting that is not the one in ``configs/base.yaml``.

    Args:
        config: the resolved config of a command.

    Returns:
        For each dotted key its ``base`` and its ``used`` value; a key that only one of them has is
        None on the other side. Derived values are listed too when they changed.
    """
    return {
        key: {"base": base, "used": used}
        for key, (base, used) in _differences(load_config().to_dict(), config.to_dict()).items()
    }
