"""Short names for the scenarios of an experiment: ``S2``, or ``S4@0.3`` for S4 at one level.

``exp3.scenarios`` lists an experiment's scenarios this way, and tables and figures show them so.
"""

from __future__ import annotations


def scenario_settings(label: str) -> dict[str, object]:
    """Return the settings that put a run under a scenario.

    Args:
        label: the scenario's short name; the config has already checked it.

    Returns:
        Dotted config key to value: ``S4@0.3`` is scenario S4 with 0.3 for the low tier.
    """
    name, _, low_tier = label.partition("@")
    settings: dict[str, object] = {"availability.scenario": name}
    if low_tier:
        settings["availability.S4_low_tier_p"] = float(low_tier)
    return settings
