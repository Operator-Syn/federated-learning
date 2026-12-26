"""How many numbers a model receives, read from the built features (plan chapter 08).

The feature build writes two views of every target month: a flat row for the MLP, and a sequence
of months plus a static block for the LSTM (plan chapter 05). A model is built from the sizes of
these views, never from numbers typed into the code, so a changed feature list needs no change
here. This module needs neither torch nor the feature files.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

# Which view a model reads.
InputKind = Literal["flat", "sequence"]


@dataclass(frozen=True)
class InputShape:
    """The sizes of both input views.

    The number of months is not here, because neither model needs it: an LSTM reads any number
    of steps.

    Attributes:
        flat: Columns of the flat view.
        step: Fields of one month in the sequence view.
        static: Columns of the static block (calendar month, medicine and group).
    """

    flat: int
    step: int
    static: int

    def __post_init__(self) -> None:
        """Refuse a view with no inputs.

        Raises:
            ValueError: when a size is below 1.
        """
        for name in ("flat", "step", "static"):
            size = getattr(self, name)
            if size < 1:
                raise ValueError(f"the {name} view needs at least 1 input, got {size}")

    @classmethod
    def from_feature_meta(cls, meta: Mapping[str, Any]) -> InputShape:
        """Read the sizes from the content of ``features_<hash>.json``.

        Args:
            meta: The parsed file, with the names of the features of each view.

        Returns:
            The number of names in each list.

        Raises:
            ValueError: when one of the lists is missing or empty.
        """
        return cls(
            flat=_count_names(meta, "flat_features"),
            step=_count_names(meta, "sequence_step_features"),
            static=_count_names(meta, "static_features"),
        )


def _count_names(meta: Mapping[str, Any], key: str) -> int:
    """Count the feature names under one key.

    Args:
        meta: The parsed feature metadata.
        key: The list to count.

    Returns:
        How many names it holds.

    Raises:
        ValueError: when the key is missing.
    """
    names: Sequence[str] | None = meta.get(key)
    if names is None:
        raise ValueError(f"the feature metadata has no {key!r}; run `ambagai data build` again")
    return len(names)
