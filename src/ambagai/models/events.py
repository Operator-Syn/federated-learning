"""What a run logs about its model: which one, how large, and the weights it starts from.

The rules are in ``docs/plan/12-logging-outputs-reporting.md``.
"""

from __future__ import annotations

import logging
from dataclasses import asdict

from ambagai.config.schema import ModelConfig
from ambagai.logging.events import log_event
from ambagai.models.base import Classifier
from ambagai.models.inputs import InputShape
from ambagai.models.params import count_parameters, get_params, model_size_bytes, params_hash

_LOG = logging.getLogger(__name__)


def log_model(model: Classifier, config: ModelConfig, shape: InputShape) -> None:
    """Log the model right after it was built, before any training.

    Two runs of one seed must show the same ``first_weights_sha256``, whichever mechanism runs.

    Args:
        model: the new model. It is only read.
        config: the ``model`` section.
        shape: sizes of the input views.
    """
    # A Flower station builds a model for every round it trains in. Without this check it would
    # copy and hash the weights each time, for an event that nobody keeps.
    if not _LOG.isEnabledFor(logging.INFO):
        return
    n_parameters = count_parameters(model)
    log_event(
        _LOG,
        "model_built",
        f"built the {config.name} with {n_parameters:,} parameters",
        settings=config.model_dump(),
        input_kind=model.input_kind,
        inputs=asdict(shape),
        parameters=n_parameters,
        bytes=model_size_bytes(n_parameters),
        layers={name: list(values.shape) for name, values in model.named_parameters()},
        stream="model_init",
        first_weights_sha256=params_hash(get_params(model)),
    )
