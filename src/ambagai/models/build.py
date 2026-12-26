"""Build the configured model with starting weights from the run's seed (plan chapter 08)."""

from __future__ import annotations

import numpy as np

from ambagai.config import registry as reg
from ambagai.config.schema import ModelConfig
from ambagai.models.base import Classifier
from ambagai.models.events import log_model
from ambagai.models.inputs import InputShape
from ambagai.models.torch_seed import torch_seeded_from


def build_model(config: ModelConfig, shape: InputShape, rng: np.random.Generator) -> Classifier:
    """Build the model named by ``model.name``.

    Call it once per run with the ``model_init`` stream. The baseline and the adapted run of one
    seed then start from identical weights, because that stream depends on the seed alone.

    Args:
        config: The ``model`` section.
        shape: Sizes of the input views, from the built features.
        rng: The run's ``model_init`` stream.

    Returns:
        The model on the CPU, with PyTorch's default initialization drawn from ``rng``.
    """
    model_class: type[Classifier] = reg.MODELS[config.name].resolve()
    with torch_seeded_from(rng):
        model = model_class.from_config(config, shape)
    log_model(model, config, shape)
    return model
