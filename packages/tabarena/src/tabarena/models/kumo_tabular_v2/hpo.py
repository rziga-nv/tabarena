from __future__ import annotations

from tabarena.models.kumo_tabular_v2.model import KumoTabularMediumV2Model
from tabarena.utils.config_utils import ConfigGenerator

gen_kumo_tabular_v2 = ConfigGenerator(
    model_cls=KumoTabularMediumV2Model,
    search_space={},
    # Each child predicts once during validation. The final refit builds the context cache.
    manual_configs=[{"cache_context": False, "ag.refit_hyperparameters": {"cache_context": True}}],
)
