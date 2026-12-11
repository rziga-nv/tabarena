from __future__ import annotations

from tabarena.models._method_metadata import ModelDescriptor
from tabarena.models._model_info import ModelInfo
from tabarena.models.kumo_tabular_v2.hpo import gen_kumo_tabular_v2
from tabarena.models.kumo_tabular_v2.model import KumoTabularMediumV2Model

kumo_tabular_v2_descriptor = ModelDescriptor(
    display_name="Kumo-Tabular-Medium-v2",
    compute="gpu",
    is_bag=False,
    reference_url="https://huggingface.co/blog/nvidia/kumo-tabular",
    organization="NVIDIA",
    license="OpenMDW-1.1",
    date_introduced="2026-09-25",  # the Hub release commit of the v1.0.0 checkpoints
)

kumo_tabular_v2_method_metadata = kumo_tabular_v2_descriptor.method_metadata(
    method="Kumo-Tabular-Medium-v2",
    ag_key=KumoTabularMediumV2Model.ag_key,
    can_hpo=False,
    validation_protocol="8x1",
)

kumo_tabular_v2_info = ModelInfo(
    model_cls=KumoTabularMediumV2Model,
    search_space=gen_kumo_tabular_v2,
    method_metadata=kumo_tabular_v2_method_metadata,
    pip_extra=(
        "structured-data-models @ git+https://github.com/NVIDIA/structured-data-models.git@98f61289c7a4e1bce3b33771223ac2e123b63f19",
    ),
    prefetch_weights=KumoTabularMediumV2Model.prefetch_weights,
)
