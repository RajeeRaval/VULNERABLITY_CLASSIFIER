from __future__ import annotations

from typing import Dict, Type

from config.schema import GraphEncoderConfig

from .base import BaseGraphEncoder
from .gat import GATEncoder
from .gcn import GCNEncoder

_REGISTRY: Dict[str, Type[BaseGraphEncoder]] = {
    "gcn": GCNEncoder,
    "gat": GATEncoder,
}


def build_graph_encoder(config: GraphEncoderConfig, input_dim: int) -> BaseGraphEncoder:
    """Build the encoder selected by `config.type`.

    Args:
        config: the `graph_encoder` section of the resolved experiment
            config (see `config/schema.py`).
        input_dim: width of the incoming node feature matrix (`Data.x`'s
            second dimension) - i.e. `FeaturePipeline.output_dim` from
            `graph_builder`.
    """
    try:
        encoder_cls = _REGISTRY[config.type]
    except KeyError:
        raise ValueError(
            f"Unknown graph encoder type '{config.type}'. Available: {sorted(_REGISTRY)}"
        ) from None
    return encoder_cls(config, input_dim)
