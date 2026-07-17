
from __future__ import annotations

from torch_geometric.nn import GCNConv, MessagePassing

from .base import BaseGraphEncoder


class GCNEncoder(BaseGraphEncoder):
    supports_edge_features = False

    def _build_conv_layer(self, in_dim: int, out_dim: int) -> MessagePassing:
        return GCNConv(in_dim, out_dim)
