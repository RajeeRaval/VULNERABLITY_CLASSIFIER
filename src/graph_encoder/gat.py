

from __future__ import annotations

from torch_geometric.nn import GATConv, MessagePassing

from .base import BaseGraphEncoder


class GATEncoder(BaseGraphEncoder):
    supports_edge_features = True

    def _build_conv_layer(self, in_dim: int, out_dim: int) -> MessagePassing:
        return GATConv(
            in_dim,
            out_dim,
            heads=self.config.heads,
            concat=False,
            dropout=self.config.dropout,
            edge_dim=self.edge_embed_dim if self.edge_embedding is not None else None,
        )
