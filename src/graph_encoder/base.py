from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import MessagePassing

from config.schema import GraphEncoderConfig
from graph_builder.edge_categories import NUM_EDGE_CATEGORIES

from .common import GraphEncoderOutput, build_activation, build_normalization
from .pooling import GraphPooling

logger = logging.getLogger(__name__)

# Internal, non-configurable choice (not one of the required configurable
# knobs) for the dimensionality of the edge-category embedding fed to
# encoders that support edge features. Kept small and simply capped by
# hidden_dim so it never dominates the model regardless of hidden_dim.
_EDGE_EMBED_DIM_CAP = 32


class BaseGraphEncoder(nn.Module, ABC):
    #: Override in subclasses that can consume rich edge features (i.e.
    #: their underlying conv layer accepts an `edge_attr`/`edge_dim`).
    #: GCNConv structurally only accepts a scalar `edge_weight`, not a
    #: multi-dimensional edge feature, so `GCNEncoder` leaves this False.
    supports_edge_features: bool = False

    def __init__(self, config: GraphEncoderConfig, input_dim: int):
        super().__init__()
        self.config = config
        self.input_dim = input_dim

        if config.use_edge_features and not self.supports_edge_features:
            logger.warning(
                "graph_encoder.use_edge_features=True was requested, but %s does not "
                "support rich edge features (only a scalar edge_weight, if anything). "
                "Edge category information will be ignored by this encoder. Use "
                "type='gat' for edge-feature-aware message passing.",
                type(self).__name__,
            )

        self.input_proj = nn.Linear(input_dim, config.hidden_dim)

        self.edge_embedding = None
        edge_embed_dim = min(_EDGE_EMBED_DIM_CAP, config.hidden_dim)
        if config.use_edge_features and self.supports_edge_features:
            self.edge_embedding = nn.Embedding(NUM_EDGE_CATEGORIES, edge_embed_dim)
        self.edge_embed_dim = edge_embed_dim

        self.convs = nn.ModuleList(
            [self._build_conv_layer(config.hidden_dim, config.hidden_dim) for _ in range(config.num_layers)]
        )
        self.norms = nn.ModuleList(
            [build_normalization(config.normalization, config.hidden_dim) for _ in range(config.num_layers)]
        )
        self.activation = build_activation(config.activation)
        self.dropout = nn.Dropout(config.dropout)
        self.output_proj = nn.Linear(config.hidden_dim, config.output_dim)
        self.pooling = GraphPooling(config.pooling, config.output_dim)

    @abstractmethod
    def _build_conv_layer(self, in_dim: int, out_dim: int) -> MessagePassing:
        """Build one message-passing layer for this encoder type."""

    def _conv_forward(self, conv: MessagePassing, x: Tensor, edge_index: Tensor, edge_attr) -> Tensor:
        """Call `conv`, passing `edge_attr` only if this encoder supports
        it - kept as its own method so a future encoder with a different
        edge-feature calling convention can override just this.
        """
        if self.supports_edge_features and edge_attr is not None:
            return conv(x, edge_index, edge_attr=edge_attr)
        return conv(x, edge_index)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_type: "Tensor | None" = None,
        batch: "Tensor | None" = None,
    ) -> GraphEncoderOutput:
        """
        Args:
            x: [num_nodes, input_dim] node feature matrix (`Data.x`).
            edge_index: [2, num_edges] (`Data.edge_index`).
            edge_type: [num_edges] coarse edge-category ids (`Data.edge_type`
                from `graph_builder`, i.e. AST/CFG/(PDG-reserved)/unknown).
                Only consumed if this encoder supports edge features and
                `config.use_edge_features` is True.
            batch: [num_nodes] graph-membership vector (`Data.batch` from
                a PyG `Batch`). If None, every node is treated as
                belonging to a single graph (the common single-`Data`
                inference case).

        Returns:
            `GraphEncoderOutput(node_embeddings, graph_embedding)`.
        """
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        edge_attr = None
        if self.edge_embedding is not None and edge_type is not None:
            edge_attr = self.edge_embedding(edge_type)

        h = self.input_proj(x)
        for conv, norm in zip(self.convs, self.norms):
            residual_in = h
            h = self._conv_forward(conv, h, edge_index, edge_attr)
            h = norm(h)
            h = self.activation(h)
            h = self.dropout(h)
            if self.config.residual:
                h = h + residual_in

        node_embeddings = self.output_proj(h)
        graph_embedding = self.pooling(node_embeddings, batch)
        return GraphEncoderOutput(node_embeddings=node_embeddings, graph_embedding=graph_embedding)
