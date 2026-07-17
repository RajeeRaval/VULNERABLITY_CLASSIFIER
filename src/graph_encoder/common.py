from __future__ import annotations

from dataclasses import dataclass

import torch.nn as nn
from torch import Tensor


@dataclass
class GraphEncoderOutput:
    """Everything `BaseGraphEncoder.forward` produces.

    node_embeddings: [num_nodes, output_dim] - per-node final representation.
    graph_embedding: [num_graphs, output_dim] - pooled, fixed-size vector
        per graph, meant for fusion with the Transformer encoder's output
        (see project architecture: Graph Embeddings -> Feature Fusion).
    """

    node_embeddings: Tensor
    graph_embedding: Tensor


def build_activation(name: str) -> nn.Module:
    activations = {
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "leaky_relu": nn.LeakyReLU,
        "elu": nn.ELU,
        "tanh": nn.Tanh,
    }
    if name not in activations:
        raise ValueError(f"Unknown activation '{name}'. Supported: {sorted(activations)}")
    return activations[name]()


def build_normalization(name: str, dim: int) -> nn.Module:
    """Per-node feature normalization (operates over the feature
    dimension for every node independently of which graph it belongs to
    - the same pattern used throughout the GNN literature, since a
    graph-boundary-aware norm like PyG's GraphNorm isn't required by any
    stated requirement here, but could be added later behind this same
    factory without touching the base encoder).
    """
    if name == "batch_norm":
        return nn.BatchNorm1d(dim)
    if name == "layer_norm":
        return nn.LayerNorm(dim)
    if name == "none":
        return nn.Identity()
    raise ValueError(f"Unknown normalization '{name}'. Supported: batch_norm, layer_norm, none")
