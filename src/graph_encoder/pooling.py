from __future__ import annotations

import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import global_max_pool, global_mean_pool
from torch_geometric.nn.aggr import AttentionalAggregation


class GraphPooling(nn.Module):
    def __init__(self, pooling: str, dim: int):
        super().__init__()
        if pooling not in ("mean", "max", "attention"):
            raise ValueError(f"Unknown pooling '{pooling}'. Supported: mean, max, attention")
        self.pooling = pooling
        self._attention_agg = None
        if pooling == "attention":
            hidden = max(dim // 2, 1)
            gate_nn = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
            self._attention_agg = AttentionalAggregation(gate_nn)

    def forward(self, x: Tensor, batch: Tensor) -> Tensor:
        if self.pooling == "mean":
            return global_mean_pool(x, batch)
        if self.pooling == "max":
            return global_max_pool(x, batch)
        return self._attention_agg(x, batch)
