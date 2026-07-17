from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch
from torch import Tensor

from ast_parser import ASTGraph

from .base import FeatureContext, NodeFeatureExtractor


class FeaturePipeline:
    def __init__(self, extractors: List[NodeFeatureExtractor]):
        if not extractors:
            raise ValueError("FeaturePipeline requires at least one extractor")
        names = [e.name for e in extractors]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate extractor names in pipeline: {names}")
        self.extractors = extractors

    @property
    def output_dim(self) -> int:
        return sum(e.output_dim() for e in self.extractors)

    def build(self, graph: ASTGraph, context: FeatureContext) -> Tuple[Tensor, Dict[str, List[Any]]]:
        rows: List[List[float]] = []
        aux: Dict[str, List[Any]] = {e.name: [] for e in self.extractors}

        for node in graph.nodes:
            row: List[float] = []
            for extractor in self.extractors:
                values = extractor.extract(node, context)
                if len(values) != extractor.output_dim():
                    raise ValueError(
                        f"Extractor '{extractor.name}' declared output_dim="
                        f"{extractor.output_dim()} but returned {len(values)} values "
                        f"for node_id={node.node_id}"
                    )
                row.extend(values)
                aux[extractor.name].append(extractor.extract_auxiliary(node, context))
            rows.append(row)

        # Drop auxiliary entries that are entirely None (extractor never
        # produces one) so Data doesn't accumulate empty placeholder lists.
        aux = {name: values for name, values in aux.items() if any(v is not None for v in values)}

        if graph.num_nodes == 0:
            x = torch.zeros((0, self.output_dim), dtype=torch.float)
        else:
            x = torch.tensor(rows, dtype=torch.float)
        return x, aux
