from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import torch
from torch_geometric.data import Data

from ast_parser import ASTGraph

from .edge_categories import edge_category_id
from .features import (
    FeatureContext,
    FeaturePipeline,
    LanguageFeatureExtractor,
    NodeTypeFeatureExtractor,
    SourcePositionFeatureExtractor,
    SourceTextFeatureExtractor,
)
from .vocabulary import Vocabulary

if TYPE_CHECKING:
    from dataset_pipeline import Sample


DEFAULT_EDGE_SUBTYPES = [
    "ast_child", "cfg_next", "cfg_branch_true", "cfg_branch_false",
    "cfg_loop_back", "cfg_switch_case", "cfg_return", "cfg_exception",
]


def build_default_edge_subtype_vocab(edge_types: Optional[List[str]] = None) -> Vocabulary:

    vocab = Vocabulary()
    for edge_type in edge_types or DEFAULT_EDGE_SUBTYPES:
        vocab.get_id(edge_type)
    vocab.freeze()
    return vocab


class GraphBuilder:
    def __init__(
        self,
        feature_pipeline: FeaturePipeline,
        node_type_vocab: Vocabulary,
        language_vocab: Vocabulary,
        edge_subtype_vocab: Optional[Vocabulary] = None,
        cwe_vocab: Optional[Vocabulary] = None,
    ):
        self.feature_pipeline = feature_pipeline
        self.node_type_vocab = node_type_vocab
        self.language_vocab = language_vocab
        self.edge_subtype_vocab = edge_subtype_vocab or build_default_edge_subtype_vocab()
        self.cwe_vocab = cwe_vocab

    @classmethod
    def with_default_features(
        cls,
        node_type_vocab: Vocabulary,
        language_vocab: Vocabulary,
        edge_subtype_vocab: Optional[Vocabulary] = None,
        cwe_vocab: Optional[Vocabulary] = None,
    ) -> "GraphBuilder":

        pipeline = FeaturePipeline([
            NodeTypeFeatureExtractor(),
            SourcePositionFeatureExtractor(),
            LanguageFeatureExtractor(),
            SourceTextFeatureExtractor(),
        ])
        return cls(pipeline, node_type_vocab, language_vocab, edge_subtype_vocab, cwe_vocab)

    def build(self, graph: ASTGraph, sample: Optional["Sample"] = None) -> Data:
        context = FeatureContext(
            language=graph.language,
            node_type_vocab=self.node_type_vocab,
            language_vocab=self.language_vocab,
        )
        x, aux = self.feature_pipeline.build(graph, context)

        data = Data(x=x, edge_index=self._build_edge_index(graph))
        data.edge_type = self._build_edge_category_ids(graph)

        edge_subtypes = [e.edge_type for e in graph.edges]
        data.edge_subtypes = edge_subtypes
        data.edge_subtype_ids = (
            torch.tensor([self.edge_subtype_vocab.get_id(t) for t in edge_subtypes], dtype=torch.long)
            if graph.num_edges > 0
            else torch.zeros((0,), dtype=torch.long)
        )

        data.node_types = [n.type for n in graph.nodes]
        data.node_start_bytes = torch.tensor([n.start_byte for n in graph.nodes], dtype=torch.long)
        data.node_end_bytes = torch.tensor([n.end_byte for n in graph.nodes], dtype=torch.long)

        for name, values in aux.items():
            setattr(data, f"aux_{name}", values)

        data.language = graph.language
        data.source_path = graph.source_path or ""
        data.truncated = graph.truncated
        data.has_syntax_error = graph.has_syntax_error

        self._attach_sample_metadata(data, sample)
        return data

    def _build_edge_index(self, graph: ASTGraph) -> torch.Tensor:
        if graph.num_edges == 0:
            return torch.zeros((2, 0), dtype=torch.long)
        sources = [e.source for e in graph.edges]
        targets = [e.target for e in graph.edges]
        return torch.tensor([sources, targets], dtype=torch.long)

    def _build_edge_category_ids(self, graph: ASTGraph) -> torch.Tensor:
        if graph.num_edges == 0:
            return torch.zeros((0,), dtype=torch.long)
        return torch.tensor([edge_category_id(e.edge_type) for e in graph.edges], dtype=torch.long)

    def _attach_sample_metadata(self, data: Data, sample: Optional["Sample"]) -> None:

        if sample is None:
            data.sample_id = ""
            data.source_dataset = ""
            data.source_id = ""
            data.cwe_ids = []
            data.is_vulnerable = torch.tensor(-1, dtype=torch.long)
            if self.cwe_vocab is not None:
                data.cwe_multihot = torch.zeros(len(self.cwe_vocab), dtype=torch.float)
            return

        data.sample_id = sample.sample_id
        data.source_dataset = sample.source_dataset
        data.source_id = sample.source_id
        data.cwe_ids = list(sample.cwe_ids)
        data.is_vulnerable = torch.tensor(int(sample.is_vulnerable), dtype=torch.long)

        if self.cwe_vocab is not None:
            multihot = torch.zeros(len(self.cwe_vocab), dtype=torch.float)
            for cwe in sample.cwe_ids:
                multihot[self.cwe_vocab.get_id(cwe)] = 1.0
            data.cwe_multihot = multihot
