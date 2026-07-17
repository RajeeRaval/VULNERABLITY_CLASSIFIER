from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, List, Optional

from ast_parser import ASTNode

from ..vocabulary import Vocabulary


@dataclass
class FeatureContext:
    """Shared, precomputed state passed to every extractor for one graph,
    so extractors don't each reimplement vocabulary lookups or repeat
    graph-level info already known once per graph.
    """

    language: str
    node_type_vocab: Vocabulary
    language_vocab: Vocabulary


class NodeFeatureExtractor(ABC):
    name: str = ""

    @abstractmethod
    def output_dim(self) -> int:
        """Number of numeric columns this extractor contributes to `x`.
        Return 0 for an auxiliary-only extractor (e.g. raw text)."""

    @abstractmethod
    def extract(self, node: ASTNode, context: FeatureContext) -> List[float]:
        """Numeric feature row for one node; length must equal
        `output_dim()`. Return `[]` if `output_dim() == 0`."""

    def extract_auxiliary(self, node: ASTNode, context: FeatureContext) -> Optional[Any]:
        """Optional non-numeric per-node value. Default: none."""
        return None
