from __future__ import annotations

from typing import List

from ast_parser import ASTNode

from .base import FeatureContext, NodeFeatureExtractor


class SourceTextFeatureExtractor(NodeFeatureExtractor):
    name = "source_text"

    def output_dim(self) -> int:
        return 0

    def extract(self, node: ASTNode, context: FeatureContext) -> List[float]:
        return []

    def extract_auxiliary(self, node: ASTNode, context: FeatureContext) -> str:
        return node.text or ""
