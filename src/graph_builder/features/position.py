from __future__ import annotations

from typing import List

from ast_parser import ASTNode

from .base import FeatureContext, NodeFeatureExtractor


class SourcePositionFeatureExtractor(NodeFeatureExtractor):
    name = "source_position"

    def output_dim(self) -> int:
        return 4

    def extract(self, node: ASTNode, context: FeatureContext) -> List[float]:
        return [
            float(node.start_point[0]),
            float(node.start_point[1]),
            float(node.end_point[0]),
            float(node.end_point[1]),
        ]
