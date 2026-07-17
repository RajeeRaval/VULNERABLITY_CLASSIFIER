from __future__ import annotations

from typing import List

from ast_parser import ASTNode

from .base import FeatureContext, NodeFeatureExtractor


class LanguageFeatureExtractor(NodeFeatureExtractor):
    name = "language"

    def output_dim(self) -> int:
        return 1

    def extract(self, node: ASTNode, context: FeatureContext) -> List[float]:
        return [float(context.language_vocab.get_id(context.language))]
