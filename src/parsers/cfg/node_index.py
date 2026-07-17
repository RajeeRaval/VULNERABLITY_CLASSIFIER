from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from tree_sitter import Node

logger = logging.getLogger(__name__)

StructuralKey = Tuple[int, int, str]  # (start_byte, end_byte, type)


def structural_key(node: Node) -> StructuralKey:
    """The deterministic key used to resolve a tree-sitter node to a node_id."""
    return (node.start_byte, node.end_byte, node.type)


@dataclass
class NodeIndex:

    root: Node
    _key_to_id: Dict[StructuralKey, int]

    def resolve(self, node: Optional[Node]) -> Optional[int]:
 
        if node is None:
            return None
        return self._key_to_id.get(structural_key(node))

    def require(self, node: Node) -> int:

        node_id = self.resolve(node)
        if node_id is None:
            raise KeyError(
                f"No node_id found for tree-sitter node type={node.type!r} "
                f"span=({node.start_byte},{node.end_byte}). The AST graph may "
                f"have been truncated (max_nodes_per_graph) before this node."
            )
        return node_id


class NodeIndexBuilder:


    def __init__(self) -> None:
        self._key_to_id: Dict[StructuralKey, int] = {}
        self._collision_count = 0

    def add(self, node: Node, node_id: int) -> None:
        key = structural_key(node)
        if key in self._key_to_id:

            self._collision_count += 1
            logger.warning(
                "NodeIndex key collision for span=(%d,%d) type=%r; "
                "keeping the first-seen node_id=%d (this file may have "
                "syntax errors).",
                key[0], key[1], key[2], self._key_to_id[key],
            )
            return
        self._key_to_id[key] = node_id

    def build(self, root: Node) -> NodeIndex:
        return NodeIndex(root=root, _key_to_id=self._key_to_id)
