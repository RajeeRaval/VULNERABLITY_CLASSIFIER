from __future__ import annotations

from typing import List, Optional, Tuple

from tree_sitter import Node

from ast_parser import ASTGraph, ASTParser, NodeIndex
from cfg_builder import CFGBuildResult, build_cfg

_parser = ASTParser(languages=["python", "c", "cpp", "java"])


def parse_and_build(language: str, source: str) -> Tuple[ASTGraph, NodeIndex, CFGBuildResult]:
    graph, node_index = _parser.parse_source_indexed(source, language=language)
    result = build_cfg(graph, node_index)
    return graph, node_index, result


def find_first(node: Node, type_name: str) -> Optional[Node]:
    if node.type == type_name:
        return node
    for child in node.children:
        found = find_first(child, type_name)
        if found is not None:
            return found
    return None


def find_all(node: Node, type_name: str, acc: Optional[List[Node]] = None) -> List[Node]:
    if acc is None:
        acc = []
    if node.type == type_name:
        acc.append(node)
    for child in node.children:
        find_all(child, type_name, acc)
    return acc


def find_nth(node: Node, type_name: str, n: int) -> Node:
    """1-indexed: find_nth(root, 'case_statement', 2) is the second one."""
    matches = find_all(node, type_name)
    return matches[n - 1]


def has_edge(graph: ASTGraph, source_id: Optional[int], target_id: Optional[int], edge_type: str) -> bool:
    return any(
        e.source == source_id and e.target == target_id and e.edge_type == edge_type
        for e in graph.edges
    )


def edges_of_type(graph: ASTGraph, edge_type: str) -> List[Tuple[int, int]]:
    return [(e.source, e.target) for e in graph.edges if e.edge_type == edge_type]


def edges_from(graph: ASTGraph, source_id: int) -> List[Tuple[int, str]]:
    return [(e.target, e.edge_type) for e in graph.edges if e.source == source_id]


def edges_to(graph: ASTGraph, target_id: int) -> List[Tuple[int, str]]:
    return [(e.source, e.edge_type) for e in graph.edges if e.target == target_id]


def node_type(graph: ASTGraph, node_id: int) -> str:
    return graph.nodes[node_id].type


def block_entry_id(idx: NodeIndex, block_node: Node) -> Optional[int]:
    """The node_id a block/compound_statement container actually exposes as
    its CFG entry point - its first named child, mirroring `build_block`'s
    real behavior (the container token itself is never a CFG node). Tests
    should use this instead of `idx.resolve(block_node)` when checking
    edges into a block.
    """
    named = list(block_node.named_children)
    if not named:
        return None
    return idx.resolve(named[0])
