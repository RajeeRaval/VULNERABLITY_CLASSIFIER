from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ast_parser import ASTEdge, ASTGraph

# A dangling exit point: the source node_id, and the edge_type the eventual
# edge to "whatever comes next" should carry.
ExitPoint = Tuple[int, str]


@dataclass
class Fragment:
    entry: Optional[int]
    exits: List[ExitPoint] = field(default_factory=list)

    @staticmethod
    def empty() -> "Fragment":
        """A fragment representing "nothing was built" (e.g. resolution
        failed for a truncated node). Has no entry and no exits, so it is
        simply skipped by sequential composition.
        """
        return Fragment(entry=None, exits=[])


def add_edge(graph: ASTGraph, source: Optional[int], target: Optional[int], edge_type: str) -> None:
    """Append a CFG edge onto the existing `ASTGraph.edges` list - CFG edges
    live on the same graph as `ast_child` edges, distinguished only by
    `edge_type`, per the project's "no separate pipeline" design.
    Silently no-ops if either endpoint is unresolved (e.g. truncated AST),
    which is the deliberate degrade-gracefully behavior for oversized files.
    """
    if source is None or target is None:
        return
    graph.edges.append(ASTEdge(source=source, target=target, edge_type=edge_type))


def connect(graph: ASTGraph, exits: List[ExitPoint], target: Optional[int]) -> None:
    """Materialize every dangling exit point in `exits` as an edge into
    `target`, using each exit's own recorded edge_type. This is the
    "backpatch" step: `exits` was produced earlier, before `target` was
    known.
    """
    if target is None:
        return
    for source, edge_type in exits:
        add_edge(graph, source, target, edge_type)
