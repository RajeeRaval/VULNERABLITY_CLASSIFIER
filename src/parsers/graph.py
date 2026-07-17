

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ASTNode:
    node_id: int
    type: str  # tree-sitter grammar node type, e.g. "if_statement"
    is_named: bool
    start_byte: int
    end_byte: int
    start_point: Tuple[int, int]  # (row, column)
    end_point: Tuple[int, int]
    text: Optional[str] = None  # populated only for leaf nodes, and truncated


@dataclass
class ASTEdge:
    source: int
    target: int
    # "ast_child" here; "cfg_next" / "cfg_branch_true" / "cfg_branch_false"
    # are added later by the CFG builder module on the same graph.
    edge_type: str = "ast_child"


@dataclass
class ASTGraph:
    language: str
    source_path: Optional[str]
    nodes: List[ASTNode] = field(default_factory=list)
    edges: List[ASTEdge] = field(default_factory=list)
    truncated: bool = False  # True if max_nodes_per_graph was hit during parsing
    has_syntax_error: bool = False

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "language": self.language,
            "source_path": self.source_path,
            "truncated": self.truncated,
            "has_syntax_error": self.has_syntax_error,
            "nodes": [
                {
                    "node_id": n.node_id,
                    "type": n.type,
                    "is_named": n.is_named,
                    "start_byte": n.start_byte,
                    "end_byte": n.end_byte,
                    "start_point": list(n.start_point),
                    "end_point": list(n.end_point),
                    "text": n.text,
                }
                for n in self.nodes
            ],
            "edges": [
                {"source": e.source, "target": e.target, "edge_type": e.edge_type}
                for e in self.edges
            ],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ASTGraph":
        graph = cls(
            language=data["language"],
            source_path=data.get("source_path"),
            truncated=data.get("truncated", False),
            has_syntax_error=data.get("has_syntax_error", False),
        )
        graph.nodes = [
            ASTNode(
                node_id=n["node_id"],
                type=n["type"],
                is_named=n["is_named"],
                start_byte=n["start_byte"],
                end_byte=n["end_byte"],
                start_point=tuple(n["start_point"]),
                end_point=tuple(n["end_point"]),
                text=n.get("text"),
            )
            for n in data.get("nodes", [])
        ]
        graph.edges = [
            ASTEdge(source=e["source"], target=e["target"], edge_type=e.get("edge_type", "ast_child"))
            for e in data.get("edges", [])
        ]
        return graph
