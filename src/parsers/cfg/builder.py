from __future__ import annotations

import logging
from typing import List

from tree_sitter import Node

from ast_parser import ASTGraph, ASTNode, NodeIndex

from .adapters import ADAPTERS, LanguageAdapter
from .context import BuildContext
from .exceptions import CFGBuildError
from .fragment import add_edge, connect
from .result import CFGBuildResult, FunctionCFGInfo

logger = logging.getLogger(__name__)


FUNCTION_EXIT_NODE_TYPE = "_cfg_function_exit"


def _find_function_nodes(root: Node, function_types: frozenset) -> List[Node]:

    found: List[Node] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in function_types:
            found.append(node)
        stack.extend(reversed(node.children))
   
    found.sort(key=lambda n: n.start_byte)
    return found


def _append_function_exit_node(graph: ASTGraph, function_node: Node) -> int:

    node_id = len(graph.nodes)
    end_point = (function_node.end_point.row, function_node.end_point.column)
    graph.nodes.append(
        ASTNode(
            node_id=node_id,
            type=FUNCTION_EXIT_NODE_TYPE,
            is_named=False,
            start_byte=function_node.end_byte,
            end_byte=function_node.end_byte,
            start_point=end_point,
            end_point=end_point,
            text=None,
        )
    )
    return node_id


class CFGBuilder:
 
    def __init__(self, language: str):
        if language not in ADAPTERS:
            raise CFGBuildError(
                f"No CFG adapter for language '{language}'. Available: {sorted(ADAPTERS.keys())}"
            )
        self.language = language
        self._adapter_cls = ADAPTERS[language]

    def build(self, graph: ASTGraph, node_index: NodeIndex) -> CFGBuildResult:
        if graph.language != self.language:
            raise CFGBuildError(
                f"Graph language '{graph.language}' does not match this "
                f"CFGBuilder's language '{self.language}'"
            )

        adapter: LanguageAdapter = self._adapter_cls(graph, node_index)
        edges_before = len(graph.edges)

        function_nodes = _find_function_nodes(node_index.root, adapter.FUNCTION_TYPES)
        result = CFGBuildResult()

        for function_node in function_nodes:
            function_id = node_index.resolve(function_node)
            if function_id is None:
                result.warnings.append(
                    f"Skipped a function-like node (type={function_node.type!r}) "
                    f"that was not found in the AST graph (likely truncated)."
                )
                continue

            body = function_node.child_by_field_name("body")
            if body is None:
                # e.g. an abstract/native method declaration with no body.
                result.warnings.append(
                    f"Function node_id={function_id} (type={function_node.type!r}) "
                    f"has no body; no CFG built for it."
                )
                continue

            exit_id = _append_function_exit_node(graph, function_node)
            ctx = BuildContext(function_exit_id=exit_id)

            body_fragment = adapter.dispatch(body, ctx)
            connect(graph, body_fragment.exits, exit_id)
            add_edge(graph, function_id, body_fragment.entry, "cfg_next")

            result.functions.append(
                FunctionCFGInfo(
                    function_node_id=function_id,
                    entry_node_id=function_id,
                    exit_node_id=exit_id,
                    warnings=list(ctx.warnings),
                )
            )
            result.warnings.extend(ctx.warnings)

        result.num_cfg_edges_added = len(graph.edges) - edges_before
        return result


def build_cfg(graph: ASTGraph, node_index: NodeIndex) -> CFGBuildResult:

    builder = CFGBuilder(graph.language)
    return builder.build(graph, node_index)
