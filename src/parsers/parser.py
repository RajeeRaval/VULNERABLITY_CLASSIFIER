from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tree_sitter import Node, Parser as TSParser

from .grammar_loader import load_languages
from .graph import ASTEdge, ASTGraph, ASTNode
from .node_index import NodeIndex, NodeIndexBuilder

logger = logging.getLogger(__name__)

_MAX_LEAF_TEXT_LEN = 64


class ASTParseError(Exception):
    """Raised when source code cannot be parsed for a given language."""


class ASTParser:
    """Parses source code into `ASTGraph` objects using tree-sitter.

    One instance handles every language it was constructed with; grammars
    are loaded once and reused across `parse_source` / `parse_file` calls.
    """

    def __init__(
        self,
        languages: List[str],
        max_nodes_per_graph: int = 2000,
        grammars_dir: str = "",
        build_dir: str = "",
        capture_leaf_text: bool = True,
    ) -> None:
        if not languages:
            raise ValueError("ASTParser requires at least one language")
        if max_nodes_per_graph <= 0:
            raise ValueError("max_nodes_per_graph must be positive")

        self.max_nodes_per_graph = max_nodes_per_graph
        self.capture_leaf_text = capture_leaf_text

        ts_languages = load_languages(languages, grammars_dir=grammars_dir, build_dir=build_dir)
        self._parsers: Dict[str, TSParser] = {
            lang: TSParser(ts_lang) for lang, ts_lang in ts_languages.items()
        }

    @classmethod
    def from_config(cls, ast_cfg) -> "ASTParser":
        """Build directly from an `ASTCFGConfig` (see config/schema.py)."""
        return cls(
            languages=ast_cfg.languages,
            max_nodes_per_graph=ast_cfg.max_nodes_per_graph,
            grammars_dir=ast_cfg.tree_sitter_grammars_dir,
            build_dir=ast_cfg.parser_build_dir,
        )

    def supported_languages(self) -> List[str]:
        return sorted(self._parsers.keys())

    def parse_source(
        self,
        source_code: str,
        language: str,
        source_path: Optional[str] = None,
    ) -> ASTGraph:
        """Parse a single in-memory source string into an `ASTGraph`.

        Equivalent to `parse_source_indexed(...)[0]`, kept for callers that
        only need the plain graph (e.g. caching to disk) and don't need to
        navigate the original tree-sitter tree afterward.
        """
        graph, _node_index = self.parse_source_indexed(source_code, language, source_path)
        return graph

    def parse_file(self, file_path: str, language: str) -> ASTGraph:
        """Parse a source file from disk into an `ASTGraph`."""
        graph, _node_index = self.parse_file_indexed(file_path, language)
        return graph

    def parse_source_indexed(
        self,
        source_code: str,
        language: str,
        source_path: Optional[str] = None,
    ) -> Tuple[ASTGraph, NodeIndex]:
        """Parse source into both an `ASTGraph` and a `NodeIndex`.

        The `NodeIndex` lets downstream modules (notably the CFG builder)
        navigate the *same* tree-sitter tree with full field-name awareness
        (`child_by_field_name`, etc.) and still resolve any node they touch
        back to the `node_id`s used in the `ASTGraph` - without re-parsing
        the source and without depending on tree-sitter `Node` object
        identity/hashing (see `node_index.py` for why).
        """
        if language not in self._parsers:
            raise ASTParseError(
                f"Language '{language}' is not loaded in this parser. "
                f"Available: {self.supported_languages()}"
            )

        source_bytes = source_code.encode("utf-8", errors="replace")
        parser = self._parsers[language]

        try:
            tree = parser.parse(source_bytes)
        except Exception as exc:
            raise ASTParseError(
                f"tree-sitter failed to parse '{source_path or '<in-memory>'}': {exc}"
            ) from exc

        graph = ASTGraph(language=language, source_path=source_path)
        graph.has_syntax_error = tree.root_node.has_error

        index_builder = NodeIndexBuilder()
        self._walk_tree(tree.root_node, source_bytes, graph, index_builder)
        node_index = index_builder.build(tree.root_node)

        if graph.has_syntax_error:
            logger.warning(
                "Syntax errors detected while parsing %s (language=%s); "
                "AST graph may be incomplete or contain ERROR nodes.",
                source_path or "<in-memory>",
                language,
            )

        return graph, node_index

    def parse_file_indexed(self, file_path: str, language: str) -> Tuple[ASTGraph, NodeIndex]:
        """Like `parse_file`, but also returns the `NodeIndex` (see
        `parse_source_indexed`)."""
        path = Path(file_path)
        if not path.exists():
            raise ASTParseError(f"Source file not found: {file_path}")
        source_code = path.read_text(encoding="utf-8", errors="replace")
        return self.parse_source_indexed(source_code, language=language, source_path=str(path))

    def _walk_tree(
        self,
        root: Node,
        source_bytes: bytes,
        graph: ASTGraph,
        index_builder: Optional[NodeIndexBuilder] = None,
    ) -> None:
        """Iterative pre-order walk building nodes + `ast_child` edges.

        Iterative (explicit stack) rather than recursive, since large real
        codebases can produce ASTs deep enough to risk Python's recursion
        limit. Traversal stops once `max_nodes_per_graph` is reached so a
        single pathological file cannot blow up memory; the graph is
        flagged `truncated` rather than silently dropping this fact.

        If `index_builder` is given, every node is also registered into it
        (structural-key -> node_id) in the same pass, so no second
        traversal of the tree is ever needed to build a `NodeIndex`.
        """
        next_id = 0
        stack = [(root, None)]  # (tree_sitter_node, parent_node_id_or_None)

        while stack:
            if next_id >= self.max_nodes_per_graph:
                graph.truncated = True
                logger.warning(
                    "AST for %s exceeded max_nodes_per_graph=%d; remaining nodes were truncated.",
                    graph.source_path or "<in-memory>",
                    self.max_nodes_per_graph,
                )
                break

            ts_node, parent_id = stack.pop()
            node_id = next_id
            next_id += 1

            text = None
            if self.capture_leaf_text and ts_node.child_count == 0:
                raw = source_bytes[ts_node.start_byte:ts_node.end_byte]
                text = raw.decode("utf-8", errors="replace")[:_MAX_LEAF_TEXT_LEN]

            graph.nodes.append(
                ASTNode(
                    node_id=node_id,
                    type=ts_node.type,
                    is_named=ts_node.is_named,
                    start_byte=ts_node.start_byte,
                    end_byte=ts_node.end_byte,
                    start_point=(ts_node.start_point.row, ts_node.start_point.column),
                    end_point=(ts_node.end_point.row, ts_node.end_point.column),
                    text=text,
                )
            )

            if index_builder is not None:
                index_builder.add(ts_node, node_id)

            if parent_id is not None:
                graph.edges.append(ASTEdge(source=parent_id, target=node_id, edge_type="ast_child"))

            # Push children in reverse so the stack pops them in left-to-right
            # order, giving node ids that match natural reading order.
            for child in reversed(ts_node.children):
                stack.append((child, node_id))
