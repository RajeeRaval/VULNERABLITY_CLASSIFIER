from __future__ import annotations

import logging
from typing import List, Optional

from tree_sitter import Node

from ast_parser import ASTGraph, NodeIndex

from ..context import BuildContext
from ..fragment import ExitPoint, Fragment, add_edge, connect

logger = logging.getLogger(__name__)


class LanguageAdapter:
    """Base class for a per-language CFG construction adapter."""


    FUNCTION_TYPES: frozenset = frozenset()


    BLOCK_TYPES: frozenset = frozenset()

    HANDLERS: dict = {}

    def __init__(self, graph: ASTGraph, node_index: NodeIndex):
        self.graph = graph
        self.node_index = node_index

 
    def resolve(self, node: Optional[Node]) -> Optional[int]:
        return self.node_index.resolve(node)

    def get_text(self, node: Optional[Node]) -> str:
        """Best-effort text for a (typically leaf) node, reusing the text
        already captured by the AST parser rather than re-reading source
        bytes (the CFG builder never touches raw source)."""
        node_id = self.resolve(node)
        if node_id is None or not (0 <= node_id < len(self.graph.nodes)):
            return ""
        return self.graph.nodes[node_id].text or ""

    @staticmethod
    def children_after_colon(node: Node) -> List[Node]:
        """Shared helper for switch-case-like nodes whose grammar shape is
        `[label-tokens...] ':' stmt*` (C's `case_statement`, Java's
        `switch_block_statement_group`). Returns the statement nodes after
        the first literal ':' token, filtered to named nodes only.
        """
        children = node.children
        colon_index = next((i for i, c in enumerate(children) if c.type == ":"), None)
        if colon_index is None:
            return [c for c in children if c.is_named]
        return [c for c in children[colon_index + 1:] if c.is_named]

    def dispatch(self, node: Node, ctx: BuildContext) -> Fragment:
        node_id = self.resolve(node)
        if node_id is None:
            ctx.warnings.append(
                f"Unresolved node type={node.type!r} span=({node.start_byte},{node.end_byte}) "
                f"- likely beyond max_nodes_per_graph truncation; skipped."
            )
            return Fragment.empty()

        if node.type in self.FUNCTION_TYPES:
            # Nested/local function or method: opaque in the enclosing flow.
            fragment = self._leaf(node_id)
        else:
            handler_name = self.HANDLERS.get(node.type)
            if handler_name is not None:
                fragment = getattr(self, handler_name)(node, ctx)
            elif node.type in self.BLOCK_TYPES:
                fragment = self.build_block(node, ctx)
            else:
                fragment = self._leaf(node_id)

        self._attach_exception_edges(fragment, ctx)
        return fragment

    def _leaf(self, node_id: int) -> Fragment:
        return Fragment(entry=node_id, exits=[(node_id, "cfg_next")])

    def _attach_exception_edges(self, fragment: Fragment, ctx: BuildContext) -> None:
        """Approximate exceptional control flow: any statement built while
        one or more `try` frames are active gets an edge to each active
        frame's catch-handler entries. This over-approximates real
        semantics (it doesn't know whether a given exception type would
        actually be caught), which is a deliberate, documented scope
        boundary - see cfg_builder/README.md.
        """
        if fragment.entry is None:
            return
        for try_frame in ctx.try_stack:
            for catch_entry_id in try_frame.catch_entry_ids:
                add_edge(self.graph, fragment.entry, catch_entry_id, "cfg_exception")

    def build_block(self, block_node: Node, ctx: BuildContext) -> Fragment:
        return self.build_sequence(list(block_node.named_children), ctx) or Fragment.empty()

    def build_sequence(self, stmt_nodes: List[Node], ctx: BuildContext) -> Optional[Fragment]:
        """Sequentially compose an explicit list of statement nodes
        (used both for block bodies and for the trailing statements after
        a `case`/`switch_label`). Returns `None` for an empty list so
        callers can apply their own pass-through behavior (e.g. a case
        label with no statements is a fallthrough marker, not "nothing").
        """
        if not stmt_nodes:
            return None
        entry: Optional[int] = None
        pending_exits: List[ExitPoint] = []
        for stmt in stmt_nodes:
            frag = self.dispatch(stmt, ctx)
            if frag.entry is None:
                continue
            if entry is None:
                entry = frag.entry
            else:
                connect(self.graph, pending_exits, frag.entry)
            pending_exits = frag.exits
        return Fragment(entry=entry, exits=pending_exits)

    def extract_label(self, node: Node) -> Optional[str]:
        """Override where `break`/`continue` can carry a label (Java)."""
        return None

    def build_break(self, node: Node, ctx: BuildContext) -> Fragment:
        node_id = self.resolve(node)
        label = self.extract_label(node)
        frame = ctx.find_break_frame(label)
        if frame is None:
            ctx.warnings.append(
                f"'break' at node_id={node_id} has no enclosing loop/switch "
                f"(label={label!r}); no CFG edge added for it."
            )
            return Fragment(entry=node_id, exits=[])
        frame.break_targets.append((node_id, "cfg_next"))
        return Fragment(entry=node_id, exits=[])

    def build_continue(self, node: Node, ctx: BuildContext) -> Fragment:
        node_id = self.resolve(node)
        label = self.extract_label(node)
        frame = ctx.find_continue_frame(label)
        if frame is None:
            ctx.warnings.append(
                f"'continue' at node_id={node_id} has no enclosing loop "
                f"(label={label!r}); no CFG edge added for it."
            )
            return Fragment(entry=node_id, exits=[])
        target_id, edge_type = frame.continue_target
        add_edge(self.graph, node_id, target_id, edge_type)
        return Fragment(entry=node_id, exits=[])

    def build_return(self, node: Node, ctx: BuildContext) -> Fragment:
        node_id = self.resolve(node)
        add_edge(self.graph, node_id, ctx.function_exit_id, "cfg_return")
        return Fragment(entry=node_id, exits=[])


class CLikeLoopsMixin:
    """Shared `for` / `while` / `do-while` handling for C, C++, and Java,
    whose grammars were verified to expose identical `condition` / `body`
    fields for `while_statement` / `do_statement`, and near-identical
    fields for classic `for_statement` (the initializer field is named
    `initializer` in C/C++ and `init` in Java - parametrized below).
    """

    FOR_INIT_FIELD = "initializer"

    def build_while(self, node: Node, ctx: BuildContext) -> Fragment:
        header_id = self.resolve(node)
        body = node.child_by_field_name("body")
        label = ctx.take_pending_label()
        ctx.push_loop(continue_target=(header_id, "cfg_loop_back"), label=label)
        body_frag = self.dispatch(body, ctx)
        frame = ctx.pop_control()

        add_edge(self.graph, header_id, body_frag.entry, "cfg_branch_true")
        
        connect(self.graph, [(s, "cfg_loop_back") for s, _ in body_frag.exits], header_id)

        exits = [(header_id, "cfg_branch_false")] + frame.break_targets
        return Fragment(entry=header_id, exits=exits)

    def build_do_while(self, node: Node, ctx: BuildContext) -> Fragment:
        header_id = self.resolve(node)
        body = node.child_by_field_name("body")
        label = ctx.take_pending_label()
        ctx.push_loop(continue_target=(header_id, "cfg_loop_back"), label=label)
        body_frag = self.dispatch(body, ctx)
        frame = ctx.pop_control()

        connect(self.graph, [(s, "cfg_loop_back") for s, _ in body_frag.exits], header_id)
        add_edge(self.graph, header_id, body_frag.entry, "cfg_branch_true")
        exits = [(header_id, "cfg_branch_false")] + frame.break_targets
        return Fragment(entry=body_frag.entry, exits=exits)

    def build_for(self, node: Node, ctx: BuildContext) -> Fragment:
        init = node.child_by_field_name(self.FOR_INIT_FIELD)
        update = node.child_by_field_name("update")
        body = node.child_by_field_name("body")
        header_id = self.resolve(node)

        continue_target_id = self.resolve(update) if update is not None else header_id
        label = ctx.take_pending_label()
        ctx.push_loop(continue_target=(continue_target_id, "cfg_loop_back"), label=label)
        body_frag = self.dispatch(body, ctx)
        frame = ctx.pop_control()

        add_edge(self.graph, header_id, body_frag.entry, "cfg_branch_true")
        if update is not None:
            update_id = self.resolve(update)
            connect(self.graph, [(s, "cfg_loop_back") for s, _ in body_frag.exits], update_id)
            add_edge(self.graph, update_id, header_id, "cfg_loop_back")
        else:
            connect(self.graph, [(s, "cfg_loop_back") for s, _ in body_frag.exits], header_id)

        exits = [(header_id, "cfg_branch_false")] + frame.break_targets

        if init is not None:
            init_id = self.resolve(init)
            add_edge(self.graph, init_id, header_id, "cfg_next")
            entry = init_id
        else:
            entry = header_id

        return Fragment(entry=entry, exits=exits)

    def build_for_each(self, node: Node, ctx: BuildContext) -> Fragment:
        """Shared shape for Java's `enhanced_for_statement` and C++'s
        `for_range_loop`: no separate init/update, just condition-like
        iteration + body, structurally identical to a `while` loop.
        """
        return self.build_while(node, ctx)
