
from __future__ import annotations

from typing import List, Optional

from tree_sitter import Node

from ..context import BuildContext
from ..fragment import Fragment, add_edge, connect
from .base import CLikeLoopsMixin, LanguageAdapter


class CAdapter(CLikeLoopsMixin, LanguageAdapter):
    FUNCTION_TYPES = frozenset({"function_definition"})
    BLOCK_TYPES = frozenset({"compound_statement"})

    HANDLERS = {
        "if_statement": "build_if",
        "for_statement": "build_for",
        "while_statement": "build_while",
        "do_statement": "build_do_while",
        "switch_statement": "build_switch",
        "break_statement": "build_break",
        "continue_statement": "build_continue",
        "return_statement": "build_return",
    }

    def build_if(self, node: Node, ctx: BuildContext) -> Fragment:
        node_id = self.resolve(node)
        consequence = node.child_by_field_name("consequence")
        cons_frag = self.dispatch(consequence, ctx)
        add_edge(self.graph, node_id, cons_frag.entry, "cfg_branch_true")
        exits = list(cons_frag.exits)

        alternative = node.child_by_field_name("alternative")  # else_clause, or None
        if alternative is not None:
            # else_clause is always exactly ["else", inner]; inner is either
            # a nested if_statement (else-if) or a plain block/statement.
            inner = alternative.children[-1]
            alt_frag = self.dispatch(inner, ctx)
            add_edge(self.graph, node_id, alt_frag.entry, "cfg_branch_false")
            exits.extend(alt_frag.exits)
        else:
            exits.append((node_id, "cfg_branch_false"))

        return Fragment(entry=node_id, exits=exits)

    def build_switch(self, node: Node, ctx: BuildContext) -> Fragment:
        node_id = self.resolve(node)
        body = node.child_by_field_name("body")
        case_nodes = [c for c in body.named_children if c.type == "case_statement"]

        ctx.push_switch(label=ctx.take_pending_label())
        case_frags: List[Fragment] = []
        has_default = False
        for case_node in case_nodes:
            if case_node.child_by_field_name("value") is None:
                has_default = True
            case_id = self.resolve(case_node)
            stmts = self.children_after_colon(case_node)
            seq = self.build_sequence(stmts, ctx)
            if seq is not None:
                add_edge(self.graph, case_id, seq.entry, "cfg_next")
                case_frags.append(Fragment(entry=case_id, exits=seq.exits))
            else:
                # No trailing statements: this label is a pure fallthrough
                # marker into whatever the next case_statement is.
                case_frags.append(Fragment(entry=case_id, exits=[(case_id, "cfg_next")]))
        frame = ctx.pop_control()

        for frag in case_frags:
            add_edge(self.graph, node_id, frag.entry, "cfg_switch_case")

        for i in range(len(case_frags) - 1):
            connect(self.graph, case_frags[i].exits, case_frags[i + 1].entry)

        exits = list(frame.break_targets)
        if case_frags:
            exits.extend(case_frags[-1].exits)
        if not has_default:
            # No case matched at all (no default present): control skips
            # the whole switch body entirely.
            exits.append((node_id, "cfg_switch_case"))

        return Fragment(entry=node_id, exits=exits)
