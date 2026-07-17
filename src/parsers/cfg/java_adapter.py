from __future__ import annotations

from typing import List, Optional

from tree_sitter import Node

from ..context import BuildContext, TryFrame
from ..fragment import Fragment, add_edge, connect
from .base import CLikeLoopsMixin, LanguageAdapter


class JavaAdapter(CLikeLoopsMixin, LanguageAdapter):
    FOR_INIT_FIELD = "init"

    FUNCTION_TYPES = frozenset({"method_declaration", "constructor_declaration"})
    BLOCK_TYPES = frozenset({"block"})

    HANDLERS = {
        "if_statement": "build_if",
        "for_statement": "build_for",
        "enhanced_for_statement": "build_for_each",
        "while_statement": "build_while",
        "do_statement": "build_do_while",
        "switch_expression": "build_switch",
        "break_statement": "build_break",
        "continue_statement": "build_continue",
        "return_statement": "build_return",
        "try_statement": "build_try",
        "labeled_statement": "build_labeled_statement",
    }

    def extract_label(self, node: Node) -> Optional[str]:
        # break_statement / continue_statement children: [keyword, identifier?, ';']
        for child in node.children:
            if child.type == "identifier":
                return self.get_text(child)
        return None

    def build_labeled_statement(self, node: Node, ctx: BuildContext) -> Fragment:
        # Verified shape: [identifier, ':', inner_statement] - no field names.
        label_node = node.children[0]
        inner = node.children[-1]
        ctx.pending_label = self.get_text(label_node)
        return self.dispatch(inner, ctx)

    def build_if(self, node: Node, ctx: BuildContext) -> Fragment:
        node_id = self.resolve(node)
        consequence = node.child_by_field_name("consequence")
        cons_frag = self.dispatch(consequence, ctx)
        add_edge(self.graph, node_id, cons_frag.entry, "cfg_branch_true")
        exits = list(cons_frag.exits)

        alternative = node.child_by_field_name("alternative")  # if_statement or block, or None
        if alternative is not None:
            alt_frag = self.dispatch(alternative, ctx)
            add_edge(self.graph, node_id, alt_frag.entry, "cfg_branch_false")
            exits.extend(alt_frag.exits)
        else:
            exits.append((node_id, "cfg_branch_false"))

        return Fragment(entry=node_id, exits=exits)

    @staticmethod
    def _is_default_label(label_node: Node) -> bool:
        return any(child.type == "default" for child in label_node.children)

    def build_switch(self, node: Node, ctx: BuildContext) -> Fragment:
        body = node.child_by_field_name("body")  # switch_block
        rules = [c for c in body.named_children if c.type == "switch_rule"]
        if rules:
            return self._build_switch_arrow(node, rules, ctx)
        groups = [c for c in body.named_children if c.type == "switch_block_statement_group"]
        return self._build_switch_colon(node, groups, ctx)

    def _build_switch_colon(self, node: Node, groups: List[Node], ctx: BuildContext) -> Fragment:
        node_id = self.resolve(node)
        ctx.push_switch(label=ctx.take_pending_label())
        group_frags: List[Fragment] = []
        has_default = False
        for group in groups:
            label = group.children[0]  # switch_label
            if self._is_default_label(label):
                has_default = True
            group_id = self.resolve(group)
            stmts = self.children_after_colon(group)
            seq = self.build_sequence(stmts, ctx)
            if seq is not None:
                add_edge(self.graph, group_id, seq.entry, "cfg_next")
                group_frags.append(Fragment(entry=group_id, exits=seq.exits))
            else:
                group_frags.append(Fragment(entry=group_id, exits=[(group_id, "cfg_next")]))
        frame = ctx.pop_control()

        for frag in group_frags:
            add_edge(self.graph, node_id, frag.entry, "cfg_switch_case")
        for i in range(len(group_frags) - 1):
            connect(self.graph, group_frags[i].exits, group_frags[i + 1].entry)

        exits = list(frame.break_targets)
        if group_frags:
            exits.extend(group_frags[-1].exits)
        if not has_default:
            exits.append((node_id, "cfg_switch_case"))

        return Fragment(entry=node_id, exits=exits)

    def _build_switch_arrow(self, node: Node, rules: List[Node], ctx: BuildContext) -> Fragment:
        node_id = self.resolve(node)
        ctx.push_switch(label=ctx.take_pending_label())
        exits: List = []
        has_default = False
        for rule in rules:
            label = rule.children[0]
            if self._is_default_label(label):
                has_default = True
            # switch_rule: [switch_label, '->', stmt/expr/block] - no fallthrough.
            body_stmt = rule.children[-1]
            frag = self.dispatch(body_stmt, ctx)
            add_edge(self.graph, node_id, frag.entry, "cfg_switch_case")
            exits.extend(frag.exits)
        frame = ctx.pop_control()
        exits.extend(frame.break_targets)
        if not has_default:
            exits.append((node_id, "cfg_switch_case"))
        return Fragment(entry=node_id, exits=exits)

    def build_try(self, node: Node, ctx: BuildContext) -> Fragment:
        body = node.child_by_field_name("body")
        catch_clauses = [c for c in node.children if c.type == "catch_clause"]
        finally_clause = next((c for c in node.children if c.type == "finally_clause"), None)

        catch_frags: List[Fragment] = []
        for cc in catch_clauses:
            handler_body = cc.child_by_field_name("body")
            catch_frags.append(self.dispatch(handler_body, ctx))

        ctx.try_stack.append(
            TryFrame(catch_entry_ids=[f.entry for f in catch_frags if f.entry is not None])
        )
        body_frag = self.dispatch(body, ctx)
        ctx.try_stack.pop()

        exits = list(body_frag.exits)
        for frag in catch_frags:
            exits.extend(frag.exits)

        if finally_clause is not None:
            # Verified shape: ['finally', block] - no field name on the block.
            finally_block = finally_clause.children[-1]
            finally_frag = self.dispatch(finally_block, ctx)
            connect(self.graph, exits, finally_frag.entry)
            exits = finally_frag.exits

        return Fragment(entry=body_frag.entry, exits=exits)
