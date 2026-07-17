
from __future__ import annotations

from typing import List, Optional

from tree_sitter import Node

from ..context import BuildContext, TryFrame
from ..fragment import Fragment, add_edge, connect
from .base import LanguageAdapter


class PythonAdapter(LanguageAdapter):
    FUNCTION_TYPES = frozenset({"function_definition"})
    BLOCK_TYPES = frozenset({"block"})

    HANDLERS = {
        "if_statement": "build_if",
        "for_statement": "build_loop_with_else",
        "while_statement": "build_loop_with_else",
        "break_statement": "build_break",
        "continue_statement": "build_continue",
        "return_statement": "build_return",
        "try_statement": "build_try",
        "match_statement": "build_match",
    }


    def build_if(self, node: Node, ctx: BuildContext) -> Fragment:
        consequence = node.child_by_field_name("consequence")
        branches = [(node, consequence)]  # (decision_node, consequence_node)
        else_body: Optional[Node] = None

        for alt in node.children_by_field_name("alternative"):
            if alt.type == "elif_clause":
                branches.append((alt, alt.child_by_field_name("consequence")))
            elif alt.type == "else_clause":
                else_body = alt.child_by_field_name("body")

        entry = self.resolve(node)
        exits = []
        for idx, (decision_node, cons_node) in enumerate(branches):
            decision_id = self.resolve(decision_node)
            cons_frag = self.dispatch(cons_node, ctx)
            add_edge(self.graph, decision_id, cons_frag.entry, "cfg_branch_true")
            exits.extend(cons_frag.exits)

            if idx + 1 < len(branches):
                next_decision_id = self.resolve(branches[idx + 1][0])
                add_edge(self.graph, decision_id, next_decision_id, "cfg_branch_false")
            elif else_body is not None:
                else_frag = self.dispatch(else_body, ctx)
                add_edge(self.graph, decision_id, else_frag.entry, "cfg_branch_false")
                exits.extend(else_frag.exits)
            else:
                exits.append((decision_id, "cfg_branch_false"))

        return Fragment(entry=entry, exits=exits)


    def build_loop_with_else(self, node: Node, ctx: BuildContext) -> Fragment:
        header_id = self.resolve(node)
        body = node.child_by_field_name("body")
        else_clause = node.child_by_field_name("alternative")

        ctx.push_loop(continue_target=(header_id, "cfg_loop_back"))
        body_frag = self.dispatch(body, ctx)
        frame = ctx.pop_control()

        add_edge(self.graph, header_id, body_frag.entry, "cfg_branch_true")
        connect(self.graph, [(s, "cfg_loop_back") for s, _ in body_frag.exits], header_id)

        if else_clause is not None:
            else_body = else_clause.child_by_field_name("body")
            else_frag = self.dispatch(else_body, ctx)
            add_edge(self.graph, header_id, else_frag.entry, "cfg_branch_false")
            # break skips the else entirely - break_targets exit directly,
            # they are NOT routed through the else clause.
            exits = list(else_frag.exits) + frame.break_targets
        else:
            exits = [(header_id, "cfg_branch_false")] + frame.break_targets

        return Fragment(entry=header_id, exits=exits)

    def build_match(self, node: Node, ctx: BuildContext) -> Fragment:
        node_id = self.resolve(node)
        body = node.child_by_field_name("body")
        cases = [c for c in body.named_children if c.type == "case_clause"]

        exits = []
        has_wildcard = False
        for case in cases:
            pattern = case.children[1]  # case_pattern; no field name (verified)
            # The wildcard `_` is a distinct child token *inside* case_pattern
            # (case_pattern is not itself a leaf, so no text was captured for
            # it by the AST parser) - check the underlying node type directly
            # rather than relying on captured leaf text.
            if any(child.type == "_" for child in pattern.children):
                has_wildcard = True
            consequence = case.child_by_field_name("consequence")
            frag = self.dispatch(consequence, ctx)
            add_edge(self.graph, node_id, frag.entry, "cfg_switch_case")
            exits.extend(frag.exits)

        if not has_wildcard:
            exits.append((node_id, "cfg_switch_case"))

        return Fragment(entry=node_id, exits=exits)

   
    def build_try(self, node: Node, ctx: BuildContext) -> Fragment:
        body = node.child_by_field_name("body")
        except_clauses = [c for c in node.children if c.type == "except_clause"]
        else_clause = next((c for c in node.children if c.type == "else_clause"), None)
        finally_clause = next((c for c in node.children if c.type == "finally_clause"), None)

        except_frags: List[Fragment] = []
        for exc in except_clauses:
           
            handler_block = exc.children[-1]
            except_frags.append(self.dispatch(handler_block, ctx))

        ctx.try_stack.append(
            TryFrame(catch_entry_ids=[f.entry for f in except_frags if f.entry is not None])
        )
        body_frag = self.dispatch(body, ctx)
        ctx.try_stack.pop()

        normal_exits = list(body_frag.exits)
        if else_clause is not None:
            else_body = else_clause.child_by_field_name("body")
            else_frag = self.dispatch(else_body, ctx)
            connect(self.graph, normal_exits, else_frag.entry)
            normal_exits = else_frag.exits

        exits = list(normal_exits)
        for frag in except_frags:
            exits.extend(frag.exits)

        if finally_clause is not None:
            
            finally_block = finally_clause.children[-1]
            finally_frag = self.dispatch(finally_block, ctx)
            connect(self.graph, exits, finally_frag.entry)
            exits = finally_frag.exits

        return Fragment(entry=body_frag.entry, exits=exits)
