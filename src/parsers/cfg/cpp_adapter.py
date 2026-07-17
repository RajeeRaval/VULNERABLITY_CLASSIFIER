
from __future__ import annotations

from typing import List

from tree_sitter import Node

from ..context import BuildContext, TryFrame
from ..fragment import Fragment
from .c_adapter import CAdapter


class CppAdapter(CAdapter):
    HANDLERS = {
        **CAdapter.HANDLERS,
        "for_range_loop": "build_for_each",
        "try_statement": "build_try",
    }

    def build_try(self, node: Node, ctx: BuildContext) -> Fragment:
        body = node.child_by_field_name("body")
        catch_clauses = [c for c in node.children if c.type == "catch_clause"]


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

        return Fragment(entry=body_frag.entry, exits=exits)
