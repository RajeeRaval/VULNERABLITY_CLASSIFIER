from .helpers import block_entry_id, edges_from, find_all, find_first, find_nth, has_edge, node_type, parse_and_build


def test_if_else_direct_no_wrapper_node():
    src = """
class Foo {
    int f(int x) {
        if (x == 1) {
            a();
        } else if (x == 2) {
            b();
        } else {
            c();
        }
        return 0;
    }
}
"""
    graph, idx, result = parse_and_build("java", src)
    assert result.warnings == []
    outer_if = find_first(idx.root, "if_statement")
    inner_if = find_nth(idx.root, "if_statement", 2)
    outer_id = idx.resolve(outer_if)
    inner_id = idx.resolve(inner_if)
    # alternative points directly at the nested if_statement - no else_clause hop
    assert has_edge(graph, outer_id, inner_id, "cfg_branch_false")


def test_enhanced_for():
    src = """
class Foo {
    void g() {
        for (String s : items) {
            process(s);
        }
        after();
    }
}
"""
    graph, idx, result = parse_and_build("java", src)
    assert result.warnings == []
    efor = find_first(idx.root, "enhanced_for_statement")
    efor_id = idx.resolve(efor)
    process_call = find_first(idx.root, "expression_statement")
    process_id = idx.resolve(process_call)
    assert has_edge(graph, efor_id, process_id, "cfg_branch_true")
    assert has_edge(graph, process_id, efor_id, "cfg_loop_back")


def test_labeled_continue_targets_outer_loop_skipping_inner():
    src = """
class Foo {
    void labeled() {
        outer:
        for (int i = 0; i < 5; i = i + 1) {
            for (int j = 0; j < 5; j = j + 1) {
                if (j == 2) { continue outer; }
                if (i == 3) { break outer; }
            }
        }
        after();
    }
}
"""
    graph, idx, result = parse_and_build("java", src)
    assert result.warnings == []

    outer_for = find_first(idx.root, "for_statement")
    outer_update = outer_for.child_by_field_name("update")
    outer_update_id = idx.resolve(outer_update)

    continue_node = find_first(idx.root, "continue_statement")
    break_node = find_first(idx.root, "break_statement")

    # labeled continue must target the OUTER loop's update step, not the
    # inner loop's.
    assert has_edge(graph, idx.resolve(continue_node), outer_update_id, "cfg_loop_back")

    # labeled break must target after the OUTER loop entirely, matching
    # the outer for-header's false-branch target.
    outer_id = idx.resolve(outer_for)
    header_false = [t for t, e in edges_from(graph, outer_id) if e == "cfg_branch_false"][0]
    break_targets = [t for t, e in edges_from(graph, idx.resolve(break_node)) if e == "cfg_next"]
    assert break_targets == [header_false]


def test_unlabeled_break_targets_innermost_loop():
    src = """
class Foo {
    void g() {
        for (int i = 0; i < 5; i = i + 1) {
            for (int j = 0; j < 5; j = j + 1) {
                if (j == 2) { break; }
            }
            after_inner();
        }
    }
}
"""
    graph, idx, result = parse_and_build("java", src)
    assert result.warnings == []
    inner_for = find_nth(idx.root, "for_statement", 2)
    inner_id = idx.resolve(inner_for)
    break_node = find_first(idx.root, "break_statement")
    header_false = [t for t, e in edges_from(graph, inner_id) if e == "cfg_branch_false"][0]
    break_targets = [t for t, e in edges_from(graph, idx.resolve(break_node)) if e == "cfg_next"]
    assert break_targets == [header_false]


def test_switch_colon_style_fallthrough():
    src = """
class Foo {
    int f(int x) {
        switch (x) {
            case 1:
            case 2:
                work();
                break;
            default:
                other();
        }
        return 0;
    }
}
"""
    graph, idx, result = parse_and_build("java", src)
    assert result.warnings == []
    switch_node = find_first(idx.root, "switch_expression")
    switch_id = idx.resolve(switch_node)
    groups = find_all(idx.root, "switch_block_statement_group")
    assert len(groups) == 3
    group1_id = idx.resolve(groups[0])
    group2_id = idx.resolve(groups[1])
    # empty group (case 1, no stmts) falls through to group 2 (case 2: work(); break;)
    assert has_edge(graph, group1_id, group2_id, "cfg_next")
    assert has_edge(graph, switch_id, group1_id, "cfg_switch_case")


def test_switch_arrow_style_no_fallthrough():
    src = """
class Foo {
    int f(int x) {
        switch (x) {
            case 1 -> a();
            case 2, 3 -> b();
            default -> c();
        }
        return 0;
    }
}
"""
    graph, idx, result = parse_and_build("java", src)
    assert result.warnings == []
    switch_node = find_first(idx.root, "switch_expression")
    switch_id = idx.resolve(switch_node)
    rules = find_all(idx.root, "switch_rule")
    assert len(rules) == 3
    rule_ids = [idx.resolve(r.children[-1]) for r in rules]
    # every rule dispatched directly from the header
    for rid in rule_ids:
        assert has_edge(graph, switch_id, rid, "cfg_switch_case")
    # NO fallthrough edges exist between consecutive rule entries
    for i in range(len(rule_ids) - 1):
        assert not has_edge(graph, rule_ids[i], rule_ids[i + 1], "cfg_next")
    # default is present, so there should be exactly 3 dispatch edges, no extra "no-match" edge
    dispatch_edges = [t for t, e in edges_from(graph, switch_id) if e == "cfg_switch_case"]
    assert len(dispatch_edges) == 3


def test_try_catch_finally():
    src = """
class Foo {
    void f() {
        try {
            risky();
        } catch (IOException e) {
            handle(e);
        } catch (RuntimeException e) {
            handle_rt(e);
        } finally {
            cleanup();
        }
        after();
    }
}
"""
    graph, idx, result = parse_and_build("java", src)
    assert result.warnings == []

    risky_call = find_first(idx.root, "expression_statement")
    risky_id = idx.resolve(risky_call)
    catch_clauses = find_all(idx.root, "catch_clause")
    assert len(catch_clauses) == 2
    finally_clause = find_first(idx.root, "finally_clause")
    finally_block = finally_clause.children[-1]
    finally_id = block_entry_id(idx, finally_block)

    for cc in catch_clauses:
        handler_body = cc.child_by_field_name("body")
        handler_id = block_entry_id(idx, handler_body)
        assert has_edge(graph, risky_id, handler_id, "cfg_exception")
        # every handler funnels into finally
        assert has_edge(graph, handler_id, finally_id, "cfg_next")

    # normal path also funnels into finally
    assert has_edge(graph, risky_id, finally_id, "cfg_next")


def test_function_entry_exit_method_declaration():
    src = """
class Foo {
    int f(int x) {
        if (x > 0) {
            return 1;
        }
        return 0;
    }
}
"""
    graph, idx, result = parse_and_build("java", src)
    assert result.num_functions == 1
    info = result.functions[0]
    assert node_type(graph, info.exit_node_id) == "_cfg_function_exit"
    for rn in find_all(idx.root, "return_statement"):
        assert has_edge(graph, idx.resolve(rn), info.exit_node_id, "cfg_return")
