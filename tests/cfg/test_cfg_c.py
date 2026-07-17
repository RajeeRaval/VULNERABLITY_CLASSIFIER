from .helpers import edges_from, find_all, find_first, find_nth, has_edge, node_type, parse_and_build


def test_if_else_if_else_nested():
    src = """
int f(int x) {
    if (x == 1) {
        a();
    } else if (x == 2) {
        b();
    } else {
        c();
    }
    after();
}
"""
    graph, idx, result = parse_and_build("c", src)
    assert result.warnings == []

    outer_if = find_first(idx.root, "if_statement")
    inner_if = find_nth(idx.root, "if_statement", 2)
    outer_id = idx.resolve(outer_if)
    inner_id = idx.resolve(inner_if)

    # outer's else_clause unwraps directly to the nested if_statement
    assert has_edge(graph, outer_id, inner_id, "cfg_branch_false")
    assert any(e == "cfg_branch_true" for _, e in edges_from(graph, outer_id))
    assert any(e == "cfg_branch_true" for _, e in edges_from(graph, inner_id))
    assert any(e == "cfg_branch_false" for _, e in edges_from(graph, inner_id))


def test_if_no_else():
    src = """
void f(int x) {
    if (x > 0) {
        a();
    }
    after();
}
"""
    graph, idx, result = parse_and_build("c", src)
    if_node = find_first(idx.root, "if_statement")
    after_call = find_nth(idx.root, "expression_statement", 2)
    assert has_edge(graph, idx.resolve(if_node), idx.resolve(after_call), "cfg_branch_false")


def test_classic_for_loop_structure():
    src = """
void f() {
    for (int i = 0; i < 10; i = i + 1) {
        work();
    }
    after();
}
"""
    graph, idx, result = parse_and_build("c", src)
    assert result.warnings == []
    for_node = find_first(idx.root, "for_statement")
    for_id = idx.resolve(for_node)
    init = for_node.child_by_field_name("initializer")
    update = for_node.child_by_field_name("update")
    init_id = idx.resolve(init)
    update_id = idx.resolve(update)

    # init -> header, header -true-> body, body -> update -> header (loop_back), header -false-> after
    assert has_edge(graph, init_id, for_id, "cfg_next")
    assert has_edge(graph, update_id, for_id, "cfg_loop_back")
    assert any(e == "cfg_branch_true" for _, e in edges_from(graph, for_id))
    assert any(e == "cfg_branch_false" for _, e in edges_from(graph, for_id))

    work_call = find_first(idx.root, "expression_statement")
    work_id = idx.resolve(work_call)
    assert has_edge(graph, work_id, update_id, "cfg_loop_back")


def test_for_loop_break_and_continue_target_update():
    src = """
void f() {
    for (int i = 0; i < 10; i = i + 1) {
        if (i == 5) { break; }
        if (i == 2) { continue; }
    }
    after();
}
"""
    graph, idx, result = parse_and_build("c", src)
    assert result.warnings == []
    for_node = find_first(idx.root, "for_statement")
    update = for_node.child_by_field_name("update")
    update_id = idx.resolve(update)
    break_node = find_first(idx.root, "break_statement")
    continue_node = find_first(idx.root, "continue_statement")

    # continue targets the update step (not directly the header) - correct
    # for-loop semantics: continue must still run the increment.
    assert has_edge(graph, idx.resolve(continue_node), update_id, "cfg_loop_back")

    for_id = idx.resolve(for_node)
    break_targets = [t for t, e in edges_from(graph, idx.resolve(break_node)) if e == "cfg_next"]
    assert len(break_targets) == 1
    # break's target must be the same thing the header's false-branch goes to
    header_false_targets = [t for t, e in edges_from(graph, for_id) if e == "cfg_branch_false"]
    assert break_targets[0] == header_false_targets[0]


def test_infinite_for_loop_no_init_no_update():
    src = """
void f() {
    for (;;) {
        break;
    }
}
"""
    graph, idx, result = parse_and_build("c", src)
    assert result.warnings == []
    for_node = find_first(idx.root, "for_statement")
    for_id = idx.resolve(for_node)
    break_node = find_first(idx.root, "break_statement")
    # entry with no init is the header itself
    info = result.functions[0]
    assert has_edge(graph, info.function_node_id, for_id, "cfg_next")


def test_while_loop():
    src = """
void f() {
    while (cond()) {
        work();
    }
    after();
}
"""
    graph, idx, result = parse_and_build("c", src)
    assert result.warnings == []
    while_node = find_first(idx.root, "while_statement")
    while_id = idx.resolve(while_node)
    work_call = find_first(idx.root, "expression_statement")
    work_id = idx.resolve(work_call)
    assert has_edge(graph, while_id, work_id, "cfg_branch_true")
    assert has_edge(graph, work_id, while_id, "cfg_loop_back")


def test_do_while_executes_body_before_condition():
    src = """
void f() {
    int i = 0;
    do {
        work();
        i = i + 1;
    } while (i < 10);
    after();
}
"""
    graph, idx, result = parse_and_build("c", src)
    assert result.warnings == []
    do_node = find_first(idx.root, "do_statement")
    do_id = idx.resolve(do_node)
    work_call = find_first(idx.root, "expression_statement")
    # entry into the do-while construct is the body's first statement, not
    # the do_statement node itself (body executes unconditionally first).
    info = result.functions[0]
    # find the edge from function entry through the `int i=0;` decl to do-while
    assert node_type(graph, do_id) == "do_statement"
    assert has_edge(graph, do_id, idx.resolve(work_call), "cfg_branch_true")


def test_switch_fallthrough_empty_case():
    src = """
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
"""
    graph, idx, result = parse_and_build("c", src)
    assert result.warnings == []
    switch_node = find_first(idx.root, "switch_statement")
    switch_id = idx.resolve(switch_node)
    case1, case2 = find_all(idx.root, "case_statement")[:2]
    case1_id = idx.resolve(case1)
    case2_id = idx.resolve(case2)

    # header dispatches to every case label directly (multi-way branch)
    assert has_edge(graph, switch_id, case1_id, "cfg_switch_case")
    assert has_edge(graph, switch_id, case2_id, "cfg_switch_case")

    # empty case 1 falls through to case 2's label
    assert has_edge(graph, case1_id, case2_id, "cfg_next")

    break_node = find_first(idx.root, "break_statement")
    return_node = find_first(idx.root, "return_statement")
    # break exits the switch to whatever comes after (same as "no match" edge target)
    header_no_match = [t for t, e in edges_from(graph, switch_id) if e == "cfg_switch_case"]
    # default present in this test, so there should be exactly 3 cfg_switch_case
    # edges from the header (case1, case2, default) and NO extra "no match" edge.
    assert len(header_no_match) == 3


def test_switch_without_default_has_no_match_edge():
    src = """
int f(int x) {
    switch (x) {
        case 1:
            a();
            break;
    }
    after();
    return 0;
}
"""
    graph, idx, result = parse_and_build("c", src)
    switch_node = find_first(idx.root, "switch_statement")
    switch_id = idx.resolve(switch_node)
    after_call = find_nth(idx.root, "expression_statement", 2)
    # no default -> header must ALSO connect directly to after-switch
    assert has_edge(graph, switch_id, idx.resolve(after_call), "cfg_switch_case")


def test_function_entry_and_exit():
    src = """
int f(int x) {
    if (x) {
        return 1;
    }
    return 0;
}
"""
    graph, idx, result = parse_and_build("c", src)
    assert result.num_functions == 1
    info = result.functions[0]
    assert node_type(graph, info.exit_node_id) == "_cfg_function_exit"
    for rn in find_all(idx.root, "return_statement"):
        assert has_edge(graph, idx.resolve(rn), info.exit_node_id, "cfg_return")
