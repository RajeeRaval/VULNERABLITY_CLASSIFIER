from .helpers import block_entry_id, edges_from, find_all, find_first, find_nth, has_edge, node_type, parse_and_build


def test_if_elif_else_chain():
    src = """
def f(x):
    if x == 1:
        a()
    elif x == 2:
        b()
    elif x == 3:
        c()
    else:
        d()
    after()
"""
    graph, idx, result = parse_and_build("python", src)
    assert result.warnings == []

    if_node = find_first(idx.root, "if_statement")
    elif1, elif2 = find_all(idx.root, "elif_clause")
    else_clause = find_first(idx.root, "else_clause")

    if_id = idx.resolve(if_node)
    elif1_id = idx.resolve(elif1)
    elif2_id = idx.resolve(elif2)

    # decision chain: if -false-> elif1 -false-> elif2 -false-> else-body
    assert has_edge(graph, if_id, elif1_id, "cfg_branch_false")
    assert has_edge(graph, elif1_id, elif2_id, "cfg_branch_false")

    else_body = else_clause.child_by_field_name("body")
    expected_else_entry = block_entry_id(idx, else_body)
    else_body_entry = [t for t, e in edges_from(graph, elif2_id) if e == "cfg_branch_false"][0]
    assert else_body_entry == expected_else_entry

    # every branch's true-consequence exists
    assert any(e == "cfg_branch_true" for _, e in edges_from(graph, if_id))
    assert any(e == "cfg_branch_true" for _, e in edges_from(graph, elif1_id))
    assert any(e == "cfg_branch_true" for _, e in edges_from(graph, elif2_id))


def test_if_no_else_falls_through_to_next_statement():
    src = """
def f(x):
    if x > 0:
        a()
    after()
"""
    graph, idx, result = parse_and_build("python", src)
    assert result.warnings == []
    if_node = find_first(idx.root, "if_statement")
    after_call = find_nth(idx.root, "expression_statement", 2)  # a() is 1st, after() is 2nd
    if_id = idx.resolve(if_node)
    after_id = idx.resolve(after_call)
    assert has_edge(graph, if_id, after_id, "cfg_branch_false")


def test_for_else_break_skips_else():
    src = """
def f():
    for i in range(10):
        if i == 5:
            break
    else:
        no_break()
    after()
"""
    graph, idx, result = parse_and_build("python", src)
    assert result.warnings == []

    for_node = find_first(idx.root, "for_statement")
    break_node = find_first(idx.root, "break_statement")
    else_clause = find_first(idx.root, "else_clause")
    after_call = find_nth(idx.root, "expression_statement", 2)

    for_id = idx.resolve(for_node)
    break_id = idx.resolve(break_node)
    after_id = idx.resolve(after_call)
    else_body_entry = [t for t, e in edges_from(graph, for_id) if e == "cfg_branch_false"][0]

    # normal exhaustion (false) -> else-body
    assert node_type(graph, else_body_entry) != ""
    # break -> after (skips else) directly
    assert has_edge(graph, break_id, after_id, "cfg_next")
    # break must NOT go through the else body
    assert not has_edge(graph, break_id, else_body_entry, "cfg_next")


def test_while_true_break():
    src = """
def f():
    while True:
        break
    after()
"""
    graph, idx, result = parse_and_build("python", src)
    assert result.warnings == []
    while_node = find_first(idx.root, "while_statement")
    break_node = find_first(idx.root, "break_statement")
    after_call = find_first(idx.root, "expression_statement")
    while_id = idx.resolve(while_node)
    break_id = idx.resolve(break_node)
    after_id = idx.resolve(after_call)
    assert has_edge(graph, break_id, after_id, "cfg_next")
    assert has_edge(graph, while_id, break_id, "cfg_branch_true")


def test_continue_loops_back_to_header():
    src = """
def f():
    for i in range(10):
        if i == 2:
            continue
        work()
"""
    graph, idx, result = parse_and_build("python", src)
    assert result.warnings == []
    for_node = find_first(idx.root, "for_statement")
    continue_node = find_first(idx.root, "continue_statement")
    for_id = idx.resolve(for_node)
    continue_id = idx.resolve(continue_node)
    assert has_edge(graph, continue_id, for_id, "cfg_loop_back")


def test_return_connects_to_function_exit():
    src = """
def f(x):
    if x:
        return 1
    return 0
"""
    graph, idx, result = parse_and_build("python", src)
    assert result.num_functions == 1
    info = result.functions[0]
    return_nodes = find_all(idx.root, "return_statement")
    for rn in return_nodes:
        rid = idx.resolve(rn)
        assert has_edge(graph, rid, info.exit_node_id, "cfg_return")
    assert node_type(graph, info.exit_node_id) == "_cfg_function_exit"


def test_try_except_else_finally():
    src = """
def f():
    try:
        risky()
        more_risky()
    except ValueError as e:
        handle(e)
    except TypeError:
        pass
    else:
        ok()
    finally:
        cleanup()
    after()
"""
    graph, idx, result = parse_and_build("python", src)
    assert result.warnings == []

    risky_call = find_nth(idx.root, "expression_statement", 1)
    more_risky_call = find_nth(idx.root, "expression_statement", 2)
    except_clauses = find_all(idx.root, "except_clause")
    finally_clause = find_first(idx.root, "finally_clause")
    else_clause = find_first(idx.root, "else_clause")

    risky_id = idx.resolve(risky_call)
    more_risky_id = idx.resolve(more_risky_call)
    finally_block = finally_clause.children[-1]
    finally_id = block_entry_id(idx, finally_block)
    else_body = else_clause.child_by_field_name("body")
    else_id = block_entry_id(idx, else_body)

    # Approximate exception edges: both try-body statements can reach both handlers.
    for exc in except_clauses:
        handler_block = exc.children[-1]
        handler_id = block_entry_id(idx, handler_block)
        assert has_edge(graph, risky_id, handler_id, "cfg_exception")
        assert has_edge(graph, more_risky_id, handler_id, "cfg_exception")

    # Normal path (no exception): try-body -> else -> finally
    assert has_edge(graph, more_risky_id, else_id, "cfg_next")

    # else and both handlers all funnel into finally
    assert has_edge(graph, else_id, finally_id, "cfg_next")
    for exc in except_clauses:
        handler_block = exc.children[-1]
        handler_id = block_entry_id(idx, handler_block)
        assert has_edge(graph, handler_id, finally_id, "cfg_next")


def test_match_with_wildcard_has_no_fallthrough_edge():
    src = """
def f(x):
    match x:
        case 1:
            a()
        case 2 | 3:
            b()
        case _:
            c()
    after()
"""
    graph, idx, result = parse_and_build("python", src)
    assert result.warnings == []
    match_node = find_first(idx.root, "match_statement")
    match_id = idx.resolve(match_node)
    cases = find_all(idx.root, "case_clause")
    assert len(cases) == 3
    # every case dispatched directly from match header
    for case in cases:
        consequence = case.child_by_field_name("consequence")
        cid = block_entry_id(idx, consequence)
        assert has_edge(graph, match_id, cid, "cfg_switch_case")
    # wildcard present -> no extra "nothing matched" edge to `after()`
    after_call = find_nth(idx.root, "expression_statement", 4)  # a,b,c,after
    assert not has_edge(graph, match_id, idx.resolve(after_call), "cfg_switch_case")


def test_match_without_wildcard_has_fallthrough_edge():
    src = """
def f(x):
    match x:
        case 1:
            a()
        case 2:
            b()
    after()
"""
    graph, idx, result = parse_and_build("python", src)
    match_node = find_first(idx.root, "match_statement")
    match_id = idx.resolve(match_node)
    after_call = find_nth(idx.root, "expression_statement", 3)
    assert has_edge(graph, match_id, idx.resolve(after_call), "cfg_switch_case")


def test_nested_function_definition_is_opaque_in_outer_flow():
    src = """
def outer():
    def inner():
        return 1
    x = inner()
    return x
"""
    graph, idx, result = parse_and_build("python", src)
    assert result.warnings == []
    # Both outer and inner get independent CFGs.
    assert result.num_functions == 2

    inner_def = find_nth(idx.root, "function_definition", 2)
    inner_id = idx.resolve(inner_def)
    # inner's own def-node has an outgoing cfg_next into ITS body (its own CFG)
    assert any(e == "cfg_next" for _, e in edges_from(graph, inner_id))
    # but inner's def-node must NOT have an incoming cfg_branch_true/false
    # edge (it's just a plain sequential statement in outer's flow, not a
    # branch point)
    incoming_edge_types = [e.edge_type for e in graph.edges if e.target == inner_id]
    assert all(t in ("cfg_next", "ast_child") for t in incoming_edge_types)
