from .helpers import block_entry_id, edges_from, find_all, find_first, has_edge, node_type, parse_and_build


def test_try_multiple_catches_exception_edges():
    src = """
void f() {
    try {
        risky();
        more_risky();
    } catch (const std::exception& e) {
        handle(e);
    } catch (...) {
        handle_all();
    }
    after();
}
"""
    graph, idx, result = parse_and_build("cpp", src)
    assert result.warnings == []

    calls = find_all(idx.root, "expression_statement")
    risky_id = idx.resolve(calls[0])
    more_risky_id = idx.resolve(calls[1])
    catch_clauses = find_all(idx.root, "catch_clause")
    assert len(catch_clauses) == 2

    for cc in catch_clauses:
        handler_body = cc.child_by_field_name("body")
        handler_id = block_entry_id(idx, handler_body)
        assert has_edge(graph, risky_id, handler_id, "cfg_exception")
        assert has_edge(graph, more_risky_id, handler_id, "cfg_exception")

    # normal (non-exceptional) path: try body sequences risky -> more_risky
    assert has_edge(graph, risky_id, more_risky_id, "cfg_next")

    # after both handlers, control reaches after() (no finally in C++)
    after_id = idx.resolve(calls[-1])
    for cc in catch_clauses:
        handler_body = cc.child_by_field_name("body")
        handler_id = block_entry_id(idx, handler_body)
        assert has_edge(graph, handler_id, after_id, "cfg_next")


def test_no_exception_edges_outside_try():
    """A statement outside any try must never get a cfg_exception edge."""
    src = """
void f() {
    plain_call();
    try {
        risky();
    } catch (...) {
        handle();
    }
}
"""
    graph, idx, result = parse_and_build("cpp", src)
    plain_call = find_first(idx.root, "expression_statement")
    plain_id = idx.resolve(plain_call)
    exception_edges_from_plain = [e for e in graph.edges if e.source == plain_id and e.edge_type == "cfg_exception"]
    assert exception_edges_from_plain == []


def test_range_based_for():
    src = """
void f() {
    for (auto& x : items) {
        process(x);
    }
    after();
}
"""
    graph, idx, result = parse_and_build("cpp", src)
    assert result.warnings == []
    for_node = find_first(idx.root, "for_range_loop")
    for_id = idx.resolve(for_node)
    process_call = find_first(idx.root, "expression_statement")
    process_id = idx.resolve(process_call)
    assert has_edge(graph, for_id, process_id, "cfg_branch_true")
    assert has_edge(graph, process_id, for_id, "cfg_loop_back")
    after_call = find_all(idx.root, "expression_statement")[-1]
    assert has_edge(graph, for_id, idx.resolve(after_call), "cfg_branch_false")


def test_nested_try_over_approximates_to_both_handlers():
    """A statement inside a nested try should (conservatively) reach both
    the inner and the outer try's handlers - a documented over-
    approximation, since static analysis here doesn't match exception
    types.
    """
    src = """
void f() {
    try {
        try {
            risky();
        } catch (InnerEx& e) {
            inner_handle(e);
        }
    } catch (OuterEx& e) {
        outer_handle(e);
    }
}
"""
    graph, idx, result = parse_and_build("cpp", src)
    risky_call = find_first(idx.root, "expression_statement")
    risky_id = idx.resolve(risky_call)
    catch_clauses = find_all(idx.root, "catch_clause")
    assert len(catch_clauses) == 2
    for cc in catch_clauses:
        handler_body = cc.child_by_field_name("body")
        handler_id = block_entry_id(idx, handler_body)
        assert has_edge(graph, risky_id, handler_id, "cfg_exception")
