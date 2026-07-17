from __future__ import annotations

EDGE_CATEGORY_IDS = {
    "ast": 0,
    "cfg": 1,
    "pdg": 2,  # reserved for the future PDG builder - see module docstring
    "unknown": 3,
}

NUM_EDGE_CATEGORIES = len(EDGE_CATEGORY_IDS)


def classify_edge_category(edge_type: str) -> str:
    """Map a fine-grained edge_type string to its coarse category name."""
    if edge_type == "ast_child":
        return "ast"
    if edge_type.startswith("cfg_"):
        return "cfg"
    if edge_type.startswith("pdg_"):
        return "pdg"
    return "unknown"


def edge_category_id(edge_type: str) -> int:
    return EDGE_CATEGORY_IDS[classify_edge_category(edge_type)]
