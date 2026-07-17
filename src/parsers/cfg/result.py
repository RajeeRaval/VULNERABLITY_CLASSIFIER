from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class FunctionCFGInfo:
    function_node_id: int
    entry_node_id: int
    exit_node_id: int
    warnings: List[str] = field(default_factory=list)


@dataclass
class CFGBuildResult:
    functions: List[FunctionCFGInfo] = field(default_factory=list)
    num_cfg_edges_added: int = 0
    warnings: List[str] = field(default_factory=list)

    @property
    def num_functions(self) -> int:
        return len(self.functions)
