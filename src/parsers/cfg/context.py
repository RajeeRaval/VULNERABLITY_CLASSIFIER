from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .fragment import ExitPoint


@dataclass
class ControlFrame:
    """One entry in the break/continue target stack. Represents either a
    loop or a `switch`, since `break` can target either (whichever is
    innermost), while `continue` only ever targets a loop.
    """

    kind: str  # "loop" | "switch"
    label: Optional[str]
    break_targets: List[ExitPoint] = field(default_factory=list)
    # Only set for kind == "loop": where `continue` (and normal fall-off-
    # the-end of the loop body) should jump back to.
    continue_target: Optional[ExitPoint] = None


@dataclass
class TryFrame:
    """One entry in the active-try stack. `catch_entry_ids` are the entry
    node_ids of every catch/except handler attached to this `try`; any
    statement built while this frame is active gets an (approximate)
    `cfg_exception` edge to each of them - see module docstring in
    `builder.py` for the over-approximation this represents.
    """

    catch_entry_ids: List[int] = field(default_factory=list)


@dataclass
class BuildContext:
    """Per-function CFG construction state."""

    function_exit_id: int
    control_stack: List[ControlFrame] = field(default_factory=list)
    try_stack: List[TryFrame] = field(default_factory=list)
  
    pending_label: Optional[str] = None
    warnings: List[str] = field(default_factory=list)

    def take_pending_label(self) -> Optional[str]:
        label = self.pending_label
        self.pending_label = None
        return label

    def push_loop(self, continue_target: ExitPoint, label: Optional[str] = None) -> ControlFrame:
        frame = ControlFrame(kind="loop", label=label, continue_target=continue_target)
        self.control_stack.append(frame)
        return frame

    def push_switch(self, label: Optional[str] = None) -> ControlFrame:
        frame = ControlFrame(kind="switch", label=label)
        self.control_stack.append(frame)
        return frame

    def pop_control(self) -> ControlFrame:
        return self.control_stack.pop()

    def find_break_frame(self, label: Optional[str]) -> Optional[ControlFrame]:
        """`break` targets the innermost loop-or-switch, unless a label is
        given, in which case it targets whichever frame carries that label
        (Java only)."""
        if label is None:
            return self.control_stack[-1] if self.control_stack else None
        for frame in reversed(self.control_stack):
            if frame.label == label:
                return frame
        return None

    def find_continue_frame(self, label: Optional[str]) -> Optional[ControlFrame]:
        """`continue` only ever targets a loop - it skips over any
        intervening `switch` frame (correct C/Java semantics), even when
        unlabeled.
        """
        candidates = [f for f in self.control_stack if f.kind == "loop"]
        if label is None:
            return candidates[-1] if candidates else None
        for frame in reversed(candidates):
            if frame.label == label:
                return frame
        return None
