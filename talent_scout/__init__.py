"""Talent Market Scout Agent: hiring request -> evidence-backed market brief."""

from .graph import build_graph
from .runner import run_scout

__all__ = ["build_graph", "run_scout"]
