"""Unified Co-Evolution Architecture for Retro-E-Plan.

Modules:
  - sandbox.py    : Strict AST sandbox + shared RDKit organic-chemistry primitives.
  - reward_ast.py : Unified Compositional Reward AST + Step Critic + Policy hot-reload runtime.
  - gates.py      : Two-Stage Scientific Verification Gates (Stratified -> Full MECH-USPTO-31K & Route Audits).
  - agent.py      : Single transactional Co-Evolution Agent daemon (Step Critics + Reward AST + Search/Reward Policy).
"""
from .reward_ast import (
    DEFAULT_STATE_PATH,
    eval_coevolution_route,
    eval_coevolution_step,
    load_coevolution_state,
)

__all__ = [
    "DEFAULT_STATE_PATH",
    "eval_coevolution_route",
    "eval_coevolution_step",
    "load_coevolution_state",
]
