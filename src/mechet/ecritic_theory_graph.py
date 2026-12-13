"""E-Critic v2: Self-Evolving Mechanistic Theory Graph & Sandboxed Programmatic Verifier Engine.

Provides:
  1. Strict AST-validated Python/RDKit sandbox for executing agent-synthesized
     single-step (`verify_step`) and multi-step route (`verify_route`) verifiers.
  2. Theory Graph storage (`configs/ecritic_theory_graph_v1.json`) supporting
     parent/child Theory Splitting, applicability scope, falsifier provenance,
     and mtime-based zero-downtime hot reload.
  3. Step-level Tree-PRM credit assignment (mapping route-level failures to the
     exact culprit step index).
  4. Policy snapshot & Pareto auto-rollback helpers for safe closed-loop RL.
"""
from __future__ import annotations

import ast
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable

from rdkit import Chem
from rdkit.Chem import Descriptors

DEFAULT_THEORY_GRAPH_PATH = Path(
    "/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/configs/ecritic_theory_graph_v1.json"
)
DEFAULT_POLICY_PATH = Path(
    "/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/configs/reward_policy_v1.json"
)
DEFAULT_SNAPSHOT_DIR = Path(
    "/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/configs/policy_snapshots"
)

_SMARTS_CACHE: dict[str, Any] = {}
_GRAPH_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}

FORBIDDEN_AST_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.Delete,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.Raise,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
)

FORBIDDEN_CALL_NAMES = {
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "input",
    "breakpoint",
    "memoryview",
    "type",
}


def _cached_smarts(smarts: str):
    q = _SMARTS_CACHE.get(smarts)
    if q is None:
        q = Chem.MolFromSmarts(str(smarts or ""))
        _SMARTS_CACHE[smarts] = q
    return q


def _has_smarts(mol, smarts: str) -> bool:
    if mol is None:
        return False
    q = _cached_smarts(smarts)
    return bool(q is not None and mol.HasSubstructMatch(q))


def _count_smarts(mol, smarts: str) -> int:
    if mol is None:
        return 0
    q = _cached_smarts(smarts)
    return len(mol.GetSubstructMatches(q)) if q is not None else 0


def _heavy_atoms(mol) -> int:
    return int(mol.GetNumHeavyAtoms()) if mol is not None else 0


def _ring_count(mol) -> int:
    return int(mol.GetRingInfo().NumRings()) if mol is not None else 0


def _chiral_centers(mol) -> int:
    if mol is None:
        return 0
    return len(Chem.FindMolChiralCenters(mol, includeUnassigned=False))


def _mol_wt(mol) -> float:
    return float(Descriptors.MolWt(mol)) if mol is not None else 0.0


def _canonical_smiles(mol) -> str:
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) if mol is not None else ""


SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
}

SAFE_HELPERS: dict[str, Any] = {
    "math": math,
    "has_smarts": _has_smarts,
    "count_smarts": _count_smarts,
    "heavy_atoms": _heavy_atoms,
    "ring_count": _ring_count,
    "chiral_centers": _chiral_centers,
    "mol_wt": _mol_wt,
    "canonical_smiles": _canonical_smiles,
}


def validate_verifier_ast(code: str, expected_fn: str) -> tuple[bool, str]:
    """Static AST security check for agent-synthesized verifier code."""
    if not code or len(code) > 12000:
        return False, "code_empty_or_too_long"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc}"

    fn_names = []
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN_AST_NODES):
            return False, f"forbidden_ast:{type(node).__name__}"
        if isinstance(node, ast.Attribute) and str(node.attr).startswith("_"):
            return False, f"forbidden_dunder_attr:{node.attr}"
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_CALL_NAMES:
            return False, f"forbidden_name:{node.id}"
        if isinstance(node, ast.FunctionDef):
            fn_names.append(node.name)

    if expected_fn not in fn_names:
        return False, f"missing_expected_fn:{expected_fn}"
    return True, "ok"


def compile_sandboxed_verifier(code: str, scope: str = "step") -> tuple[Callable | None, str]:
    """Compile a sandboxed `verify_step` or `verify_route` function."""
    expected_fn = "verify_step" if scope == "step" else "verify_route"
    ok, reason = validate_verifier_ast(code, expected_fn)
    if not ok:
        return None, reason
    ns: dict[str, Any] = {"__builtins__": SAFE_BUILTINS}
    ns.update(SAFE_HELPERS)
    try:
        exec(compile(code, f"<ecritic_{expected_fn}>", "exec"), ns, ns)
    except Exception as exc:
        return None, f"compile_exec_error:{exc}"
    fn = ns.get(expected_fn)
    if not callable(fn):
        return None, "not_callable"
    return fn, "ok"


def load_theory_graph(graph_path: Path | str = DEFAULT_THEORY_GRAPH_PATH) -> list[dict[str, Any]]:
    """Load & hot-reload active Theory Graph nodes with compiled sandboxed verifiers."""
    p = Path(graph_path)
    key = str(p)
    if not p.exists():
        return []
    mtime = float(p.stat().st_mtime)
    cached = _GRAPH_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []
    compiled_nodes: list[dict[str, Any]] = []
    for node in raw.get("nodes") or []:
        if node.get("status", "active") != "active":
            continue
        scope = str(node.get("scope", "step"))
        code = str(node.get("code", ""))
        fn, reason = compile_sandboxed_verifier(code, scope=scope)
        if fn is None:
            continue
        rec = dict(node)
        rec["_fn"] = fn
        compiled_nodes.append(rec)
    _GRAPH_CACHE[key] = (mtime, compiled_nodes)
    return compiled_nodes


def eval_theory_graph_step(
    precursors: list[str],
    product: str,
    graph_path: Path | str = DEFAULT_THEORY_GRAPH_PATH,
) -> tuple[float, list[str], list[str]]:
    """Run all active step-level programmatic verifiers in the Theory Graph."""
    nodes = [n for n in load_theory_graph(graph_path) if n.get("scope", "step") == "step"]
    if not nodes:
        return 0.0, [], []
    prod_mol = Chem.MolFromSmiles(str(product or ""))
    if prod_mol is None:
        return 0.0, [], []
    prec_mols = [m for m in (Chem.MolFromSmiles(str(s or "")) for s in precursors) if m is not None]
    if not prec_mols:
        return 0.0, [], []

    total_pen = 0.0
    hits: list[str] = []
    rationales: list[str] = []
    for n in nodes:
        try:
            res = n["_fn"](prec_mols, prod_mol)
            if isinstance(res, tuple) and len(res) >= 2:
                pen = float(res[0])
                rat = str(res[1])
            else:
                pen = float(res)
                rat = str(n.get("axiom", ""))
            pen = max(0.0, min(0.45, pen))
            if pen > 0.0:
                total_pen += pen
                hits.append(str(n.get("id", "TG")))
                rationales.append(rat)
        except Exception:
            continue
    return min(0.55, total_pen), hits, rationales


def eval_theory_graph_route(
    reactions: list[dict[str, Any]],
    graph_path: Path | str = DEFAULT_THEORY_GRAPH_PATH,
) -> tuple[float, dict[int, float], list[str], list[str]]:
    """Run all active route-level programmatic verifiers, returning Tree-PRM step credits.

    Returns:
      (total_route_penalty, culprit_step_penalties_by_idx, triggered_ids, rationales)
    """
    nodes = [n for n in load_theory_graph(graph_path) if n.get("scope") == "route"]
    if not nodes or not reactions:
        return 0.0, {}, [], []

    parsed_steps = []
    for r in reactions:
        pm = Chem.MolFromSmiles(str(r.get("product") or ""))
        precs = [m for m in (Chem.MolFromSmiles(str(s or "")) for s in (r.get("precursors") or [])) if m is not None]
        if pm is not None and precs:
            parsed_steps.append((precs, pm))
    if not parsed_steps:
        return 0.0, {}, [], []

    total_pen = 0.0
    step_credits: dict[int, float] = {}
    hits: list[str] = []
    rationales: list[str] = []
    for n in nodes:
        try:
            res = n["_fn"](parsed_steps)
            if isinstance(res, tuple) and len(res) >= 3:
                pen, culprit_idx, rat = float(res[0]), int(res[1]), str(res[2])
            elif isinstance(res, tuple) and len(res) == 2:
                pen, culprit_idx, rat = float(res[0]), -1, str(res[1])
            else:
                pen, culprit_idx, rat = float(res), -1, str(n.get("axiom", ""))
            pen = max(0.0, min(0.45, pen))
            if pen > 0.0:
                total_pen += pen
                hits.append(str(n.get("id", "TG_ROUTE")))
                rationales.append(rat)
                if 0 <= culprit_idx < len(parsed_steps):
                    step_credits[culprit_idx] = step_credits.get(culprit_idx, 0.0) + pen
        except Exception:
            continue
    return min(0.60, total_pen), step_credits, hits, rationales


def compute_pareto_score(metrics_row: dict[str, Any]) -> float:
    """Composite Pareto health score for post-deploy RL causal rollback gating."""
    closed = float(metrics_row.get("closed_rate_pct", 0.0)) / 100.0
    jepa = float(metrics_row.get("mean_jepa_gate_closed", 0.0))
    macro = float(metrics_row.get("mean_macro_gate_closed", 0.0))
    chemo_pen = float(metrics_row.get("mean_chemo_pen_closed", 0.0))
    lls = float(metrics_row.get("mean_lls_closed", 4.0))
    concise = max(0.0, min(1.0, (5.0 - lls) / 3.0))
    return round(0.35 * closed + 0.25 * jepa + 0.20 * macro + 0.15 * max(0.0, 1.0 - chemo_pen) + 0.05 * concise, 4)


def snapshot_configs(
    tag: str,
    graph_path: Path = DEFAULT_THEORY_GRAPH_PATH,
    policy_path: Path = DEFAULT_POLICY_PATH,
    snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR,
) -> Path:
    """Save an atomic snapshot of Theory Graph + Reward Policy for causal rollback."""
    sdir = snapshot_dir / tag
    sdir.mkdir(parents=True, exist_ok=True)
    if graph_path.exists():
        shutil.copy2(graph_path, sdir / graph_path.name)
    if policy_path.exists():
        shutil.copy2(policy_path, sdir / policy_path.name)
    return sdir


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{int(time.time())}")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
