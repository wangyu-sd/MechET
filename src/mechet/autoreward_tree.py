#!/usr/bin/env python3
"""AutoReward-Tree v4: Multi-Scale Executable RL Reward Evolutionary Tree Runtime.

Supports three composable, AST-sandboxed, hot-reloaded reward program scopes:
  1. scope="step":     score_step(prec_mols, prod_mol) -> (delta, reason)
                       Supports BOTH mechanistic penalties (< 0) and constructive bonuses (> 0).
  2. scope="route":    score_route(route_rxns, root_mol, leaf_mols) -> (delta, reason)
                       Evaluates full multi-step synthesis DAGs (redox economy / no ping-pong,
                       protecting-group lifecycle economy, late-stage warhead introduction,
                       convergent strategic disconnection, etc.).
  3. scope="composer": Bounded dynamic combination weights for RL reward synthesis.

Every node tracks true evolutionary lineage:
  id, parent_id, generation, mutation_type, clade, scope, status (active/superseded/pruned),
  fitness, and provenance — with zero test-set or ChemCensor leakage.
"""
from __future__ import annotations

import ast
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_AUTOREWARD_TREE_PATH = ROOT_DIR / "configs" / "autoreward_tree_v4.json"

_CACHE_MTIME: float = -1.0
_CACHE_PATH: str = ""
_CACHE_COMPILED: dict[str, Any] = {"step": [], "route": [], "composer": {}}

# ---------------------------------------------------------------------------
# Safe Organic-Chemistry Helper Library Exposed to Sandboxed Reward Programs
# ---------------------------------------------------------------------------
_SMARTS_CACHE: dict[str, Any] = {}

_PG_SMARTS: dict[str, str] = {
    "TBS_Silyl": "[Si]([#6])([#6])[#6]",
    "Boc": "CC(C)(C)OC(=O)[NX3]",
    "Cbz": "O=C(OCc1ccccc1)[NX3]",
    "Fmoc": "O=C(OCC1c2ccccc2c2ccccc12)[NX3]",
    "THP": "O1CCCCC1O",
    "Acetal": "[CX4](O[#6])O[#6]",
}

_WARHEAD_SMARTS: dict[str, str] = {
    "Acrylamide": "[CX3]=[CX3]C(=O)[NX3]",
    "MichaelEnone": "[CX3]=[CX3]C(=O)[#6]",
    "Epoxide": "C1OC1",
    "Azide": "[N-]=[N+]=[NX2]",
    "Aldehyde": "[CX3H1](=O)[#6]",
    "AcylChloride": "C(=O)Cl",
    "Isocyanate": "N=C=O",
    "SulfonylFluoride": "S(=O)(=O)F",
}


def _get_smarts(smarts: str):
    if smarts not in _SMARTS_CACHE:
        _SMARTS_CACHE[smarts] = Chem.MolFromSmarts(smarts)
    return _SMARTS_CACHE[smarts]


def has_smarts(mol: Any, smarts: str) -> bool:
    if mol is None or not smarts:
        return False
    q = _get_smarts(smarts)
    return bool(q is not None and mol.HasSubstructMatch(q))


def count_smarts(mol: Any, smarts: str) -> int:
    if mol is None or not smarts:
        return 0
    q = _get_smarts(smarts)
    return len(mol.GetSubstructMatches(q)) if q is not None else 0


def heavy_atoms(mol: Any) -> int:
    return int(mol.GetNumHeavyAtoms()) if mol is not None else 0


def ring_count(mol: Any) -> int:
    return int(mol.GetRingInfo().NumRings()) if mol is not None else 0


def chiral_centers(mol: Any) -> int:
    if mol is None:
        return 0
    return len(Chem.FindMolChiralCenters(mol, includeUnassigned=False))


def mol_wt(mol: Any) -> float:
    return float(Descriptors.MolWt(mol)) if mol is not None else 0.0


def canonical_smiles(mol: Any) -> str:
    if mol is None:
        return ""
    try:
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return ""


def pg_tags(mol: Any) -> set[str]:
    """Return set of standard protecting-group family tags present in mol."""
    if mol is None:
        return set()
    return {name for name, sma in _PG_SMARTS.items() if has_smarts(mol, sma)}


def warhead_tags(mol: Any) -> set[str]:
    """Return set of reactive covalent-warhead / high-liability tags present in mol."""
    if mol is None:
        return set()
    return {name for name, sma in _WARHEAD_SMARTS.items() if has_smarts(mol, sma)}


def oxidation_proxy(mol: Any) -> float:
    """Normalized carbon oxidation-state proxy: (# C-heteroatom bonds - # C-H bonds) / max(1, #C)."""
    if mol is None:
        return 0.0
    c_atoms = 0
    ox_sum = 0.0
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 6:
            continue
        c_atoms += 1
        ox_sum -= float(atom.GetTotalNumHs())
        for b in atom.GetBonds():
            other = b.GetOtherAtom(atom)
            anum = other.GetAtomicNum()
            bo = float(b.GetBondTypeAsDouble())
            if anum in (7, 8, 9, 15, 16, 17, 35, 53):
                ox_sum += bo
            elif anum in (5, 14, 12, 3, 30, 50):  # B, Si, Mg, Li, Zn, Sn
                ox_sum -= bo
    return ox_sum / float(max(1, c_atoms))


def fsp3(mol: Any) -> float:
    if mol is None:
        return 0.0
    try:
        return float(rdMolDescriptors.CalcFractionCSP3(mol))
    except Exception:
        return 0.0


def parse_mol(smi: str):
    if not smi:
        return None
    try:
        return Chem.MolFromSmiles(str(smi))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Strict AST Sandbox Compiler
# ---------------------------------------------------------------------------
_ALLOWED_BUILTINS: dict[str, Any] = {
    "len": len,
    "sum": sum,
    "min": min,
    "max": max,
    "abs": abs,
    "any": any,
    "all": all,
    "set": set,
    "list": list,
    "dict": dict,
    "tuple": tuple,
    "range": range,
    "enumerate": enumerate,
    "zip": zip,
    "sorted": sorted,
    "int": int,
    "float": float,
    "bool": bool,
    "str": str,
    "round": round,
}

_FORBIDDEN_AST_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.Raise,
    ast.Delete,
    ast.ClassDef,
    ast.AsyncFunctionDef,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
)

_FORBIDDEN_NAMES = {
    "__import__",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "type",
    "object",
    "os",
    "sys",
    "subprocess",
    "pathlib",
    "shutil",
    "socket",
}


def validate_reward_code(code: str, expected_fn: str) -> tuple[bool, str]:
    """AST-validate a generated reward program before compilation."""
    if not code or len(code) > 14000:
        return False, "code_empty_or_too_long"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc}"

    has_expected_fn = False
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_AST_NODES):
            return False, f"forbidden_ast:{type(node).__name__}"
        if isinstance(node, ast.FunctionDef) and node.name == expected_fn:
            has_expected_fn = True
        if isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            return False, f"forbidden_name:{node.id}"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, f"forbidden_attr:{node.attr}"
    if not has_expected_fn:
        return False, f"missing_fn:{expected_fn}"
    return True, "ok"


def compile_reward_node(code: str, scope: str) -> tuple[Callable | None, str]:
    """Compile a sandboxed reward function for scope='step' or scope='route'."""
    expected_fn = "score_route" if scope == "route" else "score_step"
    ok, reason = validate_reward_code(code, expected_fn)
    if not ok:
        # Backward compatibility: allow verify_step for step nodes
        if scope == "step":
            ok2, reason2 = validate_reward_code(code, "verify_step")
            if ok2:
                expected_fn = "verify_step"
            else:
                return None, reason
        else:
            return None, reason

    safe_globals: dict[str, Any] = {
        "__builtins__": _ALLOWED_BUILTINS,
        "math": math,
        "has_smarts": has_smarts,
        "count_smarts": count_smarts,
        "heavy_atoms": heavy_atoms,
        "ring_count": ring_count,
        "chiral_centers": chiral_centers,
        "mol_wt": mol_wt,
        "canonical_smiles": canonical_smiles,
        "pg_tags": pg_tags,
        "warhead_tags": warhead_tags,
        "oxidation_proxy": oxidation_proxy,
        "fsp3": fsp3,
        "parse_mol": parse_mol,
    }
    local_ns: dict[str, Any] = {}
    try:
        exec(compile(code, "<autoreward_tree_v4>", "exec"), safe_globals, local_ns)
    except Exception as exc:
        return None, f"exec_error:{exc}"

    fn = local_ns.get(expected_fn)
    if not callable(fn):
        return None, f"not_callable:{expected_fn}"
    if expected_fn == "verify_step":
        # Adapt legacy verify_step(precs, prod) -> (penalty>=0, reason) into signed delta <= 0
        def _wrapped(precs, prod, _fn=fn):
            res = _fn(precs, prod)
            if isinstance(res, tuple) and len(res) >= 2:
                return (-abs(float(res[0])), str(res[1]))
            return (-abs(float(res)), "")
        return _wrapped, "ok"
    return fn, "ok"


# ---------------------------------------------------------------------------
# Hot-Reload Runtime for AutoReward-Tree v4
# ---------------------------------------------------------------------------
def load_autoreward_tree(tree_path: Path | None = None) -> dict[str, Any]:
    """Load & compile all active step/route nodes + composer weights with mtime hot-reload."""
    global _CACHE_MTIME, _CACHE_PATH, _CACHE_COMPILED
    p = Path(tree_path) if tree_path is not None else DEFAULT_AUTOREWARD_TREE_PATH
    p_str = str(p)
    if not p.exists():
        return {"step": [], "route": [], "composer": {}}
    try:
        mt = os.path.getmtime(p)
    except OSError:
        return {"step": [], "route": [], "composer": {}}

    if p_str == _CACHE_PATH and mt == _CACHE_MTIME:
        return _CACHE_COMPILED

    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return _CACHE_COMPILED if p_str == _CACHE_PATH else {"step": [], "route": [], "composer": {}}

    step_nodes: list[dict[str, Any]] = []
    route_nodes: list[dict[str, Any]] = []
    for node in doc.get("nodes") or []:
        if str(node.get("status", "active")) != "active":
            continue
        scope = str(node.get("scope", "step"))
        if scope not in ("step", "route"):
            continue
        fn, err = compile_reward_node(str(node.get("code") or ""), scope)
        if fn is None:
            continue
        rec = {
            "id": str(node.get("id") or "AR_UNKNOWN"),
            "clade": str(node.get("clade") or "general"),
            "weight": float(node.get("weight", 1.0)),
            "fn": fn,
        }
        if scope == "route":
            route_nodes.append(rec)
        else:
            step_nodes.append(rec)

    compiled = {
        "step": step_nodes,
        "route": route_nodes,
        "route_map": {n["id"]: n for n in route_nodes},
        "reward_ast": doc.get("reward_ast"),
        "composer": dict(doc.get("composer") or {}),
    }
    _CACHE_PATH = p_str
    _CACHE_MTIME = mt
    _CACHE_COMPILED = compiled
    return compiled


def eval_autoreward_step(
    precursors: list[str],
    product: str,
    tree_path: Path | None = None,
) -> tuple[float, float, list[str]]:
    """Evaluate all active step-level AutoReward-Tree nodes.

    Returns:
      (total_bonus >= 0, total_penalty >= 0, triggered_ids)
    """
    compiled = load_autoreward_tree(tree_path)
    nodes = compiled.get("step") or []
    if not nodes:
        return 0.0, 0.0, []
    prod_mol = parse_mol(product)
    if prod_mol is None:
        return 0.0, 0.0, []
    prec_mols = [m for m in (parse_mol(s) for s in precursors) if m is not None]
    if not prec_mols:
        return 0.0, 0.0, []

    bonus = 0.0
    penalty = 0.0
    hits: list[str] = []
    for n in nodes:
        try:
            res = n["fn"](prec_mols, prod_mol)
            if isinstance(res, tuple) and len(res) >= 1:
                delta = float(res[0])
            else:
                delta = float(res)
            delta = max(-0.45, min(0.18, delta)) * float(n.get("weight", 1.0))
            if delta > 1e-6:
                bonus += delta
                hits.append(f"+{n['id']}")
            elif delta < -1e-6:
                penalty += abs(delta)
                hits.append(f"-{n['id']}")
        except Exception:
            continue
    return min(0.22, bonus), min(0.55, penalty), hits


# ---------------------------------------------------------------------------
# Compositional Reward AST Evaluator (GATE / IF_REGIME / MIN / SOFTMIN / SUM)
# ---------------------------------------------------------------------------
def _check_regime(regime: str, root_mol: Any) -> bool:
    r = str(regime or "").lower()
    if r == "has_warhead":
        return bool(warhead_tags(root_mol))
    if r == "polycyclic_ge4":
        return ring_count(root_mol) >= 4
    if r == "high_fsp3":
        return fsp3(root_mol) >= 0.45
    if r == "chiral_ge2":
        return chiral_centers(root_mol) >= 2
    if r == "large_mw":
        return mol_wt(root_mol) >= 420.0
    return False


def _cmp(val: float, op: str, thresh: float) -> bool:
    if op == ">=":
        return val >= thresh
    if op == ">":
        return val > thresh
    if op == "<=":
        return val <= thresh
    if op == "<":
        return val < thresh
    return val >= thresh


def eval_reward_ast(
    ast_node: dict[str, Any],
    route_map: dict[str, dict[str, Any]],
    parsed_rxns: list[dict[str, Any]],
    root_mol: Any,
    leaf_mols: list[Any],
    leaf_cache: dict[str, float],
    trace: list[str],
    depth: int = 0,
) -> float:
    """Recursively evaluate a Compositional Reward AST node with memoized leaf programs."""
    if not isinstance(ast_node, dict) or depth > 12:
        return 0.0
    op = str(ast_node.get("op") or "").upper()

    if op == "CONST":
        return float(ast_node.get("value", 0.0))

    if op == "LEAF":
        nid = str(ast_node.get("node_id") or "")
        if nid not in leaf_cache:
            rec = route_map.get(nid)
            val = 0.0
            if rec is not None:
                try:
                    res = rec["fn"](parsed_rxns, root_mol, leaf_mols)
                    val = float(res[0]) if isinstance(res, tuple) and len(res) >= 1 else float(res)
                    val = max(-0.25, min(0.18, val)) * float(rec.get("weight", 1.0))
                except Exception:
                    val = 0.0
            leaf_cache[nid] = val
            if abs(val) > 1e-6:
                trace.append(f"LEAF:{nid}={val:+.3f}")
        return leaf_cache[nid]

    if op == "CLAMP":
        lo = float(ast_node.get("lo", -0.30))
        hi = float(ast_node.get("hi", 0.25))
        v = eval_reward_ast(ast_node.get("child") or {}, route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1)
        return max(lo, min(hi, v))

    if op == "WEIGHTED_SUM":
        total = 0.0
        for item in ast_node.get("children") or []:
            if isinstance(item, dict) and "ast" in item:
                w = float(item.get("weight", 1.0))
                v = eval_reward_ast(item["ast"], route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1)
                total += w * v
            elif isinstance(item, dict):
                total += eval_reward_ast(item, route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1)
        return total

    if op in ("MIN", "MAX"):
        vals = [
            eval_reward_ast(ch, route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1)
            for ch in (ast_node.get("children") or [])
        ]
        if not vals:
            return 0.0
        return min(vals) if op == "MIN" else max(vals)

    if op == "SOFTMIN":
        beta = max(0.5, float(ast_node.get("beta", 6.0)))
        vals = [
            eval_reward_ast(ch, route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1)
            for ch in (ast_node.get("children") or [])
        ]
        if not vals:
            return 0.0
        m = min(vals)
        denom = sum(math.exp(-beta * (v - m)) for v in vals)
        return sum(v * math.exp(-beta * (v - m)) for v in vals) / max(1e-12, denom)

    if op == "GATE":
        cond = ast_node.get("cond") or {}
        c_val = eval_reward_ast({"op": "LEAF", "node_id": str(cond.get("node_id") or "")}, route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1)
        passed = _cmp(c_val, str(cond.get("op", ">=")), float(cond.get("thresh", -0.02)))
        if passed:
            trace.append(f"GATE_PASS:{cond.get('node_id')}")
            return eval_reward_ast(ast_node.get("then") or {"op": "CONST", "value": 0.0}, route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1)
        trace.append(f"GATE_BLOCK:{cond.get('node_id')}")
        return eval_reward_ast(ast_node.get("else") or {"op": "CONST", "value": 0.0}, route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1)

    if op == "IF_REGIME":
        reg = str(ast_node.get("regime") or "")
        if _check_regime(reg, root_mol):
            trace.append(f"REGIME:{reg}=T")
            return eval_reward_ast(ast_node.get("then") or {"op": "CONST", "value": 0.0}, route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1)
        trace.append(f"REGIME:{reg}=F")
        return eval_reward_ast(ast_node.get("else") or {"op": "CONST", "value": 0.0}, route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1)

    return 0.0


def eval_autoreward_route(
    rxns: list[dict[str, Any]],
    root_smi: str,
    leaf_smis: list[str],
    tree_path: Path | None = None,
) -> tuple[float, list[str]]:
    """Evaluate the Compositional Reward AST (if defined) or fallback to active route nodes."""
    compiled = load_autoreward_tree(tree_path)
    nodes = compiled.get("route") or []
    reward_ast = compiled.get("reward_ast")
    if (not nodes and not reward_ast) or not rxns:
        return 0.0, []
    root_mol = parse_mol(root_smi)
    if root_mol is None:
        return 0.0, []
    leaf_mols = [m for m in (parse_mol(s) for s in leaf_smis) if m is not None]

    parsed_rxns: list[dict[str, Any]] = []
    for r in rxns:
        pm = parse_mol(str(r.get("product") or ""))
        psmis = [str(s) for s in (r.get("precursors") or []) if s]
        pms = [m for m in (parse_mol(s) for s in psmis) if m is not None]
        if pm is not None and pms:
            parsed_rxns.append({
                "product_mol": pm,
                "precursor_mols": pms,
                "product_smi": str(r.get("product") or ""),
                "precursor_smis": psmis,
            })
    if not parsed_rxns:
        return 0.0, []

    if isinstance(reward_ast, dict) and reward_ast.get("op"):
        leaf_cache: dict[str, float] = {}
        trace: list[str] = []
        val = eval_reward_ast(reward_ast, compiled.get("route_map") or {}, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace)
        return max(-0.30, min(0.25, float(val))), trace

    net_delta = 0.0
    hits: list[str] = []
    for n in nodes:
        try:
            res = n["fn"](parsed_rxns, root_mol, leaf_mols)
            if isinstance(res, tuple) and len(res) >= 1:
                delta = float(res[0])
            else:
                delta = float(res)
            delta = max(-0.25, min(0.18, delta)) * float(n.get("weight", 1.0))
            if abs(delta) > 1e-6:
                net_delta += delta
                hits.append(f"{'+' if delta > 0 else '-'}{n['id']}:{delta:+.3f}")
        except Exception:
            continue
    return max(-0.30, min(0.25, net_delta)), hits
