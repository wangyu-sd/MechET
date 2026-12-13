#!/usr/bin/env python3
"""Unified AST Sandbox & Shared RDKit Organic-Chemistry Primitives."""
from __future__ import annotations

import ast
import json
import math
import multiprocessing
import os
from pathlib import Path
from typing import Any, Callable

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

_SMARTS_CACHE: dict[str, Any] = {}

PG_SMARTS: dict[str, str] = {
    "TBS_Silyl": "[Si]([#6])([#6])[#6]",
    "Boc": "CC(C)(C)OC(=O)[NX3]",
    "Cbz": "O=C(OCc1ccccc1)[NX3]",
    "Fmoc": "O=C(OCC1c2ccccc2c2ccccc12)[NX3]",
    "THP": "O1CCCCC1O",
    "Acetal": "[CX4](O[#6])O[#6]",
}

WARHEAD_SMARTS: dict[str, str] = {
    "Acrylamide": "[CX3]=[CX3]C(=O)[NX3]",
    "MichaelEnone": "[CX3]=[CX3]C(=O)[#6]",
    "Epoxide": "C1OC1",
    "Azide": "[N-]=[N+]=[NX2]",
    "Aldehyde": "[CX3H1](=O)[#6]",
    "AcylChloride": "C(=O)Cl",
    "Isocyanate": "N=C=O",
    "SulfonylFluoride": "S(=O)(=O)F",
}


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _get_smarts(smarts: str):
    if smarts not in _SMARTS_CACHE:
        _SMARTS_CACHE[smarts] = Chem.MolFromSmarts(smarts)
    return _SMARTS_CACHE[smarts]


def parse_mol(smi: str):
    if not smi:
        return None
    try:
        return Chem.MolFromSmiles(str(smi))
    except Exception:
        return None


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
    if mol is None:
        return set()
    return {name for name, sma in PG_SMARTS.items() if has_smarts(mol, sma)}


def warhead_tags(mol: Any) -> set[str]:
    if mol is None:
        return set()
    return {name for name, sma in WARHEAD_SMARTS.items() if has_smarts(mol, sma)}


def oxidation_proxy(mol: Any) -> float:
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
            anum = b.GetOtherAtom(atom).GetAtomicNum()
            bo = float(b.GetBondTypeAsDouble())
            if anum in (7, 8, 9, 15, 16, 17, 35, 53):
                ox_sum += bo
            elif anum in (5, 14, 12, 3, 30, 50):
                ox_sum -= bo
    return ox_sum / float(max(1, c_atoms))


def fsp3(mol: Any) -> float:
    if mol is None:
        return 0.0
    try:
        return float(rdMolDescriptors.CalcFractionCSP3(mol))
    except Exception:
        return 0.0


_ALLOWED_BUILTINS: dict[str, Any] = {
    "len": len, "sum": sum, "min": min, "max": max, "abs": abs, "any": any, "all": all,
    "set": set, "list": list, "dict": dict, "tuple": tuple, "range": range,
    "enumerate": enumerate, "zip": zip, "sorted": sorted, "int": int, "float": float,
    "bool": bool, "str": str, "round": round,
}

_FORBIDDEN_AST = (
    ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith,
    ast.Try, ast.Raise, ast.Delete, ast.ClassDef, ast.AsyncFunctionDef, ast.Await,
    ast.Yield, ast.YieldFrom,
)

_FORBIDDEN_NAMES = {
    "__import__", "eval", "exec", "compile", "open", "input", "getattr", "setattr",
    "delattr", "globals", "locals", "vars", "dir", "type", "object", "os", "sys",
    "subprocess", "pathlib", "shutil", "socket",
}


def validate_code(code: str, expected_fn: str) -> tuple[bool, str]:
    if not code or len(code) > 14000:
        return False, "code_empty_or_too_long"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc}"
    has_fn = False
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_AST):
            return False, f"forbidden_ast:{type(node).__name__}"
        if isinstance(node, ast.FunctionDef) and node.name == expected_fn:
            has_fn = True
        if isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            return False, f"forbidden_name:{node.id}"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, f"forbidden_attr:{node.attr}"
    return (True, "ok") if has_fn else (False, f"missing_fn:{expected_fn}")


def compile_sandboxed(code: str, scope: str) -> tuple[Callable | None, str]:
    """Compile a sandboxed Python/RDKit verifier or reward leaf for scope='step' or 'route'."""
    expected = "score_route" if scope == "route" else "score_step"
    ok, reason = validate_code(code, expected)
    if not ok and scope == "step":
        ok2, _ = validate_code(code, "verify_step")
        if ok2:
            expected = "verify_step"
            ok = True
    if not ok:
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
    ns: dict[str, Any] = {}
    try:
        exec(compile(code, "<coevolution_sandbox>", "exec"), safe_globals, ns)
    except Exception as exc:
        return None, f"exec_error:{exc}"
    fn = ns.get(expected)
    if not callable(fn):
        return None, f"not_callable:{expected}"
    if expected == "verify_step":
        def _adapt(precs, prod, _fn=fn):
            res = _fn(precs, prod)
            val = float(res[0]) if isinstance(res, tuple) and len(res) >= 1 else float(res)
            msg = str(res[1]) if isinstance(res, tuple) and len(res) >= 2 else ""
            return (-abs(val), msg)
        return _adapt, "ok"
    return fn, "ok"


def apply_code_diff(parent_code: str, diffs: list[dict[str, Any]]) -> tuple[str | None, str]:
    """Surgical SEARCH/REPLACE code patching (OpenEvolve / DGM style)."""
    if not parent_code or not diffs:
        return None, "empty_parent_or_diffs"
    out = str(parent_code)
    applied = 0
    for d in diffs:
        if not isinstance(d, dict):
            continue
        s = str(d.get("search") or "")
        r = str(d.get("replace") or "")
        if not s or s not in out:
            return None, f"search_not_found:{s[:40]}"
        out = out.replace(s, r, 1)
        applied += 1
    return (out, "ok") if applied > 0 else (None, "no_diff_applied")


def _subprocess_smoke_worker(code: str, scope: str, q: multiprocessing.Queue) -> None:
    try:
        fn, err = compile_sandboxed(code, scope)
        if fn is None:
            q.put((False, f"compile:{err}"))
            return
        if scope == "route":
            rmol = parse_mol("Cc1ccc(C(=O)Nc2ccc(-c3ccccc3)cc2)cc1")
            lmols = [parse_mol("Cc1ccc(C(=O)O)cc1"), parse_mol("Nc1ccc(Br)cc1"), parse_mol("OB(O)c1ccccc1")]
            prxns = [{"product_mol": rmol, "precursor_mols": lmols[:2], "product_smi": "Cc1ccc(C(=O)Nc2ccc(-c3ccccc3)cc2)cc1", "precursor_smis": ["Cc1ccc(C(=O)O)cc1", "Nc1ccc(Br)cc1"]}]
            res = fn(prxns, rmol, lmols)
        else:
            pms = [parse_mol("Cc1ccc(C(=O)O)cc1"), parse_mol("Nc1ccc(Br)cc1")]
            pm = parse_mol("Cc1ccc(C(=O)Nc2ccc(Br)cc2)cc1")
            res = fn(pms, pm)
        v = float(res[0]) if isinstance(res, tuple) else float(res)
        if not math.isfinite(v):
            q.put((False, "non_finite_return"))
            return
        q.put((True, "ok"))
    except Exception as exc:
        q.put((False, f"runtime_error:{exc}"))


def verify_code_in_subprocess(code: str, scope: str, timeout_sec: float = 3.0) -> tuple[bool, str]:
    """Process-isolated hard-timeout execution guard (kills infinite loops / catastrophic SMARTS)."""
    ctx = multiprocessing.get_context("fork")
    q: multiprocessing.Queue = ctx.Queue()
    p = ctx.Process(target=_subprocess_smoke_worker, args=(code, scope, q), daemon=True)
    p.start()
    p.join(timeout=float(timeout_sec))
    if p.is_alive():
        p.kill()
        p.join(timeout=1.0)
        return False, f"timeout_killed_after_{timeout_sec}s"
    if not q.empty():
        return q.get_nowait()
    return False, f"subprocess_exit_{p.exitcode}"
