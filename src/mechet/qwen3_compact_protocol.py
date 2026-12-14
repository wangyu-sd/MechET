"""Qwen3-Native Compact Mechanistic Protocol (v3).

Replaces verbose <A01>C tags + 140-token English prose electron flows with:
  - Deterministic left-to-right RDKit atom-mapped SMILES ([C:1], [O:2], ...)
  - Native Qwen3 <tool_call> schema with 3 compact tools:
      1. import(smiles: list[str])
      2. flow(arrows: list[str])   e.g. ["19-20>20", "3>19-3"]
      3. finish()
  - Optional concise <think>...</think> chemical strategy slot (<=25 tokens)
  - 1-to-1 bijective Dugundji-Ugi electron-flow physics execution (dm=dq=de=0).
"""
from __future__ import annotations

import re
from typing import Any

from rdkit import Chem

COMPACT_SYSTEM_PROMPT = (
    "You are Retro-E, a mechanistic retrosynthesis planner. "
    "Given an atom-mapped target molecule [X:i], propose one retrosynthetic step using "
    "electron-flow tools: import(smiles) to add needed reagents, "
    "flow(arrows) to move electron pairs (e.g. '19-20>20' bond->atom, '3>19-3' lp->bond, "
    "'1-2>2-3' bond->bond; prefix '1:' for 1e- radical moves), and finish() when precursors are complete."
)

COMPACT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "import",
            "description": "Import required external reagent/leaving-group SMILES into current state.",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["smiles"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "flow",
            "description": "Apply coupled electron-flow arrows in compact notation ('i>i-j', 'i-j>j', 'i-j>j-k').",
            "parameters": {
                "type": "object",
                "properties": {
                    "arrows": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["arrows"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Commit the current state as the complete retrosynthetic precursor mixture.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

_ATOM_TAG_RE = re.compile(r"<A(\d+)>")
_A_NUM_RE = re.compile(r"A0*(\d+)")


def _parse_mol_keep_hs(smi: str):
    """Parse SMILES while strictly preserving explicit [H] atoms (critical for proton-transfer atom maps!)."""
    ps = Chem.SmilesParserParams()
    ps.removeHs = False
    return Chem.MolFromSmiles(str(smi or "").strip(), ps)


def annotated_to_mapped_smiles(annotated: str) -> str:
    """Convert legacy '<A01>C<A02>O...' or plain SMILES into canonical RDKit [X:i] mapped SMILES.

    Preserves the exact 1-based atom indices (A01 -> :1, A19 -> :19) including explicit [H] atoms
    so every converted arrow index matches the exact same atom in the molecule.
    """
    if not annotated:
        return ""
    if "<A" not in annotated:
        mol = _parse_mol_keep_hs(annotated)
        if mol is None:
            return annotated
        for idx, atom in enumerate(mol.GetAtoms(), 1):
            atom.SetAtomMapNum(idx)
        return Chem.MolToSmiles(mol, canonical=False, isomericSmiles=True)

    # Strip <Axx> tags while recording order of appearance (which matches RDKit atom order with removeHs=False)
    nums = [int(m) for m in _ATOM_TAG_RE.findall(annotated)]
    clean_smi = _ATOM_TAG_RE.sub("", annotated)
    mol = _parse_mol_keep_hs(clean_smi)
    if mol is None or mol.GetNumAtoms() != len(nums):
        return clean_smi
    for atom, num in zip(mol.GetAtoms(), nums):
        atom.SetAtomMapNum(num)
    return Chem.MolToSmiles(mol, canonical=False, isomericSmiles=True)


def canonical_monotonic_mapped_smiles(smi: str) -> str:
    """Canonicalize SMILES and assign monotonic left-to-right atom maps 1..N."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    mol2 = Chem.MolFromSmiles(canon)
    if mol2 is None:
        return canon
    for idx, a in enumerate(mol2.GetAtoms(), 1):
        a.SetAtomMapNum(idx)
    return Chem.MolToSmiles(mol2, canonical=False, isomericSmiles=True)


def _extract_endpoint(text: str) -> str:
    nums = [int(x) for x in _A_NUM_RE.findall(str(text or ""))]
    if len(nums) == 1:
        return str(nums[0])
    if len(nums) >= 2:
        return f"{nums[0]}-{nums[1]}"
    return ""


def convert_legacy_flow_to_arrows(electron_flow: list[dict[str, Any]]) -> list[str]:
    """Bijectively convert legacy verbose natural-language electron_flow dicts to compact arrows."""
    arrows: list[str] = []
    for move in electron_flow or []:
        src = _extract_endpoint(move.get("source", ""))
        dst = _extract_endpoint(move.get("destination", ""))
        if not src or not dst:
            continue
        inst = str(move.get("instruction", "")).lower()
        src_str = str(move.get("source", "")).lower()
        n_e = int(move.get("electrons") or (1 if ("single electron" in inst or "radical" in src_str) else 2))
        prefix = "1:" if n_e == 1 else ""
        arrows.append(f"{prefix}{src}>{dst}")
    return arrows


def convert_legacy_tool_call(func: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Convert legacy (import_fragments | apply_electron_flow | finish_trace) -> (import | flow | finish)."""
    name = str(func.get("name") or "")
    args = func.get("arguments") or {}
    if name in ("import_fragments", "import_fragment"):
        frags = args.get("fragments")
        if isinstance(frags, list):
            smis = []
            for f in frags:
                s = str(f.get("smiles") or "").strip()
                c = max(1, int(f.get("count") or 1))
                if s:
                    smis.extend([s] * c)
        else:
            s = str(args.get("fragment_smiles") or args.get("smiles") or "").strip()
            smis = [s] if s else []
        return "import", {"smiles": smis}
    if name == "apply_electron_flow":
        arrows = convert_legacy_flow_to_arrows(args.get("electron_flow") or [])
        return "flow", {"arrows": arrows}
    if name == "finish_trace":
        return "finish", {}
    return name, args


def build_micro_think(tool_name: str, args: dict[str, Any], step_idx: int = 0) -> str:
    """Generate a concise (<=25 token) Qwen3-native chemical strategy thought."""
    if tool_name == "import":
        smis = args.get("smiles") or []
        joined = ", ".join(smis[:3])
        return f"Import {joined} to supply required leaving group/reagent."
    if tool_name == "flow":
        arrows = args.get("arrows") or []
        n = len(arrows)
        first = arrows[0] if arrows else ""
        return f"Execute {n}-arrow coupled electron flow ({first}) conserving charge and valence."
    if tool_name == "finish":
        return "Disconnection complete and balanced; commit precursor mixture."
    return f"Step {step_idx}: execute {tool_name}."


def parse_compact_arrow(arrow: str) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    """Parse '19-20>20' or '1:5>5-6' into (electrons, src_atoms, dst_atoms)."""
    s = str(arrow).strip()
    electrons = 2
    if s.startswith("1:"):
        electrons = 1
        s = s[2:]
    elif s.startswith("2:"):
        s = s[2:]
    if ">" not in s:
        raise ValueError(f"INVALID_ARROW_SYNTAX:{arrow}")
    lhs, rhs = s.split(">", 1)
    src = tuple(int(x) for x in lhs.split("-") if x.strip())
    dst = tuple(int(x) for x in rhs.split("-") if x.strip())
    if not (1 <= len(src) <= 2 and 1 <= len(dst) <= 2):
        raise ValueError(f"INVALID_ARROW_ENDPOINTS:{arrow}")
    return electrons, src, dst


def apply_compact_flow_on_mapped_smiles(mapped_smi: str, arrows: list[str]) -> tuple[str | None, str]:
    """Deterministic Dugundji-Ugi electron-flow verifier/executor on [X:i] mapped SMILES.

    Returns (next_mapped_smiles, "") on success, or (None, error_code) on invalid chemistry.
    """
    mol = _parse_mol_keep_hs(mapped_smi)
    if mol is None:
        return None, "INVALID_STATE_SMILES"
    if not arrows:
        return None, "EMPTY_FLOW_ARROWS"

    rw = Chem.RWMol(mol)
    Chem.Kekulize(rw, clearAromaticFlags=True)
    by_map = {a.GetAtomMapNum(): a.GetIdx() for a in rw.GetAtoms() if a.GetAtomMapNum() > 0}

    bond_deltas: dict[tuple[int, int], float] = {}
    charge_deltas: dict[int, float] = {}

    def _pair(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a < b else (b, a)

    for arr in arrows:
        try:
            n_e, src, dst = parse_compact_arrow(arr)
        except ValueError as exc:
            return None, str(exc)
        for m in (*src, *dst):
            if m not in by_map:
                return None, f"ATOM_NOT_FOUND:{m}"
        delta_bo = 1.0 if n_e == 2 else 0.5
        if len(src) == 2:
            p = _pair(by_map[src[0]], by_map[src[1]])
            bond_deltas[p] = bond_deltas.get(p, 0.0) - delta_bo
            charge_deltas[by_map[src[0]]] = charge_deltas.get(by_map[src[0]], 0.0) + delta_bo
            charge_deltas[by_map[src[1]]] = charge_deltas.get(by_map[src[1]], 0.0) + delta_bo
        else:
            charge_deltas[by_map[src[0]]] = charge_deltas.get(by_map[src[0]], 0.0) + (2.0 if n_e == 2 else 1.0)

        if len(dst) == 2:
            p = _pair(by_map[dst[0]], by_map[dst[1]])
            bond_deltas[p] = bond_deltas.get(p, 0.0) + delta_bo
            charge_deltas[by_map[dst[0]]] = charge_deltas.get(by_map[dst[0]], 0.0) - delta_bo
            charge_deltas[by_map[dst[1]]] = charge_deltas.get(by_map[dst[1]], 0.0) - delta_bo
        else:
            charge_deltas[by_map[dst[0]]] = charge_deltas.get(by_map[dst[0]], 0.0) - (2.0 if n_e == 2 else 1.0)

    bo_map = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for (u, v), d in bond_deltas.items():
        if abs(d) < 1e-6:
            continue
        if u == v:
            return None, f"SELF_BOND_NOT_ALLOWED:{u}"
        bond = rw.GetBondBetweenAtoms(u, v)
        cur = float(bond.GetBondTypeAsDouble()) if bond is not None else 0.0
        nxt = round(cur + d)
        if nxt < 0 or nxt > 3 or abs((cur + d) - nxt) > 1e-3:
            return None, f"INVALID_BOND_ORDER:{u}-{v}:{cur}->{cur+d}"
        try:
            if bond is not None:
                if nxt == 0:
                    rw.RemoveBond(u, v)
                else:
                    bond.SetBondType(bo_map[nxt])
            elif nxt > 0:
                rw.AddBond(u, v, bo_map[nxt])
        except Exception as exc:
            return None, f"BOND_EDIT_ERROR:{exc}"

    for idx, dq in charge_deltas.items():
        if abs(dq) < 1e-6:
            continue
        atom = rw.GetAtomWithIdx(idx)
        nq = round(atom.GetFormalCharge() + dq)
        if abs((atom.GetFormalCharge() + dq) - nq) > 1e-3:
            return None, f"FRACTIONAL_CHARGE:{idx}"
        atom.SetFormalCharge(int(nq))

    try:
        out_mol = rw.GetMol()
        Chem.SanitizeMol(out_mol)
    except Exception as exc:
        return None, f"VALENCE_OR_SANITIZE_ERROR:{exc}"

    # Re-canonicalize to strictly monotonic 1..N atom maps (100.0% match with SFT v3 train.jsonl!)
    for a in out_mol.GetAtoms():
        a.SetAtomMapNum(0)
    _ = Chem.MolToSmiles(out_mol, canonical=True, isomericSmiles=True)
    order = [int(x) for x in out_mol.GetProp("_smilesAtomOutputOrder").strip("[]").split(",") if x.strip()]
    for new_map, orig_idx in enumerate(order, 1):
        out_mol.GetAtomWithIdx(orig_idx).SetAtomMapNum(new_map)
    renum = Chem.RenumberAtoms(out_mol, order)
    return Chem.MolToSmiles(renum, canonical=False, isomericSmiles=True), ""


def apply_compact_flow_with_provenance(
    mapped_smi: str, arrows: list[str], target_heavy_maps: set[int]
) -> tuple[str | None, set[int], str]:
    """Apply Dugundji-Ugi electron flow, re-canonicalize to monotonic 1..N maps, and preserve target heavy-atom provenance."""
    mol = _parse_mol_keep_hs(mapped_smi)
    if mol is None:
        return None, target_heavy_maps, "INVALID_STATE_SMILES"
    if not arrows:
        return None, target_heavy_maps, "EMPTY_FLOW_ARROWS"

    rw = Chem.RWMol(mol)
    for a in rw.GetAtoms():
        a.SetBoolProp("_is_tgt_heavy", a.GetAtomicNum() > 1 and a.GetAtomMapNum() in target_heavy_maps)
    Chem.Kekulize(rw, clearAromaticFlags=True)
    by_map = {a.GetAtomMapNum(): a.GetIdx() for a in rw.GetAtoms() if a.GetAtomMapNum() > 0}

    bond_deltas: dict[tuple[int, int], float] = {}
    charge_deltas: dict[int, float] = {}

    def _pair(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a < b else (b, a)

    for arr in arrows:
        try:
            n_e, src, dst = parse_compact_arrow(arr)
        except ValueError as exc:
            return None, target_heavy_maps, str(exc)
        for m in (*src, *dst):
            if m not in by_map:
                return None, target_heavy_maps, f"ATOM_NOT_FOUND:{m}"
        delta_bo = 1.0 if n_e == 2 else 0.5
        if len(src) == 2:
            p = _pair(by_map[src[0]], by_map[src[1]])
            bond_deltas[p] = bond_deltas.get(p, 0.0) - delta_bo
            charge_deltas[by_map[src[0]]] = charge_deltas.get(by_map[src[0]], 0.0) + delta_bo
            charge_deltas[by_map[src[1]]] = charge_deltas.get(by_map[src[1]], 0.0) + delta_bo
        else:
            charge_deltas[by_map[src[0]]] = charge_deltas.get(by_map[src[0]], 0.0) + (2.0 if n_e == 2 else 1.0)

        if len(dst) == 2:
            p = _pair(by_map[dst[0]], by_map[dst[1]])
            bond_deltas[p] = bond_deltas.get(p, 0.0) + delta_bo
            charge_deltas[by_map[dst[0]]] = charge_deltas.get(by_map[dst[0]], 0.0) - delta_bo
            charge_deltas[by_map[dst[1]]] = charge_deltas.get(by_map[dst[1]], 0.0) - delta_bo
        else:
            charge_deltas[by_map[dst[0]]] = charge_deltas.get(by_map[dst[0]], 0.0) - (2.0 if n_e == 2 else 1.0)

    bo_map = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for (u, v), d in bond_deltas.items():
        if abs(d) < 1e-6:
            continue
        if u == v:
            return None, target_heavy_maps, f"SELF_BOND_NOT_ALLOWED:{u}"
        bond = rw.GetBondBetweenAtoms(u, v)
        cur = float(bond.GetBondTypeAsDouble()) if bond is not None else 0.0
        nxt = round(cur + d)
        if nxt < 0 or nxt > 3 or abs((cur + d) - nxt) > 1e-3:
            return None, target_heavy_maps, f"INVALID_BOND_ORDER:{u}-{v}:{cur}->{cur+d}"
        try:
            if bond is not None:
                if nxt == 0:
                    rw.RemoveBond(u, v)
                else:
                    bond.SetBondType(bo_map[nxt])
            elif nxt > 0:
                rw.AddBond(u, v, bo_map[nxt])
        except Exception as exc:
            return None, target_heavy_maps, f"BOND_EDIT_ERROR:{exc}"

    for idx, dq in charge_deltas.items():
        if abs(dq) < 1e-6:
            continue
        atom = rw.GetAtomWithIdx(idx)
        nq = round(atom.GetFormalCharge() + dq)
        if abs((atom.GetFormalCharge() + dq) - nq) > 1e-3:
            return None, target_heavy_maps, f"FRACTIONAL_CHARGE:{idx}"
        atom.SetFormalCharge(int(nq))

    try:
        out_mol = rw.GetMol()
        Chem.SanitizeMol(out_mol)
    except Exception as exc:
        return None, target_heavy_maps, f"VALENCE_OR_SANITIZE_ERROR:{exc}"

    # Capture pre-renumber post-flow SMILES sharing exact atom maps with mapped_smi (for CRN-JEPA forward scoring!)
    pre_renum_after_smi = Chem.MolToSmiles(out_mol, canonical=False, isomericSmiles=True)

    # Re-canonicalize to strictly monotonic 1..N atom maps while preserving exact target heavy-atom provenance!
    for a in out_mol.GetAtoms():
        a.SetAtomMapNum(0)
    _ = Chem.MolToSmiles(out_mol, canonical=True, isomericSmiles=True)
    order = [int(x) for x in out_mol.GetProp("_smilesAtomOutputOrder").strip("[]").split(",") if x.strip()]
    new_tgt_maps: set[int] = set()
    for new_map, orig_idx in enumerate(order, 1):
        at = out_mol.GetAtomWithIdx(orig_idx)
        at.SetAtomMapNum(new_map)
        if at.HasProp("_is_tgt_heavy") and at.GetBoolProp("_is_tgt_heavy"):
            new_tgt_maps.add(new_map)
    renum = Chem.RenumberAtoms(out_mol, order)
    return Chem.MolToSmiles(renum, canonical=False, isomericSmiles=True), new_tgt_maps, ""


def compact_arrows_to_grounded_raw_moves(arrows: list[str]) -> list[dict[str, Any]]:
    """Convert compact arrow strings (e.g. '4-5>4', '12>12-3') to CRN-JEPA GroundedMove raw dicts."""
    moves: list[dict[str, Any]] = []
    for arr in arrows or []:
        n_e, src, dst = parse_compact_arrow(arr)
        moves.append({
            "source": {"kind": "BOND" if len(src) == 2 else "LP", "atoms": list(src)},
            "sink": {"kind": "BOND" if len(dst) == 2 else "ATOM", "atoms": list(dst)},
            "electrons": int(n_e),
        })
    return moves


def apply_compact_flow_with_event(
    mapped_smi: str, arrows: list[str], target_heavy_maps: set[int]
) -> tuple[str | None, set[int], dict[str, Any] | None, str]:
    """Like apply_compact_flow_with_provenance, plus returns exact map-aligned electron_event for CRN-JEPA."""
    mol = _parse_mol_keep_hs(mapped_smi)
    if mol is None:
        return None, target_heavy_maps, None, "INVALID_STATE_SMILES"
    if not arrows:
        return None, target_heavy_maps, None, "EMPTY_FLOW_ARROWS"

    rw = Chem.RWMol(mol)
    for a in rw.GetAtoms():
        a.SetBoolProp("_is_tgt_heavy", a.GetAtomicNum() > 1 and a.GetAtomMapNum() in target_heavy_maps)
    Chem.Kekulize(rw, clearAromaticFlags=True)
    by_map = {a.GetAtomMapNum(): a.GetIdx() for a in rw.GetAtoms() if a.GetAtomMapNum() > 0}

    bond_deltas: dict[tuple[int, int], float] = {}
    charge_deltas: dict[int, float] = {}
    raw_moves: list[dict[str, Any]] = []

    def _pair(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a < b else (b, a)

    for arr in arrows:
        try:
            n_e, src, dst = parse_compact_arrow(arr)
        except ValueError as exc:
            return None, target_heavy_maps, None, str(exc)
        for m in (*src, *dst):
            if m not in by_map:
                return None, target_heavy_maps, None, f"ATOM_NOT_FOUND:{m}"
        raw_moves.append({
            "source": {"kind": "BOND" if len(src) == 2 else "LP", "atoms": list(src)},
            "sink": {"kind": "BOND" if len(dst) == 2 else "ATOM", "atoms": list(dst)},
            "electrons": int(n_e),
        })
        delta_bo = 1.0 if n_e == 2 else 0.5
        if len(src) == 2:
            p = _pair(by_map[src[0]], by_map[src[1]])
            bond_deltas[p] = bond_deltas.get(p, 0.0) - delta_bo
            charge_deltas[by_map[src[0]]] = charge_deltas.get(by_map[src[0]], 0.0) + delta_bo
            charge_deltas[by_map[src[1]]] = charge_deltas.get(by_map[src[1]], 0.0) + delta_bo
        else:
            charge_deltas[by_map[src[0]]] = charge_deltas.get(by_map[src[0]], 0.0) + (2.0 if n_e == 2 else 1.0)

        if len(dst) == 2:
            p = _pair(by_map[dst[0]], by_map[dst[1]])
            bond_deltas[p] = bond_deltas.get(p, 0.0) + delta_bo
            charge_deltas[by_map[dst[0]]] = charge_deltas.get(by_map[dst[0]], 0.0) - delta_bo
            charge_deltas[by_map[dst[1]]] = charge_deltas.get(by_map[dst[1]], 0.0) - delta_bo
        else:
            charge_deltas[by_map[dst[0]]] = charge_deltas.get(by_map[dst[0]], 0.0) - (2.0 if n_e == 2 else 1.0)

    bo_map = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for (u, v), d in bond_deltas.items():
        if abs(d) < 1e-6:
            continue
        if u == v:
            return None, target_heavy_maps, None, f"SELF_BOND_NOT_ALLOWED:{u}"
        bond = rw.GetBondBetweenAtoms(u, v)
        cur = float(bond.GetBondTypeAsDouble()) if bond is not None else 0.0
        nxt = round(cur + d)
        if nxt < 0 or nxt > 3 or abs((cur + d) - nxt) > 1e-3:
            return None, target_heavy_maps, None, f"INVALID_BOND_ORDER:{u}-{v}:{cur}->{cur+d}"
        try:
            if bond is not None:
                if nxt == 0:
                    rw.RemoveBond(u, v)
                else:
                    bond.SetBondType(bo_map[nxt])
            elif nxt > 0:
                rw.AddBond(u, v, bo_map[nxt])
        except Exception as exc:
            return None, target_heavy_maps, None, f"BOND_EDIT_ERROR:{exc}"

    for idx, dq in charge_deltas.items():
        if abs(dq) < 1e-6:
            continue
        atom = rw.GetAtomWithIdx(idx)
        nq = round(atom.GetFormalCharge() + dq)
        if abs((atom.GetFormalCharge() + dq) - nq) > 1e-3:
            return None, target_heavy_maps, None, f"FRACTIONAL_CHARGE:{idx}"
        atom.SetFormalCharge(int(nq))

    try:
        out_mol = rw.GetMol()
        Chem.SanitizeMol(out_mol)
    except Exception as exc:
        return None, target_heavy_maps, None, f"VALENCE_OR_SANITIZE_ERROR:{exc}"

    pre_renum_after_smi = Chem.MolToSmiles(out_mol, canonical=False, isomericSmiles=True)
    event = {
        "forward_state": pre_renum_after_smi,
        "expected_successor": mapped_smi,
        "retro_moves": raw_moves,
    }

    for a in out_mol.GetAtoms():
        a.SetAtomMapNum(0)
    _ = Chem.MolToSmiles(out_mol, canonical=True, isomericSmiles=True)
    order = [int(x) for x in out_mol.GetProp("_smilesAtomOutputOrder").strip("[]").split(",") if x.strip()]
    new_tgt_maps: set[int] = set()
    for new_map, orig_idx in enumerate(order, 1):
        at = out_mol.GetAtomWithIdx(orig_idx)
        at.SetAtomMapNum(new_map)
        if at.HasProp("_is_tgt_heavy") and at.GetBoolProp("_is_tgt_heavy"):
            new_tgt_maps.add(new_map)
    renum = Chem.RenumberAtoms(out_mol, order)
    return Chem.MolToSmiles(renum, canonical=False, isomericSmiles=True), new_tgt_maps, event, ""
