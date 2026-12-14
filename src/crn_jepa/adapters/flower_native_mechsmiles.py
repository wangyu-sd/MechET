"""Compile source-format ChRIMP FlowER rows into verified local steps."""

from __future__ import annotations

from typing import Any, Mapping

from rdkit import Chem

from .flower_forward import verify_paired_local_step
from .flower_native import parse_native_mechsmiles_moves


def _index(row: Mapping[str, Any], key: str) -> int:
    value = row.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid native FlowER {key}")
    return value


def _unmapped_canonical(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("invalid native FlowER SMILES")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def parse_native_flower_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Compile one ChRIMP row; this does not authenticate its upstream split."""
    split = row.get("split")
    if split not in {"train", "val", "validation"}:
        raise ValueError("native FlowER parsing is limited to train/validation")
    source_db = row.get("source_db")
    if source_db not in {"flower", "flower_new"}:
        raise ValueError("unsupported native FlowER source_db")
    reaction_id = _index(row, "rxn_idx")
    step_index = _index(row, "step_idx_forward")
    step_index_retro = _index(row, "step_idx_retro")
    length = _index(row, "rxn_length")
    if not length or step_index >= length or step_index_retro != length - 1 - step_index:
        raise ValueError("inconsistent native FlowER trajectory index")
    value = row.get("mech_smi_ori")
    if not isinstance(value, str) or value.count("|") != 1:
        raise ValueError("invalid native ChRIMP MechSMILES")
    source_smiles, arrow_text = value.split("|", 1)
    if not arrow_text:
        raise ValueError("native ChRIMP row has no arrows")
    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(source_smiles, params)
    if mol is None:
        raise ValueError("invalid native FlowER source SMILES")
    maps = [atom.GetAtomMapNum() for atom in mol.GetAtoms() if atom.GetAtomMapNum()]
    if len(maps) != len(set(maps)):
        raise ValueError("duplicate native FlowER atom maps")
    if any(not token.strip() for token in arrow_text.split(";")):
        raise ValueError("empty native ChRIMP arrow")
    native_moves = parse_native_mechsmiles_moves(value)
    moves = []
    for move in native_moves:
        if not set(move.source.atom_maps + move.sink.atom_maps).issubset(maps):
            raise ValueError("native ChRIMP arrow references an unmapped atom")
        moves.append({
            "source": {"kind": move.source.kind, "atoms": list(move.source.atom_maps)},
            "sink": {"kind": move.sink.kind, "atoms": list(move.sink.atom_maps)},
            "electrons": 2,
        })
    expected_source = row.get("elem_reac_equ")
    expected_product = row.get("elem_prod_equ")
    if not isinstance(expected_source, str) or not isinstance(expected_product, str):
        raise ValueError("missing native FlowER equalized endpoints")
    if _unmapped_canonical(source_smiles) != _unmapped_canonical(expected_source):
        raise ValueError("native FlowER reactant mismatch")
    if any(not atom.GetAtomMapNum() for atom in mol.GetAtoms()):
        next_map = max(maps, default=0) + 1
        for atom in mol.GetAtoms():
            if not atom.GetAtomMapNum():
                atom.SetAtomMapNum(next_map)
                next_map += 1
        source_smiles = Chem.MolToSmiles(mol, canonical=False, isomericSmiles=True)
    from mechet.forward_expert import verify_electron_step

    replay = verify_electron_step(source_smiles, moves)
    if not replay.get("ok"):
        raise ValueError("native FlowER forward executor replay failed")
    target = str(replay["state_smiles"])
    if _unmapped_canonical(target) != _unmapped_canonical(expected_product):
        raise ValueError("native FlowER product mismatch")
    verify_paired_local_step(source_smiles, target, moves)
    return {
        "reaction_id": f"{source_db}:{reaction_id}",
        "source_record_id": row.get("source"),
        "step_index": step_index,
        "trajectory_length": length,
        "split_label": split,
        "state_smiles": source_smiles,
        "target_product": target,
        "moves": moves,
        "forward_executor_verified": True,
        "inverse_executor_verified": True,
        "upstream_split_authenticated": False,
    }
