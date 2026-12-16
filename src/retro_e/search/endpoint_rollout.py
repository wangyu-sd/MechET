"""Native Endpoint Retrosynthesis Rollout for Unified 1e-/2e-, Asymmetric Chiral & Biocatalysis Tasks.

Completely decoupled from the closed-shell 2e- FastV3 simulator so the policy can freely propose:
  - 1e- open-shell radical precursors (e.g., C[C](C)C#N, [CH2]...) for Minisci / HAT / photoredox reactions
  - Asymmetric catalysis precursors with explicit R/S & E/Z stereochemistry and [H][H]
  - Biocatalysis & frontier polar/radical single-step retrosyntheses
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Tuple

import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

_SYSTEM_PROMPT = (
    "You are Retro-E, a unified organic synthesis & mechanistic retrosynthesis engine covering "
    "both 2e- polar and 1e- open-shell radical pathways, asymmetric chiral catalysis (explicit R/S and E/Z), "
    "and biocatalysis.\n"
    "Given a target product SMILES and reaction domain, propose the exact immediate reactant precursor SMILES "
    "(separated by '.') that form the target in one elementary or catalytic step. "
    "For 1e- radical reactions, explicitly write open-shell radical precursors (e.g., C[C](C)C#N or [CH2]...). "
    "For asymmetric hydrogenation, include the prochiral alkene/ketone and [H][H].\n"
    "Respond strictly in this format:\n"
    "<mechanism>concise mechanistic rationale (1-2 sentences)</mechanism>\n"
    "<precursors>PRECURSOR_1.PRECURSOR_2</precursors>"
)

_DOMAIN_HINTS: Dict[str, str] = {
    "elementary_1e_2e": "Unified 1e-/2e- elementary step (open-shell radical C-H / HAT / polar bond formation)",
    "asymmetric_catalysis": "Asymmetric chiral catalysis / hydrogenation (preserve exact R/S and E/Z stereochemistry)",
    "biocatalysis_and_hard": "Enzymatic biocatalysis or frontier transformation",
}

_PREC_RE = re.compile(r"<precursors>\s*([^<]+?)\s*</precursors>", re.IGNORECASE | re.DOTALL)


def build_endpoint_messages(record: Dict[str, Any]) -> List[Dict[str, str]]:
    """Build chat messages for a single endpoint/frontier retrosynthesis target."""
    target = str(record.get("target") or record.get("product_smiles") or "").strip()
    domain = str(record.get("domain") or "elementary_1e_2e")
    source = str(record.get("source") or "")
    e_mode = str(record.get("electron_mode") or "unified_1e_2e")
    hint = _DOMAIN_HINTS.get(domain, "Unified 1e-/2e- retrosynthesis")
    user_text = (
        f"Domain: {hint}\n"
        f"Source class: {source or domain}\n"
        f"Electron mode: {e_mode}\n"
        f"Target product SMILES: {target}\n"
        "Predict the immediate reactant precursors in <precursors>...</precursors>."
    )
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]


def build_endpoint_teacher_messages(record: Dict[str, Any]) -> List[Dict[str, str]]:
    """Build verified teacher-anchored conversation for online annealed SFT anchoring."""
    base = build_endpoint_messages(record)
    gold = str(record.get("reactants_smiles") or "").strip()
    domain = str(record.get("domain") or "elementary_1e_2e")
    source = str(record.get("source") or domain)
    if "radical" in source.lower() or "hat" in source.lower():
        mech = "1e- homolytic radical disconnection generating the open-shell radical and coupling partner."
    elif "aho" in source.lower() or "asymmetric" in domain.lower():
        mech = "Asymmetric catalytic hydrogenation/addition onto the prochiral unsaturated precursor with stereocontrol."
    elif "rhea" in source.lower() or "bio" in domain.lower():
        mech = "Enzymatic biocatalytic retrosynthetic transformation preserving atom economy and stereochemistry."
    else:
        mech = "Unified 1e-/2e- retrosynthetic disconnection to the immediate reactant precursors."
    asst = f"<mechanism>{mech}</mechanism>\n<precursors>{gold}</precursors>"
    return [*base, {"role": "assistant", "content": asst}]


def parse_endpoint_precursors(text: str) -> List[str]:
    """Extract and RDKit-validate precursor SMILES (supporting open-shell radicals and explicit R/S)."""
    if not text:
        return []
    raw_block = ""
    matches = _PREC_RE.findall(text)
    if matches:
        raw_block = matches[-1].strip()
    elif "<precursors>" in text.lower():
        # Handle truncated closing tag without falling back to prose
        idx = text.lower().rfind("<precursors>")
        raw_block = text[idx + len("<precursors>") :].strip().splitlines()[0].strip()
    if not raw_block or len(raw_block) > 1800:
        return []

    out: List[str] = []
    for token in re.split(r"[.\s,;]+", raw_block):
        tok = token.strip().strip("`\"'")
        if not tok:
            continue
        mol = Chem.MolFromSmiles(tok)
        if mol is None:
            # Do NOT silently drop garbage tokens (prevents <precursors>GOLD.GARBAGE</precursors> scoring 1.0!)
            return []
        for a in mol.GetAtoms():
            a.SetAtomMapNum(0)
        canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        if canon:
            out.append(canon)
    return out


@torch.no_grad()
def rollout_endpoint_batch(
    model,
    tokenizer,
    records: Sequence[Dict[str, Any]],
    *,
    group_size: int = 8,
    temperature: float = 0.85,
    top_p: float = 0.95,
    max_new_tokens: int = 128,
    rollout_chunk_size: int = 32,
    device: torch.device | str = "cuda",
) -> List[Tuple[Dict[str, Any], List[Dict[str, str]], List[str], str]]:
    """Generate `group_size` native endpoint rollouts per target record in batched GPU chunks.

    Returns list of `(record, full_messages, parsed_precursors, raw_assistant_text)`.
    """
    if not records:
        return []

    expanded_records: List[Dict[str, Any]] = []
    expanded_msgs: List[List[Dict[str, str]]] = []
    expanded_prompts: List[str] = []
    for rec in records:
        base_msgs = build_endpoint_messages(rec)
        try:
            prompt_str = tokenizer.apply_chat_template(
                base_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(
                base_msgs, tokenize=False, add_generation_prompt=True
            )
        for _ in range(max(1, int(group_size))):
            expanded_records.append(rec)
            expanded_msgs.append(base_msgs)
            expanded_prompts.append(prompt_str)

    was_training = model.training
    model.eval()
    prev_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Collect all EOS token IDs (e.g., Qwen3 uses [151645, 151643])
    eos_ids = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if eos_ids is None:
        eos_ids = int(tokenizer.eos_token_id)

    do_sample = float(temperature) > 0.05
    gen_kwargs: Dict[str, Any] = {
        "do_sample": do_sample,
        "max_new_tokens": int(max_new_tokens),
        "pad_token_id": int(tokenizer.pad_token_id),
        "eos_token_id": eos_ids,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)

    results: List[Tuple[Dict[str, Any], List[Dict[str, str]], List[str], str]] = []
    chunk = max(1, int(rollout_chunk_size))
    try:
        for i in range(0, len(expanded_prompts), chunk):
            sub_prompts = expanded_prompts[i : i + chunk]
            enc = tokenizer(
                sub_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
                add_special_tokens=False,
            ).to(device)
            in_len = int(enc["input_ids"].shape[1])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen_ids = model.generate(**enc, **gen_kwargs)
            new_tokens = gen_ids[:, in_len:]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for j, txt in enumerate(decoded):
                idx = i + j
                rec = expanded_records[idx]
                full_msgs = [*expanded_msgs[idx], {"role": "assistant", "content": txt.strip()}]
                precs = parse_endpoint_precursors(txt)
                results.append((rec, full_msgs, precs, txt))
    finally:
        tokenizer.padding_side = prev_padding_side
        if was_training:
            model.train()

    return results
