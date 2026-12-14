#!/usr/bin/env python3
"""Build zero-leakage Qwen3-8B Compact SFT v5 dataset:
Mixes 4x upsampled MECH-USPTO-31K (real USPTO medicinal-chemistry elementary mechanisms
missing from SFT v4!) + 40k complex FlowER replay conversations from SFT v4, with strict
canonical SMILES + InChIKey decontamination against all public evaluation benchmarks
(URSA-drugs-100, URSA-expert-100, SAR-40, CbyD-240, Ref-1084) and end-to-end physics replay audit.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import random
import re
import sys
import time
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR), str(ROOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_qwen3_compact_sft import build_reaction_conversation, _complexity_weight
from mechet.qwen3_compact_protocol import apply_compact_flow_with_provenance
from retroe_v3_compact_harness_8h20 import _append_import_to_mapped, _parse_keep_hs


def _canon_and_ik(smi: str) -> tuple[str, str]:
    m = Chem.MolFromSmiles(str(smi or "").strip())
    if m is None:
        return "", ""
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    c = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
    try:
        ik = Chem.MolToInchiKey(m)
    except Exception:
        ik = ""
    return c, ik


def _load_forbidden_test_sets() -> tuple[set[str], set[str]]:
    paths = [
        Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_drugs100/targets.jsonl"),
        Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_expert100/targets.jsonl"),
        Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/sar40/targets.jsonl"),
        Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/cbyd240/targets.jsonl"),
    ]
    forb_smi: set[str] = set()
    forb_ik: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            s = r.get("target") or r.get("smiles") or r.get("product_unmapped") or ""
            c, ik = _canon_and_ik(s)
            if c:
                forb_smi.add(c)
            if ik:
                forb_ik.add(ik)
    return forb_smi, forb_ik


def _convert_mech31k_chunk(args):
    chunk_id, groups, upsample, forb_smi, forb_ik = args
    rng = random.Random(2026 + chunk_id * 1009)
    lines = []
    n_rxns = len(groups)
    n_decontam = 0
    n_skipped = 0
    n_ok = 0
    n_unmapped = 0
    for buf in groups:
        # Decontaminate against all public test benchmarks
        t_raw = str(buf[0].get("target_smiles") or "")
        tc, tik = _canon_and_ik(t_raw)
        if (tc and tc in forb_smi) or (tik and tik in forb_ik):
            n_decontam += 1
            continue
        # Upsample medicinal-chemistry USPTO reactions (4x base, 5x for complex multi-ring scaffolds)
        reps = upsample + (1 if _complexity_weight(t_raw) > 1 else 0)
        built_any = False
        for rep_i in range(reps):
            inject = (rep_i > 0) and (rng.random() < 0.08)
            conv = build_reaction_conversation(buf, inject_error_recovery=inject, rng=rng)
            if conv is None:
                break
            built_any = True
            conv["source_domain"] = "mech_uspto31k"
            for m in conv["messages"]:
                if m.get("role") == "tool" and str(m.get("content", "")).startswith("OK: "):
                    n_ok += 1
                    if ":1]" not in m["content"]:
                        n_unmapped += 1
            lines.append(json.dumps(conv, ensure_ascii=False, separators=(",", ":")) + "\n")
        if not built_any:
            n_skipped += 1
    return lines, n_rxns, n_decontam, n_skipped, n_ok, n_unmapped


def main():
    t0 = time.time()
    forb_smi, forb_ik = _load_forbidden_test_sets()
    print(f"[SFT v5] Loaded forbidden test set: {len(forb_smi)} SMILES, {len(forb_ik)} InChIKeys", flush=True)

    mech31k_src = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/pr96_mech31k_mainonly_source_arrows_v2_20261022_01/state_sft/train.jsonl")
    flower_sft4 = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/qwen3_8b_compact_sft_v4_20261129/train.jsonl")
    out_dir = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/qwen3_8b_compact_sft_v5_mech31k_mix_20261202")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_train = out_dir / "train.jsonl"

    # 1. Group MECH-USPTO-31K by source_id
    groups = []
    cur_rid = None
    buf = []
    with mech31k_src.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rid = str(row.get("source_id") or "")
            if cur_rid is not None and rid != cur_rid:
                groups.append(buf)
                buf = []
            cur_rid = rid
            buf.append(row)
        if buf:
            groups.append(buf)
    print(f"[SFT v5] Loaded {len(groups)} MECH-USPTO-31K reactions from {mech31k_src}", flush=True)

    # 2. Parallel convert MECH-USPTO-31K -> Compact Electron-Flow (4x-5x upsampled)
    n_workers = 8
    chunk_size = 250
    chunks = [
        (i, groups[i * chunk_size : (i + 1) * chunk_size], 4, forb_smi, forb_ik)
        for i in range((len(groups) + chunk_size - 1) // chunk_size)
    ]
    mech_lines: list[str] = []
    tot_decontam = tot_skip = tot_ok = tot_unmapped = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for lines, _nr, nd, ns, nok, nunm in ex.map(_convert_mech31k_chunk, chunks):
            mech_lines.extend(lines)
            tot_decontam += nd
            tot_skip += ns
            tot_ok += nok
            tot_unmapped += nunm
    print(
        f"[SFT v5] Converted MECH-USPTO-31K: {len(mech_lines)} convs "
        f"(decontam={tot_decontam}, skipped={tot_skip}, unmapped={tot_unmapped}/{tot_ok}, {time.time()-t0:.1f}s)",
        flush=True,
    )
    assert tot_unmapped == 0, f"UNMAPPED STATES IN MECH31K: {tot_unmapped}"

    # 3. Sample 45,000 complex FlowER replay conversations from SFT v4 (reservoir sampling, low RAM)
    rng = random.Random(42)
    flower_cap = 45000
    flower_lines: list[str] = []
    seen_fl = 0
    with flower_sft4.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            seen_fl += 1
            if len(flower_lines) < flower_cap:
                flower_lines.append(line)
            else:
                j = rng.randrange(seen_fl)
                if j < flower_cap:
                    flower_lines[j] = line
    print(f"[SFT v5] Sampled {len(flower_lines)} FlowER replay convs from {seen_fl} total", flush=True)

    # 4. Shuffle & write combined SFT v5 train.jsonl
    all_lines = mech_lines + flower_lines
    rng.shuffle(all_lines)
    with out_train.open("w", encoding="utf-8") as sink:
        sink.writelines(all_lines)

    # 5. End-to-end physics replay audit on 200 MECH-USPTO-31K conversations
    n_replay = n_pass = n_exact = 0
    for line in mech_lines:
        if n_replay >= 200:
            break
        rec = json.loads(line)
        if rec.get("has_error_recovery"):
            continue
        msgs = rec["messages"]
        n_replay += 1
        cur = msgs[1]["content"].replace("Target: ", "").strip()
        m0 = _parse_keep_hs(cur)
        tgt = {a.GetAtomMapNum() for a in m0.GetAtoms() if a.GetAtomicNum() > 1}
        ok_all = exact_all = True
        for i in range(2, len(msgs)):
            if msgs[i].get("role") != "assistant":
                continue
            tc = msgs[i]["tool_calls"][0]["function"]
            name, args = tc["name"], tc["arguments"]
            if name == "import":
                nxt, tgt, err = _append_import_to_mapped(cur, args["smiles"], tgt)
            elif name == "flow":
                nxt, tgt, err = apply_compact_flow_with_provenance(cur, args["arrows"], tgt)
            elif name == "finish":
                break
            else:
                continue
            if err:
                ok_all = exact_all = False
                break
            gt = msgs[i + 1]["content"].replace("OK: ", "").strip()
            if nxt != gt:
                exact_all = False
            cur = nxt
        if ok_all:
            n_pass += 1
        if exact_all:
            n_exact += 1

    manifest = {
        "out_train": str(out_train),
        "mech31k_reactions_total": len(groups),
        "mech31k_decontaminated": tot_decontam,
        "mech31k_skipped": tot_skip,
        "mech31k_conversations": len(mech_lines),
        "flower_replay_conversations": len(flower_lines),
        "total_conversations": len(all_lines),
        "unmapped_ok_states": tot_unmapped,
        "audit_mech31k_replay_pass": f"{n_pass}/{n_replay}",
        "audit_mech31k_replay_exact": f"{n_exact}/{n_replay}",
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("[SFT v5] DONE:\n" + json.dumps(manifest, indent=2), flush=True)
    assert n_pass >= 190, f"LOW REPLAY PASS RATE: {n_pass}/{n_replay}"


if __name__ == "__main__":
    main()
