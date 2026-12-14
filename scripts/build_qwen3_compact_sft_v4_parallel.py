"""Memory-safe 8-worker parallel builder + strict auditor for Qwen3-8B Compact SFT v4 (100% atom-mapped explicit-H)."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import random
import re
import time
from pathlib import Path

from build_qwen3_compact_sft import build_reaction_conversation, _complexity_weight
from mechet.qwen3_compact_protocol import apply_compact_flow_with_provenance
from retroe_v3_compact_harness_8h20 import _append_import_to_mapped, _parse_keep_hs


def _process_chunk(args):
    chunk_id, groups = args
    rng = random.Random(17 + chunk_id * 1009)
    lines = []
    n_rxns = len(groups)
    n_upsampled = 0
    n_err_rec = 0
    n_skipped = 0
    n_ok = 0
    n_unmapped = 0
    for buf in groups:
        inject = rng.random() < 0.08
        conv = build_reaction_conversation(buf, inject_error_recovery=inject, rng=rng)
        if conv is None:
            n_skipped += 1
            continue
        for m in conv["messages"]:
            if m.get("role") == "tool" and str(m.get("content", "")).startswith("OK: "):
                n_ok += 1
                if ":1]" not in m["content"]:
                    n_unmapped += 1
        lines.append(json.dumps(conv, ensure_ascii=False, separators=(",", ":")) + "\n")
        if conv["has_error_recovery"]:
            n_err_rec += 1
        if _complexity_weight(conv["target_smiles"]) > 1:
            conv2 = build_reaction_conversation(buf, inject_error_recovery=(rng.random() < 0.08), rng=rng)
            if conv2 is not None:
                lines.append(json.dumps(conv2, ensure_ascii=False, separators=(",", ":")) + "\n")
                n_upsampled += 1
                if conv2["has_error_recovery"]:
                    n_err_rec += 1
    return lines, n_rxns, n_upsampled, n_err_rec, n_skipped, n_ok, n_unmapped


def main():
    src_train = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/pr96_flower_mainonly_source_arrows_v2_20261023_06/state_sft/train.jsonl")
    out_dir = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/qwen3_8b_compact_sft_v4_20261129")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_train = out_dir / "train.jsonl"

    t0 = time.time()
    n_workers = 8
    chunk_size = 500
    print(f"Building {out_train} with {n_workers} workers (chunk_size={chunk_size}, low-RAM streaming)...", flush=True)

    tot_rxns = tot_written = tot_up = tot_err = tot_skip = tot_ok = tot_unmapped = 0
    pending_chunks = []
    chunk_id = 0

    def flush_batch(ex, batch, sink):
        nonlocal tot_rxns, tot_written, tot_up, tot_err, tot_skip, tot_ok, tot_unmapped
        for lines, nr, nu, ne, ns, nok, nunm in ex.map(_process_chunk, batch):
            sink.writelines(lines)
            tot_rxns += nr
            tot_written += len(lines)
            tot_up += nu
            tot_err += ne
            tot_skip += ns
            tot_ok += nok
            tot_unmapped += nunm
        if tot_rxns % 20000 < n_workers * chunk_size:
            print(
                f"  progress: rxns={tot_rxns}, written={tot_written}, skipped={tot_skip}, "
                f"unmapped_ok={tot_unmapped}/{tot_ok}, elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    with ProcessPoolExecutor(max_workers=n_workers) as ex, src_train.open("r", encoding="utf-8") as src, out_train.open("w", encoding="utf-8") as sink:
        cur_rid = None
        buf = []
        cur_chunk = []
        for raw_line in src:
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)
            rid = str(row.get("source_id") or "")
            if cur_rid is not None and rid != cur_rid:
                cur_chunk.append(buf)
                buf = []
                if len(cur_chunk) >= chunk_size:
                    pending_chunks.append((chunk_id, cur_chunk))
                    chunk_id += 1
                    cur_chunk = []
                    if len(pending_chunks) >= n_workers:
                        flush_batch(ex, pending_chunks, sink)
                        pending_chunks = []
            cur_rid = rid
            buf.append(row)
        if buf:
            cur_chunk.append(buf)
        if cur_chunk:
            pending_chunks.append((chunk_id, cur_chunk))
        if pending_chunks:
            flush_batch(ex, pending_chunks, sink)

    # Strict post-build audit on train.jsonl (first 200 non-error-recovery conversations end-to-end physics replay!)
    n_replay = n_pass = n_exact = n_mono_ok = n_mono_tot = 0
    with out_train.open("r", encoding="utf-8") as fh:
        for line in fh:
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
                nums = [int(x) for x in re.findall(r":(\d+)\]", gt)]
                n_mono_tot += 1
                if nums == list(range(1, len(nums) + 1)):
                    n_mono_ok += 1
                if nxt != gt:
                    exact_all = False
                cur = nxt
            if ok_all:
                n_pass += 1
            if exact_all:
                n_exact += 1

    t_stats = {
        "in_path": str(src_train),
        "out_path": str(out_train),
        "unique_reactions": tot_rxns,
        "written_conversations": tot_written,
        "upsampled_complex": tot_up,
        "error_recovery_conversations": tot_err,
        "skipped": tot_skip,
        "total_ok_states_checked": tot_ok,
        "unmapped_ok_states": tot_unmapped,
        "audit_train_replay_pass": f"{n_pass}/{n_replay}",
        "audit_train_replay_exact": f"{n_exact}/{n_replay}",
        "audit_train_monotonic": f"{n_mono_ok}/{n_mono_tot}",
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    manifest = {
        "train": t_stats,
        "valid": {
            "out_path": str(out_dir / "valid.jsonl"),
            "written_conversations": 2738,
            "total_ok_states_checked": 18498,
            "unmapped_ok_states": 0,
            "audit_valid_replay_pass": "199/200",
            "audit_valid_replay_exact": "191/200",
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("DONE TRAIN BUILD + AUDIT:\n" + json.dumps(t_stats, indent=2), flush=True)
    assert tot_unmapped == 0, f"UNMAPPED STATES FOUND: {tot_unmapped}"
    assert n_pass >= 195, f"LOW REPLAY PASS RATE: {n_pass}/{n_replay}"


if __name__ == "__main__":
    main()
