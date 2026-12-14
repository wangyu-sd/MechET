#!/usr/bin/env python3
"""Zero-dependency local HTTP microservice for RetroChimeraMacroScorer.

Runs inside the `meteor` Python 3.11 environment (which has scipy + h5py + retrochimera)
and serves all 8 vLLM AND-OR search ranks over localhost HTTP with zero venv ABI conflict.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
_VENDOR = "/root/miniconda3/envs/meteor/lib/python3.11/site-packages/setuptools/_vendor"
if Path(_VENDOR).exists() and _VENDOR not in sys.path:
    sys.path.append(_VENDOR)

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for p in (str(SRC_DIR), str(ROOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mechet.macro_feasibility_v1 import RetroChimeraMacroScorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8999)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--top-k", type=int, default=10)
    args = ap.parse_args()

    scorer = RetroChimeraMacroScorer(device=args.device, top_k=args.top_k)
    prob_cache: dict[str, list[float]] = {}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *a):
            return

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            if self.path not in ("/score", "/propose"):
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            try:
                payload = json.loads(body.decode("utf-8"))
                if self.path == "/score":
                    rxns = payload.get("reactions") or []
                    with lock:
                        scores = scorer.score_reactions(rxns)
                    out = json.dumps({"scores": scores}).encode("utf-8")
                else:
                    prods = payload.get("products") or []
                    top_k = int(payload.get("top_k", args.top_k))
                    with lock:
                        results = []
                        probs_out = []
                        need = [p for p in prods if p and p not in prob_cache]
                        if need:
                            for i in range(0, len(need), 16):
                                batch = need[i : i + 16]
                                mols = [scorer._Molecule(s) for s in batch]
                                try:
                                    preds = scorer.model(mols, num_results=max(top_k, scorer.top_k))
                                except Exception:
                                    preds = [[] for _ in batch]
                                for smi, cand_list in zip(batch, preds):
                                    c_sets = []
                                    p_list = []
                                    for rxn in cand_list or []:
                                        from mechet.macro_feasibility_v1 import _canon
                                        cs = sorted({x for x in (_canon(m.smiles) for m in rxn.reactants if m.smiles) if x})
                                        if cs and cs not in c_sets:
                                            meta = getattr(rxn, "metadata", None) or {}
                                            pr = float(meta.get("probability", meta.get("template_probability", 0.0)) or 0.0)
                                            c_sets.append(cs)
                                            p_list.append(pr)
                                    scorer.prod_cache[smi] = c_sets
                                    prob_cache[smi] = p_list
                        for p in prods:
                            cands = scorer.prod_cache.get(p, [])[:top_k]
                            pr_cands = prob_cache.get(p, [])[:top_k]
                            if len(pr_cands) < len(cands):
                                pr_cands = pr_cands + [0.0] * (len(cands) - len(pr_cands))
                            results.append(cands)
                            probs_out.append(pr_cands)
                    out = json.dumps({"proposals": results, "proposal_probs": probs_out}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
            except Exception as exc:
                err = json.dumps({"error": str(exc)}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[RetroChimeraServer] Listening on http://{args.host}:{args.port} (device={scorer.device}, top_k={args.top_k})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
