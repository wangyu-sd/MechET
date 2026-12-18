#!/usr/bin/env python3
"""
Unblind and compute Nature Machine Intelligence (NMI) statistical analysis
for Tier 3 Blinded Expert Chemist Survey (supports both Cloudflare `/api/export`
combined JSON and individual rater `.json` files; supports v1–v4 schemas).

Usage:
  python3 scripts/analyze_tier3_expert_survey.py \
      --responses tier3_all_responses.json
"""

import argparse
import glob
import json
from collections import Counter, defaultdict

import numpy as np
from scipy import stats


def map_choice_to_model(val, eplan_is):
    """Return +1 if prefers Retro-E-Plan, -1 if Baseline, 0 if tie, None if missing."""
    if not val:
        return None
    if val == "tie":
        return 0
    chose_a = val in ("strong_A", "lean_A", "A")
    chose_b = val in ("strong_B", "lean_B", "B")
    if not (chose_a or chose_b):
        return None
    return 1 if ((chose_a and eplan_is == "A") or (chose_b and eplan_is == "B")) else -1


def fleiss_kappa(matrix):
    M = np.asarray(matrix, dtype=float)
    if M.size == 0:
        return float("nan")
    n = M.sum(axis=1)
    valid = n >= 2
    if valid.sum() == 0:
        return float("nan")
    M = M[valid]
    n = n[valid]
    p_j = M.sum(axis=0) / n.sum()
    P_i = (np.sum(M * M, axis=1) - n) / (n * (n - 1))
    P_bar = P_i.mean()
    P_e = np.sum(p_j * p_j)
    return 1.0 if abs(1.0 - P_e) < 1e-12 else float((P_bar - P_e) / (1.0 - P_e))


def exact_mcnemar_p(b, c):
    """Two-sided exact McNemar p-value on discordant counts (b, c)."""
    return float(stats.binomtest(min(b, c), b + c, p=0.5, alternative="two-sided").pvalue) if (b + c) > 0 else float("nan")


def load_rater_payloads(paths):
    raters = []
    for pat in paths:
        for p in (sorted(glob.glob(pat)) or [pat]):
            with open(p, encoding="utf-8") as f:
                obj = json.load(f)
            if isinstance(obj, dict) and "submissions" in obj:
                for sub in obj["submissions"]:
                    payload = sub.get("payload", sub)
                    raters.append((sub.get("id", p), payload))
            else:
                raters.append((p, obj))
    return raters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--key",
        default="/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/tier3_expert_blind_survey_20261217/blind_key_PRIVATE.json",
    )
    ap.add_argument("--responses", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    with open(args.key, encoding="utf-8") as f:
        key_map = {c["qid"]: c for c in json.load(f)["cases"]}

    raters = load_rater_payloads(args.responses)
    print(f"Loaded {len(raters)} expert submission(s) across {len(key_map)} blinded FDA cases.\n")

    dims = [("exec", "D1 Lab Executability"), ("mech", "D2 Mechanistic & Stereo"), ("chemo", "D3 Distal Chemoselectivity")]
    case_dim_e = {d: defaultdict(list) for d, _ in dims}
    case_dim_b = {d: defaultdict(list) for d, _ in dims}
    case_pref = defaultdict(list)
    case_econ = defaultdict(list)
    flaw_e, flaw_b = Counter(), Counter()
    flaw_disc = defaultdict(lambda: [0, 0])  # [e_only, b_only]

    wins = ties = losses = 0
    econ_w = econ_t = econ_l = 0

    for label, rdata in raters:
        rname = (rdata.get("rater") or {}).get("name") or label
        rw = rt = rl = 0
        for qid, ans in (rdata.get("responses") or {}).items():
            if qid not in key_map:
                continue
            ep = key_map[qid]["eplan_is"]
            bs = "B" if ep == "A" else "A"

            v = map_choice_to_model(ans.get("pref"), ep)
            if v is not None:
                case_pref[qid].append(v)
                if v == 1:
                    wins += 1; rw += 1
                elif v == 0:
                    ties += 1; rt += 1
                else:
                    losses += 1; rl += 1

            ev = map_choice_to_model(ans.get("econ"), ep)
            if ev is not None:
                case_econ[qid].append(ev)
                if ev == 1:
                    econ_w += 1
                elif ev == 0:
                    econ_t += 1
                else:
                    econ_l += 1

            for d, _ in dims:
                va, vb = ans.get(f"{d}_{ep}"), ans.get(f"{d}_{bs}")
                if va is not None and vb is not None:
                    case_dim_e[d][qid].append(float(va))
                    case_dim_b[d][qid].append(float(vb))

            fe = set(ans.get(f"flaws_{ep}") or [])
            fb = set(ans.get(f"flaws_{bs}") or [])
            if fe or fb:
                for fl in ["none", "distal_fg", "chemo", "regio", "mass", "stereo", "mech", "pg_redox"]:
                    he, hb = (fl in fe), (fl in fb)
                    if he:
                        flaw_e[fl] += 1
                    if hb:
                        flaw_b[fl] += 1
                    if he and not hb:
                        flaw_disc[fl][0] += 1
                    elif hb and not he:
                        flaw_disc[fl][1] += 1

        dec = rw + rl
        print(f"  Rater [{rname}]: Pref Win={rw}, Tie={rt}, Loss={rl} (Non-tie win={100*rw/max(1,dec):.1f}%)")

    n_dec = wins + losses
    binom_p = float(stats.binomtest(wins, n_dec, p=0.5, alternative="two-sided").pvalue) if n_dec else float("nan")
    maj_w = maj_t = maj_l = 0
    kappa_mat = []
    for qid in sorted(key_map):
        vs = case_pref.get(qid, [])
        if not vs:
            continue
        kappa_mat.append([vs.count(1), vs.count(0), vs.count(-1)])
        s = sum(vs)
        if s > 0:
            maj_w += 1
        elif s < 0:
            maj_l += 1
        else:
            maj_t += 1
    maj_dec = maj_w + maj_l
    maj_p = float(stats.binomtest(maj_w, maj_dec, p=0.5, alternative="two-sided").pvalue) if maj_dec else float("nan")
    fk = fleiss_kappa(kappa_mat) if len(raters) >= 2 else float("nan")

    print("\n================ TIER 3 NMI BLINDED EXPERT EVALUATION ================")
    print(f"Overall Bench Preference (Pooled N={wins+ties+losses}):")
    print(f"  Retro-E-Plan Win={wins}, Tie={ties}, Baseline={losses} | Non-tie={100*wins/max(1,n_dec):.1f}% (exact p={binom_p:.3e})")
    print(f"Per-Target Majority Vote (N={maj_w+maj_t+maj_l}):")
    print(f"  Retro-E-Plan={maj_w}, Tie={maj_t}, Baseline={maj_l} | Non-tie={100*maj_w/max(1,maj_dec):.1f}% (exact p={maj_p:.3e}) | Fleiss kappa={fk:.3f}")

    if econ_w + econ_t + econ_l > 0:
        edec = econ_w + econ_l
        ep_val = float(stats.binomtest(econ_w, edec, p=0.5, alternative="two-sided").pvalue) if edec else float("nan")
        print(f"D4 Step/PG/Green Economy: Retro-E={econ_w}, Tie={econ_t}, Baseline={econ_l} | Non-tie={100*econ_w/max(1,edec):.1f}% (exact p={ep_val:.3e})")

    dim_summary = {}
    for d, title in dims:
        pe = [np.mean(case_dim_e[d][q]) for q in sorted(key_map) if case_dim_e[d][q] and case_dim_b[d][q]]
        pb = [np.mean(case_dim_b[d][q]) for q in sorted(key_map) if case_dim_e[d][q] and case_dim_b[d][q]]
        if pe:
            wp = float(stats.wilcoxon(pe, pb, alternative="two-sided").pvalue) if (len(pe) >= 5 and any(abs(a-b)>1e-9 for a,b in zip(pe,pb))) else float("nan")
            print(f"{title} (N={len(pe)} targets): Retro-E={np.mean(pe):.2f}±{np.std(pe,ddof=1):.2f} vs Base={np.mean(pb):.2f}±{np.std(pb,ddof=1):.2f} (Wilcoxon p={wp:.3e})")
            dim_summary[d] = {"n": len(pe), "eplan_mean": float(np.mean(pe)), "base_mean": float(np.mean(pb)), "wilcoxon_p": wp}

    print("\nFatal Flaw Taxonomy (Paired Exact McNemar):")
    for fl in ["none", "distal_fg", "regio", "mass", "stereo", "mech"]:
        e_only, b_only = flaw_disc[fl]
        if flaw_e[fl] or flaw_b[fl]:
            mp = exact_mcnemar_p(e_only, b_only)
            print(f"  {fl:12s}: Retro-E={flaw_e[fl]:3d} vs Base={flaw_b[fl]:3d} (discordant {e_only} vs {b_only}, McNemar p={mp:.3e})")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({
                "n_raters": len(raters),
                "pooled_pref": {"wins": wins, "ties": ties, "losses": losses, "binom_p": binom_p},
                "majority_pref": {"wins": maj_w, "ties": maj_t, "losses": maj_l, "binom_p": maj_p, "fleiss_kappa": fk},
                "dimensions": dim_summary,
                "flaws_eplan": dict(flaw_e),
                "flaws_base": dict(flaw_b),
            }, f, indent=2)
        print(f"\nSaved summary -> {args.out}")


if __name__ == "__main__":
    main()
