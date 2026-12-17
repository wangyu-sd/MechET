#!/usr/bin/env python3
"""
Unblind and compute Nature Machine Intelligence (NMI) statistical analysis
for Tier 3 Blinded Expert Chemist Survey responses.

Usage:
  python3 scripts/analyze_tier3_expert_survey.py \
      --key outputs/diagnostics/tier3_expert_blind_survey_20261217/blind_key_PRIVATE.json \
      --responses path/to/rater1.json path/to/rater2.json path/to/rater3.json
"""

import argparse
import glob
import json
import math
from collections import Counter, defaultdict

import numpy as np
from scipy import stats


def map_pref_to_model(pref_val, eplan_is):
    """Return +1 if prefers Retro-E-Plan, -1 if prefers Baseline, 0 if tie, None if missing."""
    if not pref_val:
        return None
    if pref_val == "tie":
        return 0
    chose_a = pref_val in ("strong_A", "lean_A")
    chose_b = pref_val in ("strong_B", "lean_B")
    if not (chose_a or chose_b):
        return None
    if (chose_a and eplan_is == "A") or (chose_b and eplan_is == "B"):
        return 1
    return -1


def fleiss_kappa(matrix):
    """
    Compute Fleiss' kappa for N subjects x k categories.
    matrix[i, j] = number of raters who assigned subject i to category j.
    """
    M = np.asarray(matrix, dtype=float)
    N, k = M.shape
    n = M.sum(axis=1)
    valid = n >= 2
    if valid.sum() == 0:
        return float("nan")
    M = M[valid]
    n = n[valid]
    N = M.shape[0]
    p_j = M.sum(axis=0) / n.sum()
    P_i = (np.sum(M * M, axis=1) - n) / (n * (n - 1))
    P_bar = P_i.mean()
    P_e = np.sum(p_j * p_j)
    if abs(1.0 - P_e) < 1e-12:
        return 1.0
    return float((P_bar - P_e) / (1.0 - P_e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--key",
        default="/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/tier3_expert_blind_survey_20261217/blind_key_PRIVATE.json",
    )
    ap.add_argument("--responses", nargs="+", required=True, help="JSON response files (supports globs)")
    ap.add_argument("--out", default=None, help="Optional JSON summary output path")
    args = ap.parse_args()

    with open(args.key) as f:
        key_data = json.load(f)
    key_map = {c["qid"]: c for c in key_data["cases"]}

    resp_paths = []
    for pat in args.responses:
        expanded = sorted(glob.glob(pat))
        resp_paths.extend(expanded if expanded else [pat])

    raters = []
    for p in resp_paths:
        with open(p) as f:
            raters.append((p, json.load(f)))

    print(f"Loaded {len(raters)} expert response file(s), {len(key_map)} blinded cases.")

    # Pooled judgments across all raters
    wins, ties, losses = 0, 0, 0
    exec_eplan, exec_base = [], []
    flaws_eplan = Counter()
    flaws_base = Counter()
    n_flaw_evals = 0

    # Per-case aggregation for majority vote & Fleiss' kappa
    case_votes = defaultdict(list)  # qid -> list of +1 / 0 / -1
    case_exec_e = defaultdict(list)
    case_exec_b = defaultdict(list)

    for path, rdata in raters:
        rmeta = rdata.get("rater", {})
        rname = rmeta.get("name") or path
        r_w, r_t, r_l = 0, 0, 0
        for qid, ans in rdata.get("responses", {}).items():
            if qid not in key_map:
                continue
            ep_side = key_map[qid]["eplan_is"]
            b_side = "B" if ep_side == "A" else "A"

            v = map_pref_to_model(ans.get("pref"), ep_side)
            if v is not None:
                case_votes[qid].append(v)
                if v == 1:
                    wins += 1; r_w += 1
                elif v == 0:
                    ties += 1; r_t += 1
                else:
                    losses += 1; r_l += 1

            ea = ans.get(f"exec_{ep_side}")
            eb = ans.get(f"exec_{b_side}")
            if ea is not None and eb is not None:
                exec_eplan.append(float(ea))
                exec_base.append(float(eb))
                case_exec_e[qid].append(float(ea))
                case_exec_b[qid].append(float(eb))

            fa = ans.get(f"flaws_{ep_side}") or []
            fb = ans.get(f"flaws_{b_side}") or []
            if fa or fb:
                n_flaw_evals += 1
                for fl in fa:
                    flaws_eplan[fl] += 1
                for fl in fb:
                    flaws_base[fl] += 1

        dec = r_w + r_l
        wr = (100.0 * r_w / dec) if dec else 0.0
        print(f"  Rater [{rname}]: Win={r_w}, Tie={r_t}, Loss={r_l} (Non-tie win rate = {wr:.1f}%)")

    # Pooled binomial test (excluding ties)
    n_dec = wins + losses
    binom_p = float(stats.binomtest(wins, n_dec, p=0.5, alternative="two-sided").pvalue) if n_dec > 0 else float("nan")

    # Per-case majority vote (independent across targets!)
    maj_w, maj_t, maj_l = 0, 0, 0
    kappa_mat = []
    for qid in sorted(key_map.keys()):
        vs = case_votes.get(qid, [])
        if not vs:
            continue
        c_pos = vs.count(1)
        c_zero = vs.count(0)
        c_neg = vs.count(-1)
        kappa_mat.append([c_pos, c_zero, c_neg])
        s = sum(vs)
        if s > 0:
            maj_w += 1
        elif s < 0:
            maj_l += 1
        else:
            maj_t += 1

    maj_dec = maj_w + maj_l
    maj_p = float(stats.binomtest(maj_w, maj_dec, p=0.5, alternative="two-sided").pvalue) if maj_dec > 0 else float("nan")
    fk = fleiss_kappa(kappa_mat) if len(raters) >= 2 and kappa_mat else float("nan")

    # Paired Wilcoxon on per-case mean executability
    pair_e, pair_b = [], []
    for qid in sorted(key_map.keys()):
        if case_exec_e[qid] and case_exec_b[qid]:
            pair_e.append(np.mean(case_exec_e[qid]))
            pair_b.append(np.mean(case_exec_b[qid]))
    if len(pair_e) >= 5 and any(abs(a - b) > 1e-9 for a, b in zip(pair_e, pair_b)):
        wilc_stat, wilc_p = stats.wilcoxon(pair_e, pair_b, alternative="two-sided")
        wilc_p = float(wilc_p)
    else:
        wilc_p = float("nan")

    print("\n================ TIER 3 BLINDED EXPERT EVALUATION SUMMARY ================")
    print(f"Pooled judgments (N={wins+ties+losses}):")
    print(f"  Retro-E-Plan Win = {wins}, Tie = {ties}, Baseline Win = {losses}")
    print(f"  Non-tie Win Rate = {100.0*wins/max(1,n_dec):.1f}% (exact two-sided binomial p = {binom_p:.3e})")
    print(f"\nPer-target majority vote (N={maj_w+maj_t+maj_l} targets):")
    print(f"  Retro-E-Plan = {maj_w}, Tie = {maj_t}, Baseline = {maj_l}")
    print(f"  Non-tie Target Win Rate = {100.0*maj_w/max(1,maj_dec):.1f}% (exact two-sided binomial p = {maj_p:.3e})")
    print(f"  Inter-rater agreement (Fleiss' kappa, 3-class) = {fk:.3f}")
    if pair_e:
        print(f"\nLab Executability (1-5 Likert, paired across {len(pair_e)} targets):")
        print(f"  Retro-E-Plan: mean = {np.mean(pair_e):.2f} +/- {np.std(pair_e, ddof=1):.2f}, median = {np.median(pair_e):.2f}")
        print(f"  Baseline:     mean = {np.mean(pair_b):.2f} +/- {np.std(pair_b, ddof=1):.2f}, median = {np.median(pair_b):.2f}")
        print(f"  Two-sided Wilcoxon signed-rank p = {wilc_p:.3e}")
    if n_flaw_evals:
        print(f"\nFatal Mechanistic / Selectivity Flaw Counts (across {n_flaw_evals} paired flaw ratings):")
        for fl in ["none", "chemo", "regio", "stereo", "mech", "pg_redox"]:
            print(f"  {fl:10s}: Retro-E-Plan = {flaws_eplan[fl]:3d}   vs   Baseline = {flaws_base[fl]:3d}")

    summary = {
        "n_raters": len(raters),
        "pooled": {"wins": wins, "ties": ties, "losses": losses, "non_tie_win_rate": wins / max(1, n_dec), "binom_p": binom_p},
        "majority_vote": {"wins": maj_w, "ties": maj_t, "losses": maj_l, "non_tie_win_rate": maj_w / max(1, maj_dec), "binom_p": maj_p},
        "fleiss_kappa": fk,
        "executability": {
            "n_targets": len(pair_e),
            "eplan_mean": float(np.mean(pair_e)) if pair_e else None,
            "base_mean": float(np.mean(pair_b)) if pair_b else None,
            "wilcoxon_p": wilc_p,
        },
        "flaws_eplan": dict(flaws_eplan),
        "flaws_base": dict(flaws_base),
    }
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved JSON summary -> {args.out}")


if __name__ == "__main__":
    main()
