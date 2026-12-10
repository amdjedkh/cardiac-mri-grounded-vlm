"""
orientation_sensitivity.py

Location scores of the EXISTING Gemini reports (old100 and new100) under the two possible left/right orientations.
Default = the project's assumed orientation (image top = anterior, image right = septal); the thresholds, word maps and
sector geometry are those of experiments/location_check_independent.py, unchanged.
--mirror swaps the septal and lateral sectors (anteroseptal <-> anterolateral, inferoseptal <-> inferolateral;
anterior and inferior stay), which is what a left-right flip of the image does to the sector shares.
Scores the two independent checks (recall-only and two-sided) with the shuffle baseline of score_reports.py
(1000 seeded derangements, seed 42). The legacy check (arc-midpoint AHA segment, assign_segment) is not included.
No report is generated and no model is called. This script does not choose an orientation.

    python experiments/orientation_sensitivity.py            # assumed orientation
    python experiments/orientation_sensitivity.py --mirror   # septal and lateral swapped
"""
import os
import re
import sys
import json
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common
import location_check_independent as L
from common import config, md, load_split

N_PERM, SEED = 1000, 42
SWAP = {"anteroseptal": "anterolateral", "anterolateral": "anteroseptal",
        "inferoseptal": "inferolateral", "inferolateral": "inferoseptal"}


def mirror_shares(sh):
    return None if sh is None else {SWAP.get(k, k): v for k, v in sh.items()}


def derange(rng, n):
    p = rng.permutation(n)
    while (p == np.arange(n)).any():
        for i in np.nonzero(p == np.arange(n))[0]:
            j = (i + 1) % n
            p[i], p[j] = p[j], p[i]
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirror", action="store_true")
    a = ap.parse_args()
    base = config.EMIDEC_ROOT
    split = load_split()
    cases = sorted(split["train"] + split["test"])
    slices = {c: int(re.search(r"slice_(\d+)", json.load(open(f"{base}/outputs_region_grounded/{c}.json"))["slice_used"]).group(1))
              for c in cases}
    shares = {c: L.shares(md.load_case(base, c)[1][:, :, slices[c]]) for c in cases}
    if a.mirror:
        shares = {c: mirror_shares(s) for c, s in shares.items()}
    srcs = {"gemini old100": lambda c: json.load(open(f"{base}/outputs_region_grounded/{c}.json"))["output"],
            "gemini new100": lambda c: json.load(open(f"{base}/run_all100_pinned/outputs_region_grounded/{c}.json"))["output"]}
    rng = np.random.RandomState(SEED)
    perms = np.array([derange(rng, len(cases)) for _ in range(N_PERM)])
    n = len(cases)
    print(f"orientation: {'MIRRORED (septal and lateral swapped)' if a.mirror else 'assumed (image right = septal)'}")
    print("| source | check | right / checkable | rate | shuffled chance [p5-p95] |")
    print("|---|---|---|---|---|")
    for name, get in srcs.items():
        texts = [get(c) for c in cases]
        sets = {"recall-only": [L.claimed_from(t, L.WORD_SECTORS) for t in texts],
                "two-sided": [L.claimed_from(t, L.STRICT_SECTORS) for t in texts]}
        verd = {"recall-only": L.verdict_recall, "two-sided": L.verdict_two_sided}
        for chk in ("recall-only", "two-sided"):
            M, C = np.zeros((n, n), bool), np.zeros((n, n), bool)
            for i in range(n):
                if not sets[chk][i]:
                    continue
                for j, cj in enumerate(cases):
                    if shares[cj] is not None:
                        C[i, j] = True
                        M[i, j] = verd[chk](sets[chk][i], shares[cj])
            d = np.arange(n)
            right, chkb = int(M[d, d].sum()), int(C[d, d].sum())
            rates = [M[d, p].sum() / C[d, p].sum() for p in perms if C[d, p].sum()]
            print(f"| {name} | {chk} | {right}/{chkb} | {right / chkb:.2f} | {np.mean(rates):.2f} [{np.percentile(rates, 5):.2f}-{np.percentile(rates, 95):.2f}] |")


if __name__ == "__main__":
    main()
