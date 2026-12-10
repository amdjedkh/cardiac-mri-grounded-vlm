"""
slice_order_check.py

For all TRAIN cases: LV cavity (label 1) area in voxels per slice, over the labelled slices (any label > 0).
  - high end vs low end: mean cavity area of the last 2 vs the first 2 labelled slices (cases with < 4 labelled
    slices are counted separately; equal means are counted as ties)
  - Spearman correlation between slice index and cavity area per case, then the median over cases
    (cases whose areas are constant have no correlation and are counted separately)
Prints counts only; no interpretation.

    python verification/slice_order_check.py
"""
import os
import sys
import numpy as np
import nibabel as nib
from scipy.stats import spearmanr

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "splits"))
import config
from split_utils import load_split


def main():
    split = load_split()
    cases = sorted(split["train"])
    assert not set(cases) & set(split["test"])
    high = low = tie = short = 0
    rhos, constant = [], 0
    for c in cases:
        msk = np.asarray(nib.load(os.path.join(config.EMIDEC_ROOT, c, "Contours", f"{c}.nii.gz")).dataobj).round().astype(int)
        ks = [k for k in range(msk.shape[2]) if (msk[:, :, k] > 0).any()]
        area = np.array([(msk[:, :, k] == 1).sum() for k in ks], dtype=float)
        if len(ks) >= 4:
            a, b = area[:2].mean(), area[-2:].mean()
            if b > a: high += 1
            elif a > b: low += 1
            else: tie += 1
        else:
            short += 1
        if len(ks) >= 3 and area.std() > 0:
            rhos.append(spearmanr(ks, area)[0])
        else:
            constant += 1
    rhos = np.array(rhos)
    print(f"train cases: {len(cases)}")
    print("| measure | value |")
    print("|---|---|")
    print(f"| larger cavity at high-index end (last 2 > first 2 labelled slices) | {high} |")
    print(f"| larger cavity at low-index end (first 2 > last 2) | {low} |")
    print(f"| equal | {tie} |")
    print(f"| fewer than 4 labelled slices (not compared) | {short} |")
    print(f"| cases with a Spearman value | {len(rhos)} (no value: {constant}) |")
    print(f"| median Spearman (slice index vs cavity area) | {np.median(rhos):+.3f} |")
    print(f"| Spearman > 0 / < 0 / = 0 | {(rhos > 0).sum()} / {(rhos < 0).sum()} / {(rhos == 0).sum()} |")


if __name__ == "__main__":
    main()
