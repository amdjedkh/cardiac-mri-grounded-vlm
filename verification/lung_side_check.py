"""
lung_side_check.py   (declared in experiments/EXPERIMENT_LOG.md, "lung-side check", before this script was written)

TRAIN cases only. Per case:
  - labelled slices = slices with any label > 0; mid slices = labelled[n//3 : n - n//3] (middle third)
  - per mid slice: LV centre = centroid of labels 1 + 2; ring = pixels 4 to 12 px (Euclidean) outside the union of
    labels 1-4 on that slice; left sector = ring pixels within 45 degrees of image-left from the LV centre,
    right sector = within 45 degrees of image-right (array as stored: columns left to right)
  - intensity = (value - p1) / (p99.5 - p1) with the percentiles of the whole volume of that case, clipped to 0-1
  - per case: mean over the mid slices of the sector mean (slices where a sector has no pixels are skipped)
Prints counts and the median of (left - right). No interpretation.

    python verification/lung_side_check.py
"""
import os
import sys
import numpy as np
import nibabel as nib
from scipy.ndimage import distance_transform_edt

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "splits"))
import config
from split_utils import load_split


def main():
    split = load_split()
    cases = sorted(split["train"])
    assert not set(cases) & set(split["test"])
    diffs, skipped = [], []
    for c in cases:
        img = np.asarray(nib.load(os.path.join(config.EMIDEC_ROOT, c, "Images", f"{c}.nii.gz")).dataobj).astype(float)
        msk = np.asarray(nib.load(os.path.join(config.EMIDEC_ROOT, c, "Contours", f"{c}.nii.gz")).dataobj).round().astype(int)
        lo, hi = np.percentile(img, [1, 99.5])
        norm = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
        ks = [k for k in range(img.shape[2]) if (msk[:, :, k] > 0).any()]
        n = len(ks)
        mid = ks[n // 3: n - n // 3]
        L, R = [], []
        yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
        for k in mid:
            m = msk[:, :, k]
            cy, cx = [a.mean() for a in np.nonzero(np.isin(m, (1, 2)))]
            d = distance_transform_edt(~np.isin(m, (1, 2, 3, 4)))
            ring = (d >= 4) & (d <= 12)
            dy, dx = yy - cy, xx - cx
            left = ring & (dx < 0) & (np.abs(dy) <= -dx)
            right = ring & (dx > 0) & (np.abs(dy) <= dx)
            if left.any() and right.any():
                L.append(norm[:, :, k][left].mean()); R.append(norm[:, :, k][right].mean())
        if not L:
            skipped.append(c); continue
        diffs.append(np.mean(L) - np.mean(R))
    diffs = np.array(diffs)
    print(f"train cases {len(cases)}; scored {len(diffs)}; skipped {skipped}")
    print("| measure | value |")
    print("|---|---|")
    print(f"| left darker (left - right < 0) | {(diffs < 0).sum()} |")
    print(f"| right darker (left - right > 0) | {(diffs > 0).sum()} |")
    print(f"| tie | {(diffs == 0).sum()} |")
    print(f"| median left - right (window units) | {np.median(diffs):+.4f} |")


if __name__ == "__main__":
    main()
