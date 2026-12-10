"""
make_orientation_crops.py

For a few TRAIN cases: every slice that has a myocardium label (EMIDEC labels 2, 3, 4), one row per case,
a 140 x 140 pixel crop centred on the LV (centroid of labels 1 + 2 on that slice), clamped at the image border,
upscaled 3x (nearest). Array exactly as stored: axis0 = rows (row 0 at top), axis1 = columns, no flip, no transpose.
One grey window per case (1st to 99.5th percentile of the whole volume) used for all its slices.
Titles show only case ID and slice index; no anatomical labels. Where the image is narrower than 140 px
the crop is the full width and is padded with black on the right/bottom to keep panels equal.

    python verification/make_orientation_crops.py [out.png]   (EMIDEC root from config.EMIDEC_ROOT)
"""
import os
import sys
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "splits"))
import config
from split_utils import load_split

CASES = ["Case_N006", "Case_P003", "Case_P010", "Case_P026", "Case_P053", "Case_P082"]
CROP, SCALE = 140, 3


def window(c, n, size=CROP):
    s = min(size, n)
    return int(np.clip(int(round(c)) - s // 2, 0, n - s)), s


def main(out):
    split = load_split()
    assert all(c in split["train"] and c not in split["test"] for c in CASES), "train cases only"
    root = config.EMIDEC_ROOT
    data = []
    for c in CASES:
        img = np.asarray(nib.load(os.path.join(root, c, "Images", f"{c}.nii.gz")).dataobj).astype(float)
        msk = np.asarray(nib.load(os.path.join(root, c, "Contours", f"{c}.nii.gz")).dataobj).round().astype(int)
        ks = [k for k in range(img.shape[2]) if np.isin(msk[:, :, k], (2, 3, 4)).any()]
        data.append((c, img, msk, ks))
    ncol = max(len(d[3]) for d in data)
    fig, axes = plt.subplots(len(data), ncol, figsize=(1.9 * ncol, 2.1 * len(data)), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for r, (c, img, msk, ks) in enumerate(data):
        lo, hi = np.percentile(img, [1, 99.5])
        for j, k in enumerate(ks):
            rr, cc = np.nonzero(np.isin(msk[:, :, k], (1, 2)))
            r0, h = window(rr.mean(), img.shape[0])
            c0, w = window(cc.mean(), img.shape[1])
            tile = np.zeros((CROP, CROP))
            tile[:h, :w] = np.clip((img[r0:r0 + h, c0:c0 + w, k] - lo) / max(hi - lo, 1e-6), 0, 1)
            ax = axes[r, j]
            ax.imshow(np.kron(tile, np.ones((SCALE, SCALE))), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(f"{c} slice {k}", fontsize=6)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("wrote", out, [(d[0], d[3]) for d in data])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO_ROOT, "verification", "orientation_crops.png"))
