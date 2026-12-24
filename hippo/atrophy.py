"""Simulated hippocampal shrinkage: warp a real image and its label inwards along the label surface.

This is the cheap stand-in for the generator used in the smoke test, and a baseline for it.

Usage:
  python -m hippo.atrophy --data data.npz --select "ds=='Dryad' and sp=='train'" --k 6 --lo 0.15 --hi 0.9 --out shrink.npz
Add --label_only to shrink the label but leave the image unchanged (control experiment)."""
import argparse
import numpy as np
from scipy import ndimage as ndi
from .common import load, select, sdf


def warp(img, lab, delta, sw=3.0):
    """Move the label surface inwards by about `delta` voxels, image and label together.
    delta=0 returns the input unchanged."""
    m = lab > 0
    s = sdf(m)
    n = np.array(np.gradient(ndi.gaussian_filter(s, 1.0)))
    n /= np.linalg.norm(n, axis=0) + 1e-6
    disp = delta * np.exp(-(s / sw) ** 2) * n              # only near the surface
    co = np.indices(img.shape).astype(np.float32) + disp
    out = ndi.map_coordinates(img, co, order=1, mode="nearest")
    out[img == 0] = 0                                      # keep the zero padding
    sl = ndi.gaussian_filter(s, 0.5)                       # sub-voxel label surface
    t0 = np.sort(sl.ravel())[int(m.sum()) - 1]             # threshold that reproduces the label at delta=0
    lab2 = ndi.map_coordinates(sl, co, order=1, mode="nearest") - t0 - 1e-6 < 0
    return out, lab2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--select", required=True)
    ap.add_argument("--k", type=int, default=4); ap.add_argument("--lo", type=float, default=0.15)
    ap.add_argument("--hi", type=float, default=0.9); ap.add_argument("--out", required=True)
    ap.add_argument("--label_only", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    X, Y, M = load(a.data)
    rng = np.random.default_rng(a.seed)
    xs, ys, cs, rs = [], [], [], []
    for i in np.flatnonzero(select(M, a.select)):
        for _ in range(a.k):
            img = X[i].astype(np.float32)
            x2, y2 = warp(img, Y[i], rng.uniform(a.lo, a.hi))
            xs.append((img if a.label_only else x2).astype(np.float16)); ys.append(y2.astype(np.uint8))
            cs.append(M[i][2]); rs.append(y2.sum() / max(Y[i].sum(), 1))
    np.savez(a.out, X=np.array(xs), Y=np.array(ys), cid=np.array(cs), ratio=np.array(rs))
    print(len(xs), "pairs; volume ratio mean %.2f, range %.2f to %.2f" % (np.mean(rs), np.min(rs), np.max(rs)))


if __name__ == "__main__":
    main()
