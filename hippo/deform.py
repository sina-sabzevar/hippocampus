"""Baseline: volume change by a divergence-driven diffeomorphic deformation, in the style of BrainAug
(Hossain et al., arXiv 2611.31524), reduced to a single structure.

A log-volume change is drawn for the hippocampus, written into a divergence field that is balanced by the
surrounding tissue, turned into a velocity field by solving a Poisson equation, and integrated to a smooth
invertible deformation that is applied to image and label together. No generative model is involved.

Usage:
  python -m hippo.deform --data data.npz --select "ds=='Dryad' and sp=='train'" --k 6 --out deform.npz
      default: symmetric changes, z = c*tanh(gamma*u/c), u ~ N(0,1), as in the paper (gamma 0.25, c 0.6)
  ... --shrink 0.05,0.6     shrinkage only: log-volume change drawn uniformly from -0.6 to -0.05"""
import argparse
import numpy as np
from scipy import ndimage as ndi
from .common import load, select

PAD, STEPS = 16, 7


def velocity(f):
    """Curl-free velocity field v with div v = f (zero-mean f), solved in the Fourier domain on a padded grid."""
    fp = np.pad(f, PAD)
    k = np.meshgrid(*[2 * np.pi * np.fft.fftfreq(n) for n in fp.shape], indexing="ij")
    k2 = sum(x ** 2 for x in k); k2[0, 0, 0] = 1
    psi_hat = -np.fft.fftn(fp) / k2; psi_hat[0, 0, 0] = 0
    v = [np.real(np.fft.ifftn(1j * x * psi_hat)) for x in k]
    return np.stack(v)[:, PAD:-PAD, PAD:-PAD, PAD:-PAD].astype(np.float32)


def integrate(v):
    """Displacement of exp(v) by scaling and squaring."""
    d = v / 2 ** STEPS
    grid = np.indices(v.shape[1:]).astype(np.float32)
    for _ in range(STEPS):
        d = d + np.stack([ndi.map_coordinates(d[c], grid + d, order=1, mode="nearest") for c in range(3)])
    return d


def deform(img, lab, z, rng, noise=0.08, gain=1.0):
    """Change the label volume by about exp(z); returns warped image, warped label and the realised log ratio."""
    m = lab > 0
    tissue = (img != 0) & ~m
    eps = ndi.zoom(rng.normal(0, noise, [s // 8 + 1 for s in img.shape]), 8, order=1)[:img.shape[0], :img.shape[1], :img.shape[2]]
    f = np.zeros(img.shape, np.float32)
    f[m] = gain * z + eps[m]
    f[tissue] = -f[m].sum() / max(tissue.sum(), 1)          # surrounding tissue balances the change
    d = integrate(-velocity(f))                              # pull-back deformation exp(-v)
    co = np.indices(img.shape).astype(np.float32) + d
    out = ndi.map_coordinates(img, co, order=1, mode="nearest"); out[img == 0] = 0
    lab2 = ndi.map_coordinates(m.astype(np.float32), co, order=1, mode="constant") > 0.5
    return out, lab2, float(np.log(max(lab2.sum(), 1) / max(m.sum(), 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--select", required=True)
    ap.add_argument("--k", type=int, default=6); ap.add_argument("--out", required=True)
    ap.add_argument("--gamma", type=float, default=0.25); ap.add_argument("--c", type=float, default=0.6)
    ap.add_argument("--shrink", default="", help="lo,hi of the log-volume reduction; empty = symmetric changes")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    X, Y, M = load(a.data); rng = np.random.default_rng(a.seed)
    xs, ys, cs, zs, rs = [], [], [], [], []
    for i in np.flatnonzero(select(M, a.select)):
        img = X[i].astype(np.float32)
        # one calibration per case, as in the paper: realised change per unit of prescribed change (gain 1 to 2)
        _, _, r = deform(img, Y[i], -0.3, rng, noise=0)
        gain = float(np.clip(-0.3 / min(r, -1e-3), 1, 2))
        for _ in range(a.k):
            if a.shrink:
                lo, hi = [float(v) for v in a.shrink.split(",")]; z = -rng.uniform(lo, hi)
            else:
                z = a.c * np.tanh(a.gamma * rng.normal() / a.c)
            x2, y2, r = deform(img, Y[i], z, rng, gain=gain)
            xs.append(x2.astype(np.float16)); ys.append(y2.astype(np.uint8)); cs.append(M[i][2]); zs.append(z); rs.append(r)
    np.savez(a.out, X=np.array(xs), Y=np.array(ys), cid=np.array(cs), requested=np.array(zs), realised=np.array(rs))
    rs, zs = np.exp(rs), np.array(zs)
    print(len(xs), "pairs; volume ratio mean %.2f, range %.2f to %.2f; requested vs realised correlation %.2f"
          % (rs.mean(), rs.min(), rs.max(), np.corrcoef(zs, np.log(rs))[0, 1]))


if __name__ == "__main__":
    main()
