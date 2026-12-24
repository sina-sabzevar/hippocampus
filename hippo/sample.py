"""Generate synthetic image and label pairs with the trained generator.

Full method (new shapes, then images):
  python -m hippo.sample --mask_ckpt runs/gen_mask.pt --image_ckpt runs/gen_image.pt --n 400 \
      --protocol HarP --diagnosis AD --volume 2000,3600 --styles HarP,Dryad --out runs/syn_ad.npz

Baseline without shape control (real training masks, new images):
  python -m hippo.sample --image_ckpt runs/gen_image.pt --real_masks "ds=='Dryad' and sp=='train'" --data data.npz \
      --n 400 --styles Dryad --out runs/syn_noshape.npz

--volume is a range in voxels (1 voxel = 1 mm3); each sample draws a target from it.
The run resumes: finished batches are kept in <out>.part.npz."""
import argparse, os
import numpy as np
import torch
from .common import (load, select, sdf_norm, index, largest_component, PROTOCOLS, DIAGNOSES, STYLES, IMG_SCALE,
                     LOGVOL_MEAN, LOGVOL_SD)
from .diffusion import sample
from .train_gen import build

SHAPE = (48, 64, 48)


def load_model(path, dev):
    s = torch.load(path, map_location=dev)
    m = build(s["stage"], s["base"]).to(dev); m.load_state_dict(s["ema"])
    m.no_protocol = bool(s.get("no_protocol", False)); return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask_ckpt", default=""); ap.add_argument("--image_ckpt", default="")
    ap.add_argument("--real_masks", default="", help="use real masks selected by this expression instead of the mask stage")
    ap.add_argument("--data", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=400); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--protocol", default=""); ap.add_argument("--diagnosis", default="")
    ap.add_argument("--volume", default="", help="lo,hi in voxels; empty = not steered")
    ap.add_argument("--styles", default="", help="comma separated; empty = not steered")
    ap.add_argument("--steps", type=int, default=50); ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    part = a.out + ".part.npz"
    Xs, Ys, tv, st = [], [], [], []
    if os.path.exists(part):
        P = np.load(part); Xs, Ys, tv, st = list(P["X"]), list(P["Y"]), list(P["target_volume"]), list(P["style"])
        rng = np.random.default_rng(a.seed + len(Ys)); torch.manual_seed(a.seed + len(Ys))
        print("resumed with", len(Ys), "samples")
    mask_model = load_model(a.mask_ckpt, dev) if a.mask_ckpt else None
    image_model = load_model(a.image_ckpt, dev) if a.image_ckpt else None
    real = None
    if a.real_masks:
        _, Y, M = load(a.data); real = Y[select(M, a.real_masks)]
    styles = [s for s in a.styles.split(",") if s]
    for s in styles: assert s in STYLES, f"unknown style {s}; choose from {STYLES}"
    while len(Ys) < a.n:
        b = min(a.bs, a.n - len(Ys))
        if real is not None:
            masks = real[rng.integers(0, len(real), b)] > 0; targets = masks.reshape(b, -1).sum(1).astype(float)
        else:
            if a.volume:
                lo, hi = [float(v) for v in a.volume.split(",")]; targets = rng.uniform(lo, hi, b)
                z = (np.log(targets) - LOGVOL_MEAN) / LOGVOL_SD; sc = np.stack([z, np.ones(b)], 1)
            else:
                targets = np.zeros(b); sc = np.zeros((b, 2))
            protocol = "" if mask_model.no_protocol else a.protocol   # a model trained without protocol cannot be steered by it
            classes = [torch.full((b,), index(PROTOCOLS, protocol), device=dev),
                       torch.full((b,), index(DIAGNOSES, a.diagnosis), device=dev)]
            with torch.autocast(dev, enabled=dev == "cuda"):
                s = sample(mask_model, (b, 1) + SHAPE, None, classes, torch.tensor(sc, dtype=torch.float32, device=dev),
                           [len(PROTOCOLS), len(DIAGNOSES)], a.steps, a.guidance, dev)
            masks = np.stack([largest_component(m) for m in (s[:, 0].cpu().numpy() < 0)])
        if image_model is not None:
            names = [styles[rng.integers(len(styles))] if styles else "" for _ in range(b)]
            cond = torch.tensor(np.stack([sdf_norm(m) for m in masks]))[:, None].to(dev)
            cls = [torch.tensor([index(STYLES, n) for n in names], device=dev)]
            with torch.autocast(dev, enabled=dev == "cuda"):
                x = sample(image_model, (b, 1) + SHAPE, cond, cls, None, [len(STYLES)], a.steps, a.guidance, dev)
            Xs += list((x[:, 0].cpu().numpy() * IMG_SCALE).astype(np.float16)); st += names
        else:
            st += [""] * b
        Ys += list(masks.astype(np.uint8)); tv += list(targets)
        np.savez(part + ".tmp.npz", X=np.array(Xs), Y=np.array(Ys), target_volume=np.array(tv), style=np.array(st))
        os.replace(part + ".tmp.npz", part)
        print(len(Ys), "/", a.n, flush=True)
    os.replace(part, a.out)
    v = np.array(Ys).reshape(len(Ys), -1).sum(1)
    print("saved", a.out, "| mean volume %.0f voxels" % v.mean())
    if a.volume and real is None:
        print("requested vs generated volume, correlation %.2f" % np.corrcoef(np.array(tv), v)[0, 1])


if __name__ == "__main__":
    main()
