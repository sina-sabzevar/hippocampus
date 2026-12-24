"""Train a 3D U-Net segmenter on a chosen set of cases and test it on all validation and test cases.

Usage:
  python -m hippo.seg --data data.npz --out runs --name dryad_s0 --train "ds=='Dryad' and sp=='train'" --seed 0
  ... --extra shrink.npz          half of every batch then comes from the extra (synthetic) pairs

The run resumes from its checkpoint if interrupted and is skipped if its result file exists.
Result: <out>/res_<name>.csv with one row per test case (Dice, HD95 in mm, predicted and true volume)."""
import argparse, csv, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy import ndimage as ndi
from .common import load, select


def block(i, o):
    return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.InstanceNorm3d(o, affine=True), nn.LeakyReLU(0.01, True),
                         nn.Conv3d(o, o, 3, padding=1), nn.InstanceNorm3d(o, affine=True), nn.LeakyReLU(0.01, True))


class UNet(nn.Module):
    def __init__(self, c=32, levels=4):
        super().__init__()
        ch = [c * 2 ** k for k in range(levels)]
        self.enc = nn.ModuleList([block(1 if k == 0 else ch[k - 1], ch[k]) for k in range(levels)])
        self.up = nn.ModuleList([nn.ConvTranspose3d(ch[k + 1], ch[k], 2, 2) for k in range(levels - 1)])
        self.dec = nn.ModuleList([block(2 * ch[k], ch[k]) for k in range(levels - 1)])
        self.out = nn.Conv3d(c, 1, 1)

    def forward(self, x):
        skips = []
        for k, e in enumerate(self.enc):
            x = e(x if k == 0 else F.max_pool3d(x, 2))
            skips.append(x)
        for k in reversed(range(len(self.up))):
            x = self.dec[k](torch.cat([self.up[k](x), skips[k]], 1))
        return self.out(x)


def augment(x, y, rng, scale_lo=0.9):
    """Random rotation (+-10 degrees), scaling, shift, brightness, contrast, gamma and noise."""
    B = x.shape[0]
    th = torch.zeros(B, 3, 4, device=x.device)
    for b in range(B):
        ang = rng.uniform(-0.17, 0.17, 3); sc = rng.uniform(scale_lo, 1.1)
        (cx, cy, cz), (sx, sy, sz) = np.cos(ang), np.sin(ang)
        R = (np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
             @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]))
        th[b, :, :3] = torch.tensor(R / sc, dtype=torch.float32)
        th[b, :, 3] = torch.tensor(rng.uniform(-0.1, 0.1, 3), dtype=torch.float32)
    grid = F.affine_grid(th, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y = (F.grid_sample(y, grid, mode="bilinear", padding_mode="zeros", align_corners=False) > 0.5).float()
    bg = x == 0
    for b in range(B):
        x[b] = x[b] * rng.uniform(0.8, 1.2) + rng.uniform(-0.2, 0.2)
        if rng.random() < 0.5:
            lo, hi = x[b].min(), x[b].max()
            x[b] = ((x[b] - lo) / (hi - lo + 1e-6)) ** rng.uniform(0.7, 1.5) * (hi - lo) + lo
        x[b] += torch.randn_like(x[b]) * rng.uniform(0, 0.1)
    x[bg] = 0
    return x, y


def hd95(p, y):
    """95th percentile symmetric surface distance in voxels (= mm at 1 mm spacing)."""
    if p.sum() == 0 or y.sum() == 0:
        return float("nan")
    sp, sy = p & ~ndi.binary_erosion(p), y & ~ndi.binary_erosion(y)
    d = np.concatenate([ndi.distance_transform_edt(~sy)[sp], ndi.distance_transform_edt(~sp)[sy]])
    return float(np.percentile(d, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--train", required=True, help="expression over ds, sp, cid, subj, g")
    ap.add_argument("--extra", default="", help="npz of extra training pairs (X, Y, optional cid); comma separated")
    ap.add_argument("--iters", type=int, default=6000); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--ch", type=int, default=32); ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noaug", action="store_true"); ap.add_argument("--scale_lo", type=float, default=0.9)
    ap.add_argument("--save_every", type=int, default=500); ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res, ckpt = os.path.join(a.out, f"res_{a.name}.csv"), os.path.join(a.out, f"seg_{a.name}.pt")
    if os.path.exists(res):
        print(a.name, "already done, skipping"); return
    if a.threads: torch.set_num_threads(a.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    X, Y, M = load(a.data)
    tr = select(M, a.train); te = M[:, 1] != "train"
    assert tr.sum() > 0, "no training cases selected"
    assert not (tr & te).any(), "training selection includes validation or test cases"
    Xtr = torch.tensor(X[tr].astype(np.float32))[:, None]; Ytr = torch.tensor(Y[tr].astype(np.float32))[:, None]
    Xe = None
    if a.extra:
        xs, ys = [], []
        for p in a.extra.split(","):
            E = np.load(p)
            keep = np.isin(E["cid"], M[tr, 2]) if "cid" in E.files else np.ones(len(E["X"]), bool)
            xs.append(E["X"][keep]); ys.append(E["Y"][keep])
        Xe = torch.tensor(np.concatenate(xs).astype(np.float32))[:, None]
        Ye = torch.tensor(np.concatenate(ys).astype(np.float32))[:, None]
    print(a.name, "| device", dev, "| real", len(Xtr), "| extra", 0 if Xe is None else len(Xe), flush=True)
    net = UNet(a.ch, a.levels).to(dev)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.iters, pct_start=0.1)
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    step = 0
    if os.path.exists(ckpt):
        s = torch.load(ckpt, map_location=dev)
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"]); step = s["step"]
        rng = np.random.default_rng(a.seed + step)
        print("resumed at step", step, flush=True)
    t0 = time.time(); net.train()
    while step < a.iters:
        if Xe is not None:
            i1 = rng.integers(0, len(Xtr), a.bs // 2); i2 = rng.integers(0, len(Xe), a.bs - a.bs // 2)
            x, y = torch.cat([Xtr[i1], Xe[i2]]), torch.cat([Ytr[i1], Ye[i2]])
        else:
            i = rng.integers(0, len(Xtr), a.bs); x, y = Xtr[i], Ytr[i]
        x, y = x.to(dev), y.to(dev)
        if not a.noaug: x, y = augment(x, y, rng, a.scale_lo)
        with torch.autocast(dev, enabled=dev == "cuda"):
            p = net(x)
        p = p.float(); pr = torch.sigmoid(p)
        dice = 1 - (2 * (pr * y).sum((1, 2, 3, 4)) + 1) / (pr.sum((1, 2, 3, 4)) + y.sum((1, 2, 3, 4)) + 1)
        loss = dice.mean() + F.binary_cross_entropy_with_logits(p, y)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); step += 1
        if step % 100 == 0 or step == a.iters:
            print(step, "loss %.4f" % loss.item(), "%d s" % (time.time() - t0), flush=True)
        if step % a.save_every == 0 and step < a.iters:
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step), ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
    net.eval(); rows = []
    with torch.no_grad():
        idx = np.flatnonzero(te)
        for s in range(0, len(idx), 16):
            j = idx[s:s + 16]
            with torch.autocast(dev, enabled=dev == "cuda"):
                p = net(torch.tensor(X[j].astype(np.float32))[:, None].to(dev))
            p = (p.float() > 0).cpu().numpy()[:, 0]
            for k, jj in enumerate(j):
                y = Y[jj] > 0
                d = 2 * (p[k] & y).sum() / (p[k].sum() + y.sum() + 1e-6)
                rows.append((M[jj][0], M[jj][1], M[jj][2], M[jj][4], round(float(d), 4), round(hd95(p[k], y), 3), int(p[k].sum()), int(y.sum())))
    with open(res + ".tmp", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["ds", "sp", "cid", "g", "dice", "hd95", "pv", "tv"]); w.writerows(rows)
    os.replace(res + ".tmp", res)
    torch.save(dict(net=net.state_dict(), step=step), ckpt)
    for d in ["HarP", "Dryad", "CC359", "MSD"]:
        v = [r[4] for r in rows if r[0] == d]
        if v: print(a.name, d, "Dice %.3f" % np.mean(v), flush=True)


if __name__ == "__main__":
    main()
