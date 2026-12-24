"""Train one stage of the two-stage generator.

  mask stage:  noise -> hippocampus shape (as a distance map), steered by labelling protocol, diagnosis and volume
  image stage: noise + shape -> MRI crop, steered by scanner/dataset style

Usage:
  python -m hippo.train_gen --stage mask  --data data.npz --out runs --name gen_mask  --train "ds!='MSD'"
  python -m hippo.train_gen --stage image --data data.npz --out runs --name gen_image --train "ds!='MSD'"

Only cases of the training split are used. The run resumes from its checkpoint if interrupted."""
import argparse, copy, os, time
import numpy as np
import torch
from .common import (load, select, sdf_norm, index, style_of, PROTOCOLS, DIAGNOSES, STYLES, IMG_SCALE,
                     LOGVOL_MEAN, LOGVOL_SD)
from .diffusion import CondUNet, training_loss


def build(stage, base):
    if stage == "mask":
        return CondUNet(1, 1, base, classes=(len(PROTOCOLS), len(DIAGNOSES)), scalars=1)
    return CondUNet(2, 1, base, classes=(len(STYLES),))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["mask", "image"], required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--train", default="ds!='MSD'", help="expression over ds, sp, cid, subj, g (training split only)")
    ap.add_argument("--iters", type=int, default=20000); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--base", type=int, default=32); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--drop", type=float, default=0.15, help="chance of hiding each condition (for guidance)")
    ap.add_argument("--save_every", type=int, default=500); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--no_protocol", action="store_true", help="ablation: the mask stage never sees the labelling protocol")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ckpt = os.path.join(a.out, f"{a.name}.pt")
    if a.threads: torch.set_num_threads(a.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    X, Y, M = load(a.data)
    idx = np.flatnonzero(select(M, a.train) & (M[:, 1] == "train"))
    assert len(idx) > 0, "no training cases selected"
    S = torch.tensor(np.stack([sdf_norm(Y[i]) for i in idx]))[:, None]
    proto = torch.tensor([index(PROTOCOLS, M[i][0]) for i in idx])
    diag = torch.tensor([index(DIAGNOSES, M[i][4]) for i in idx])
    style = torch.tensor([index(STYLES, style_of(M[i][0], M[i][4])) for i in idx])
    vol = torch.tensor([(np.log(max(Y[i].sum(), 1)) - LOGVOL_MEAN) / LOGVOL_SD for i in idx], dtype=torch.float32)
    I = torch.tensor(X[idx].astype(np.float32))[:, None] / IMG_SCALE if a.stage == "image" else None
    net = build(a.stage, a.base).to(dev); ema = copy.deepcopy(net).requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    step = 0
    if os.path.exists(ckpt):
        s = torch.load(ckpt, map_location=dev)
        net.load_state_dict(s["net"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"]); step = s["step"]
        rng = np.random.default_rng(a.seed + step)
        print("resumed at step", step, flush=True)
    print(a.name, "| stage", a.stage, "| device", dev, "| cases", len(idx), flush=True)

    def save():
        torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step,
                        stage=a.stage, base=a.base, train=a.train, no_protocol=a.no_protocol), ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)

    t0 = time.time(); net.train()
    while step < a.iters:
        j = torch.tensor(rng.integers(0, len(idx), a.bs))
        hide = lambda: torch.tensor(rng.random(a.bs) < a.drop)
        if a.stage == "mask":
            x0, cond = S[j].to(dev), None
            p = torch.where(hide() | a.no_protocol, len(PROTOCOLS), proto[j]); d = torch.where(hide(), len(DIAGNOSES), diag[j])
            keep = (~hide()).float()
            classes, scalars = [p.to(dev), d.to(dev)], torch.stack([vol[j] * keep, keep], 1).to(dev)
        else:
            x0, cond = I[j].to(dev), S[j].to(dev)
            classes, scalars = [torch.where(hide(), len(STYLES), style[j]).to(dev)], None
        with torch.autocast(dev, enabled=dev == "cuda"):
            loss = training_loss(net, x0, cond, classes, scalars)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); step += 1
        with torch.no_grad():
            k = min(0.999, (1 + step) / (10 + step))
            for pe, pn in zip(ema.parameters(), net.parameters()): pe.lerp_(pn, 1 - k)
        if step % 100 == 0 or step == a.iters:
            print(step, "loss %.4f" % loss.item(), "%d s" % (time.time() - t0), flush=True)
        if step % a.save_every == 0 or step == a.iters: save()
    print("done", ckpt)


if __name__ == "__main__":
    main()
