"""Small conditional 3D diffusion model (v-prediction, cosine schedule, DDIM sampling)."""
import math
import torch, torch.nn as nn, torch.nn.functional as F


def time_embedding(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Res(nn.Module):
    def __init__(self, i, o, e):
        super().__init__()
        self.n1 = nn.GroupNorm(8, i); self.c1 = nn.Conv3d(i, o, 3, padding=1); self.e = nn.Linear(e, o)
        self.n2 = nn.GroupNorm(8, o); self.c2 = nn.Conv3d(o, o, 3, padding=1)
        self.skip = nn.Conv3d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x))) + self.e(emb)[:, :, None, None, None]
        return self.c2(F.silu(self.n2(h))) + self.skip(x)


class Attn(nn.Module):
    def __init__(self, c):
        super().__init__(); self.n = nn.GroupNorm(8, c); self.a = nn.MultiheadAttention(c, 4, batch_first=True)

    def forward(self, x):
        B, C = x.shape[:2]; h = self.n(x).flatten(2).transpose(1, 2)
        return x + self.a(h, h, h, need_weights=False)[0].transpose(1, 2).reshape(x.shape)


class CondUNet(nn.Module):
    """U-Net with a time embedding, any number of class conditions and optional scalar conditions.

    classes: list of class counts. Index == count means 'not given' (used for classifier-free guidance).
    scalars: number of scalar conditions; each is passed as (value, given-flag)."""

    def __init__(self, cin, cout, base=32, mults=(1, 2, 4), classes=(), scalars=0):
        super().__init__()
        e = base * 4; self.base = base
        self.t = nn.Sequential(nn.Linear(base, e), nn.SiLU(), nn.Linear(e, e))
        self.cls = nn.ModuleList([nn.Embedding(n + 1, e) for n in classes])
        self.sc = nn.Sequential(nn.Linear(2 * scalars, e), nn.SiLU(), nn.Linear(e, e)) if scalars else None
        ch = [base * m for m in mults]
        self.inp = nn.Conv3d(cin, ch[0], 3, padding=1)
        self.down = nn.ModuleList(); self.pool = nn.ModuleList(); c = ch[0]
        for k, o in enumerate(ch):
            self.down.append(nn.ModuleList([Res(c, o, e), Res(o, o, e)])); c = o
            self.pool.append(nn.Conv3d(c, c, 3, stride=2, padding=1) if k < len(ch) - 1 else nn.Identity())
        self.mid1 = Res(c, c, e); self.att = Attn(c); self.mid2 = Res(c, c, e)
        self.up = nn.ModuleList(); self.ups = nn.ModuleList()
        for k in reversed(range(len(ch))):
            self.up.append(nn.ModuleList([Res(c + ch[k], ch[k], e), Res(ch[k], ch[k], e)])); c = ch[k]
            self.ups.append(nn.Conv3d(c, c, 3, padding=1) if k > 0 else nn.Identity())
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv3d(c, cout, 3, padding=1))

    def forward(self, x, t, classes=(), scalars=None):
        emb = self.t(time_embedding(t, self.base))
        for m, c in zip(self.cls, classes): emb = emb + m(c)
        if self.sc is not None: emb = emb + self.sc(scalars)
        h = self.inp(x); skips = []
        for (r1, r2), p in zip(self.down, self.pool):
            h = r2(r1(h, emb), emb); skips.append(h); h = p(h)
        h = self.mid2(self.att(self.mid1(h, emb)), emb)
        for k, ((r1, r2), u) in enumerate(zip(self.up, self.ups)):
            s = skips.pop()
            if h.shape[2:] != s.shape[2:]: h = F.interpolate(h, size=s.shape[2:], mode="nearest")
            h = r2(r1(torch.cat([h, s], 1), emb), emb)
            if k < len(self.up) - 1: h = u(h)
        return self.out(h)


T = 1000


def alpha_bar(dev):
    s = 0.008; x = torch.linspace(0, T, T + 1, device=dev)
    f = torch.cos((x / T + s) / (1 + s) * math.pi / 2) ** 2
    return (f[1:] / f[0]).clamp(1e-5, 0.9999)


def training_loss(model, x0, cond_in, classes, scalars):
    """cond_in: extra input channels (or None). Returns the v-prediction loss."""
    ab = alpha_bar(x0.device); t = torch.randint(0, T, (x0.shape[0],), device=x0.device)
    a, s = ab[t].sqrt()[:, None, None, None, None], (1 - ab[t]).sqrt()[:, None, None, None, None]
    eps = torch.randn_like(x0); xt = a * x0 + s * eps
    inp = xt if cond_in is None else torch.cat([xt, cond_in], 1)
    return F.mse_loss(model(inp, t, classes, scalars).float(), a * eps - s * x0)


@torch.no_grad()
def sample(model, shape, cond_in, classes, scalars, null_classes, steps=50, guidance=2.0, dev="cpu"):
    """DDIM sampling with classifier-free guidance. null_classes: the 'not given' index of every class condition."""
    ab = alpha_bar(dev); x = torch.randn(shape, device=dev)
    ts = torch.linspace(T - 1, 0, steps, device=dev).long()
    unc = [torch.full_like(c, n) for c, n in zip(classes, null_classes)]
    usc = torch.zeros_like(scalars) if scalars is not None else None
    for i, t in enumerate(ts):
        tt = t.repeat(shape[0]); inp = x if cond_in is None else torch.cat([x, cond_in], 1)
        v = model(inp, tt, classes, scalars).float()
        if guidance != 1.0:
            vu = model(inp, tt, unc, usc).float(); v = vu + guidance * (v - vu)
        a, s = ab[t].sqrt(), (1 - ab[t]).sqrt()
        x0, eps = a * x - s * v, s * x + a * v
        if i == steps - 1: return x0
        ap = ab[ts[i + 1]]; x = ap.sqrt() * x0 + (1 - ap).sqrt() * eps
