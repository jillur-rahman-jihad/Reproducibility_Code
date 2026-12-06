#!/usr/bin/env python3
"""
rv_loss_check.py - numerical checks of the moment-based radial variance loss
L_Rad = Var_r / (rbar^2 + eps), exactly as defined in Eqs. (3)-(7) of the manuscript.

Part 1  L_Rad for binary test shapes (512 x 512) and the closed form for annuli.
Part 2  Optimisation on a 28 x 28 grid (the Mask R-CNN mask-head resolution):
        free per-pixel logits are optimised for  mean BCE(target disk) + lambda * L_Rad
        and for L_Rad alone, from (a) the target and (b) a random start.
        This isolates the fixed point of the objective itself (no network capacity limit).
Part 3  Gradient balance at the ground-truth disk: the lambda above which the
        regulariser can lower the centre probability against BCE.
"""
import math
import numpy as np
import torch

EPS = 1e-6
torch.manual_seed(0)


def l_rad(m, eps=EPS):
    """m: (H, W) tensor of mask probabilities or 0/1 values."""
    h, w = m.shape
    yy, xx = torch.meshgrid(torch.arange(h, dtype=m.dtype), torch.arange(w, dtype=m.dtype), indexing="ij")
    s = m.sum() + eps
    cx, cy = (m * xx).sum() / s, (m * yy).sum() / s
    r = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2 + 1e-12)
    rbar = (m * r).sum() / s
    var = (m * (r - rbar) ** 2).sum() / s
    return var / (rbar ** 2 + eps)


# --------------------------------------------------------------------- part 1
def grid(n=512):
    c = (n - 1) / 2
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    return xx - c, yy - c


def shapes(n=512, R=180):
    x, y = grid(n)
    r = np.hypot(x, y)
    th = np.arctan2(y, x)
    out = {}
    out["Filled disk"] = r <= R
    for k in (1.5, 2, 3):
        a = R * math.sqrt(k)
        b = R / math.sqrt(k)
        out[f"Ellipse, aspect {k:g}:1"] = (x / a) ** 2 + (y / b) ** 2 <= 1
    s = R * math.sqrt(math.pi) / 2
    out["Square (same area)"] = (abs(x) <= s) & (abs(y) <= s)
    out["Wavy boundary, r = R(1 + 0.15 cos 6θ)"] = r <= R * (1 + 0.15 * np.cos(6 * th))
    out["Disk with a notch (15% of radius)"] = (r <= R) & ~((abs(th) < 0.35) & (r > 0.85 * R))
    out["Half disk"] = (r <= R) & (y >= 0)
    out["Two separate disks"] = (np.hypot(x - 110, y) <= 90) | (np.hypot(x + 110, y) <= 90)
    out["Bow-tie (two opposite quarter sectors)"] = (r <= R) & (np.cos(2 * th) >= 0) & (abs(np.sin(th)) <= abs(np.cos(th)))
    for k in (0.5, 0.8, 0.95):
        out[f"Annulus, inner radius {k:g}R"] = (r <= R) & (r >= k * R)
    sig = 50.0
    out["Soft Gaussian blob (radially decreasing)"] = np.exp(-r ** 2 / (2 * sig ** 2))
    out["Soft disk, sigmoid edge (width 3 px)"] = 1 / (1 + np.exp((r - R) / 3))
    return out


def annulus_closed_form(k):
    # radius density ~ r on [kR, R]; returns Var/mean^2
    R = 1.0
    a = k * R
    m1 = (2 / 3) * (R ** 3 - a ** 3) / (R ** 2 - a ** 2)
    m2 = (R ** 2 + a ** 2) / 2
    return (m2 - m1 ** 2) / m1 ** 2


print("PART 1: L_Rad for test shapes (512 x 512)")
part1 = []
for name, arr in shapes().items():
    val = l_rad(torch.tensor(arr, dtype=torch.float64)).item()
    part1.append((name, val))
    extra = ""
    if name.startswith("Annulus"):
        k = float(name.split()[-1][:-1])
        extra = f"   closed form {annulus_closed_form(k):.4f}"
    print(f"  {name:45s} {val:.4f}{extra}")
print(f"  theoretical filled disk = 1/8 = {1/8:.4f}; Gaussian = (4-pi)/pi = {(4-math.pi)/math.pi:.4f}")

# --------------------------------------------------------------------- part 2
N = 28
yy, xx = torch.meshgrid(torch.arange(N, dtype=torch.float64), torch.arange(N, dtype=torch.float64), indexing="ij")
c = (N - 1) / 2
rr = torch.sqrt((xx - c) ** 2 + (yy - c) ** 2)
RT = 11.0
target = (rr <= RT).double()
bce = torch.nn.BCEWithLogitsLoss()


def run(lam, start, bce_on=True, steps=3000, lr=0.05):
    if start == "target":
        logit = (target * 8 - 4).clone()
    else:
        logit = torch.randn(N, N, dtype=torch.float64) * 0.5
    logit.requires_grad_(True)
    opt = torch.optim.Adam([logit], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        p = torch.sigmoid(logit)
        loss = lam * l_rad(p)
        if bce_on:
            loss = loss + bce(logit, target)
        loss.backward()
        opt.step()
    p = torch.sigmoid(logit).detach()
    pb = (p > 0.5).double()
    inter = (pb * target).sum().item()
    union = ((pb + target) > 0).sum().item()
    area = pb.sum().item()
    centre = p[(rr <= 2)].mean().item()
    inner = p[(rr <= RT - 2)].min().item()
    deq = 2 * math.sqrt(area / math.pi) if area else 0.0
    return dict(L=l_rad(p).item(), IoU=inter / union if union else 0, centre=centre, inner_min=inner,
                d_eq=deq, d_true=2 * math.sqrt(target.sum().item() / math.pi)), p


print("\nPART 2: optimisation on a 28 x 28 grid, target = disk of radius 11 px")
part2 = []
for start in ("target", "random"):
    for lam in (0, 0.01, 0.1, 1.0, 2.5, 10.0, 100.0):
        res, p = run(lam, start)
        part2.append(("BCE + λ L_Rad", lam, start, res))
        print(f"  start={start:6s} lambda={lam:<6g} L={res['L']:.4f} IoU={res['IoU']:.3f} "
              f"centre p={res['centre']:.3f} min inner p={res['inner_min']:.3f} "
              f"d_eq={res['d_eq']:.2f}/{res['d_true']:.2f}")
    res, p_alone = run(1.0, start, bce_on=False)
    part2.append(("L_Rad alone", None, start, res))
    print(f"  start={start:6s} L_Rad ALONE      L={res['L']:.4f} IoU={res['IoU']:.3f} "
          f"centre p={res['centre']:.3f} min inner p={res['inner_min']:.3f} d_eq={res['d_eq']:.2f}")
    np.save(f"/home/claude/rv_loss_check/alone_{start}.npy", p_alone.numpy())

# --------------------------------------------------------------------- part 3
print("\nPART 3: gradient balance at the ground-truth disk")
logit = (target * 8 - 4).clone().requires_grad_(True)
p = torch.sigmoid(logit)
g_rad = torch.autograd.grad(l_rad(p), logit)[0]
logit2 = (target * 8 - 4).clone().requires_grad_(True)
g_bce = torch.autograd.grad(bce(logit2, target), logit2)[0]
ci = int(round(c))
ratio = (g_bce[ci, ci].abs() / g_rad[ci, ci].abs()).item()
print(f"  dL_Rad/dlogit at centre {g_rad[ci, ci].item():+.3e} (positive = pushes centre DOWN)")
print(f"  dBCE/dlogit at centre   {g_bce[ci, ci].item():+.3e}")
# with probabilities, compare in probability space
pm = target.clone().requires_grad_(True)
gp = torch.autograd.grad(l_rad(pm), pm)[0]
print(f"  dL_Rad/dM at centre (M = target) {gp[ci, ci].item():+.4e}; at edge {gp[ci, ci + 11].item():+.4e}")
coverage = target.mean().item()
print(f"  mask coverage of the 28x28 RoI = {coverage:.3f}")
print(f"  BCE per-pixel pull on a probability: 1/(N p) ~ {1/(N*N):.3e} * 1/p ; "
      f"L_Rad push at centre: {gp[ci, ci].item():.3e} * lambda")
lam_star = (1 / (N * N)) / gp[ci, ci].item()
print(f"  -> regulariser can beat BCE at the centre only if lambda > ~{lam_star:.2f} "
      f"(probability space, p ~ 1)")
