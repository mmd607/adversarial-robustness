"""Certificates for dense ReLU networks: lower bounds on min_j (z_y - z_j) over the whole perturbation box.

    ibp     interval bound propagation: cheap and loose
    crown   linear relaxation of every ReLU, bounds propagated backwards (Zhang et al. 2018); never looser here because
            its layer bounds are intersected with the interval ones
    exact   mixed-integer programme with one binary per undecided ReLU (Tjeng et al. 2019), solved by HiGHS: the truth

For every input:  ibp <= crown <= exact <= margin found by any attack.  The test suite and the benchmark both check it.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def box(x, eps, dtype=torch.float64):
    x = x.flatten(1).to(dtype)
    return (x - eps).clamp(min=0), (x + eps).clamp(max=1)


def spec(y, k=10, dtype=torch.float64):
    """(B, k, k): row j computes z_y - z_j."""
    I = torch.eye(k, dtype=dtype, device=y.device)
    return I[y][:, None] - I[None]


def _concretise(A, c, lo, hi):
    return (A.clamp(min=0) * lo[:, None]).sum(-1) + (A.clamp(max=0) * hi[:, None]).sum(-1) + c


def ibp_layers(L, lo, hi):
    """Pre-activation bounds of every layer."""
    out = []
    for i, (W, b) in enumerate(L):
        if i:
            lo, hi = lo.clamp(min=0), hi.clamp(min=0)
        m, r = (lo + hi) / 2 @ W.T + b, (hi - lo) / 2 @ W.abs().T
        lo, hi = m - r, m + r
        out.append((lo, hi))
    return out


def _backward(L, C, pre, lo, hi):
    """Lower bound of C (W_n relu(...) + b_n) given bounds `pre` on the activations of the earlier layers."""
    W, b = L[-1]
    A, c = C @ W, C @ b
    for (W, b), (l, u) in zip(reversed(L[:-1]), reversed(pre)):
        s = torch.where(l >= 0, 1.0, torch.where(u <= 0, 0.0, u / (u - l).clamp(min=1e-12)))        # upper line slope
        t = torch.where((l < 0) & (u > 0), -s * l, 0.0)                                                # its intercept
        a = torch.where(l >= 0, 1.0, torch.where(u <= 0, 0.0, (u > -l).to(l.dtype)))                      # lower line slope
        P, N = A.clamp(min=0), A.clamp(max=0)
        c = c + (N * t[:, None]).sum(-1)
        A = P * a[:, None] + N * s[:, None]
        c = c + A @ b
        A = A @ W
    return _concretise(A, c, lo, hi)


def crown_layers(L, lo, hi):
    pre = []
    for i, (ilo, ihi) in enumerate(ibp_layers(L, lo, hi)[:-1]):
        if i:
            I = torch.eye(L[i][0].shape[0], dtype=lo.dtype, device=lo.device).expand(len(lo), -1, -1)
            ilo = torch.maximum(ilo, _backward(L[:i + 1], I, pre, lo, hi))
            ihi = torch.minimum(ihi, -_backward(L[:i + 1], -I, pre, lo, hi))
        pre.append((ilo, ihi))
    return pre


def _worst(v, y):
    return v.scatter(1, y[:, None], float("inf")).min(1).values


def ibp(L, x, y, eps):
    lo, hi = box(x, eps, L[0][0].dtype)
    pre = ibp_layers(L, lo, hi)[:-1]
    l, u = (pre[-1][0].clamp(min=0), pre[-1][1].clamp(min=0)) if pre else (lo, hi)
    C = spec(y, len(L[-1][1]), lo.dtype)
    return _worst(_concretise(C @ L[-1][0], C @ L[-1][1], l, u), y)


def crown(L, x, y, eps, chunk=16):
    """Chunked because the backward matrices are (inputs, neurons, neurons)."""
    if len(x) > chunk:
        return torch.cat([crown(L, x[i:i + chunk], y[i:i + chunk], eps, chunk) for i in range(0, len(x), chunk)])
    lo, hi = box(x, eps, L[0][0].dtype)
    v = _backward(L, spec(y, len(L[-1][1]), lo.dtype), crown_layers(L, lo, hi), lo, hi)
    return torch.maximum(_worst(v, y), ibp(L, x, y, eps))


def exact(L, x, y, eps, time_limit=60.0):
    """True worst-case margin of ONE input (1, ...). Returns (margin, solved, number of undecided ReLUs). Classes are
    tried from the lowest CROWN bound up, and the search stops once the next bound exceeds the worst margin found."""
    lo, hi = box(x, eps)
    layers = crown_layers(L, lo, hi)
    low = _backward(L, spec(y, len(L[-1][1])), layers, lo, hi)[0].cpu().numpy()
    pre = [(l[0].cpu().numpy(), u[0].cpu().numpy()) for l, u in layers]
    N = [(W.cpu().numpy(), b.cpu().numpy()) for W, b in L]
    lb, ub, integ = [lo[0].cpu().numpy()], [hi[0].cpu().numpy()], [np.zeros(lo.shape[1])]
    R, Cc, V, cl, cu = [], [], [], [], []
    nr, nv, prev = 0, lo.shape[1], np.arange(lo.shape[1])

    def add(cols, vals, low, up):
        nonlocal nr
        R.extend([nr] * len(cols)); Cc.extend(cols); V.extend(vals)          # noqa: E702
        cl.append(low); cu.append(up)                                        # noqa: E702
        nr += 1

    undecided = 0
    for (W, b), (l, u) in zip(N[:-1], pre):
        h = len(b)
        z, d = np.arange(nv, nv + h), np.arange(nv + h, nv + 2 * h)          # relu outputs, binaries
        free = (l < 0) & (u > 0)
        undecided += int(free.sum())
        lb += [np.maximum(l, 0), np.zeros(h)]
        ub += [np.maximum(u, 0), free.astype(float)]
        integ += [np.zeros(h), free.astype(float)]
        for i in range(h):
            if l[i] >= 0:
                add([z[i], *prev], [1, *-W[i]], b[i], b[i])
            elif free[i]:
                add([z[i], *prev], [1, *-W[i]], b[i], np.inf)                                      # z >= s
                add([z[i], *prev, d[i]], [1, *-W[i], -l[i]], -np.inf, b[i] - l[i])                 # z <= s - l (1 - d)
                add([z[i], d[i]], [1, -u[i]], -np.inf, 0)                                          # z <= u d
        nv += 2 * h
        prev = z
    A = coo_matrix((V, (R, Cc)), shape=(nr, nv)).tocsr()
    worst, solved = np.inf, True
    W, b = N[-1]
    yi = int(y[0])
    for j in np.argsort(low):
        if j == yi:
            continue
        if low[j] > worst:
            break
        c = np.zeros(nv)
        c[prev] = W[yi] - W[j]
        r = milp(c, constraints=LinearConstraint(A, cl, cu), bounds=Bounds(np.concatenate(lb), np.concatenate(ub)),
                 integrality=np.concatenate(integ), options=dict(time_limit=time_limit, mip_rel_gap=1e-6))
        solved &= r.status == 0
        v = r.fun if r.status == 0 else (r.mip_dual_bound if r.mip_dual_bound is not None else -np.inf)
        worst = min(worst, v + b[yi] - b[j])
    return float(worst), solved, undecided
