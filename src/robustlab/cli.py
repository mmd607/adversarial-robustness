"""`python -m robustlab benchmark [--quick] [--only STAGE ...]` writes docs/results.json and docs/benchmark.png."""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .experiments import STAGES, run  # noqa: E402

COL = {"standard": "#6b7280", "FGSM": "#dc2626", "PGD": "#2563eb", "TRADES": "#9333ea", "IBP": "#16a34a"}
LAB = {"standard": "standard", "FGSM": "FGSM training", "PGD": "PGD training", "TRADES": "TRADES", "IBP": "certified (IBP) training"}


def plot(res, path):
    fig, axs = plt.subplots(2, 3, figsize=(17.5, 10))
    if "train" in res:
        T = res["train"]
        grid = T["grid"]
        ax = axs[0, 0]
        for m in COL:
            R = [r for r in T["runs"] if r["method"] == m]
            y = np.array([r["attack"] for r in R])
            ax.plot(grid, y.mean(0), "o-", ms=4, color=COL[m], label=LAB[m])
            ax.fill_between(grid, y.min(0), y.max(0), color=COL[m], alpha=0.15, lw=0)
        ax.axvline(T["eps"], color="k", ls=":", lw=1)
        ax.text(T["eps"] + 0.003, 1.0, "training ε", fontsize=8, va="top")
        ax.set(xlabel="attack size ε (L∞)", ylabel="accuracy under the strongest attack", ylim=(-0.03, 1.05),
               title="(a) Empirical robustness (an upper bound)")
        ax.legend(fontsize=8, loc="lower left")
        ax = axs[0, 1]
        i = grid.index(T["eps"])
        w = 0.2
        ms = list(COL)
        for j, (key, lab, col) in enumerate((("clean", "clean", "#cbd5e1"), ("attack", "strongest attack", "#2563eb"),
                                             ("crown", "certified, CROWN", "#16a34a"), ("ibp", "certified, IBP", "#86efac"))):
            v = np.array([[r[key] if key == "clean" else r[key][i] for r in T["runs"] if r["method"] == m] for m in ms])
            ax.bar(np.arange(len(ms)) + (j - 1.5) * w, v.mean(1), w, color=col, label=lab,
                   yerr=[v.mean(1) - v.min(1), v.max(1) - v.mean(1)], capsize=2, error_kw=dict(lw=0.8))
        ax.set_xticks(range(len(ms)), ["standard", "FGSM", "PGD", "TRADES", "IBP"])
        ax.set(ylabel="accuracy", ylim=(0, 1.22), title=f"(b) At ε = {T['eps']}: attacked vs provable accuracy")
        ax.legend(fontsize=8, ncol=2, loc="upper right")
        ax = axs[0, 2]
        for m in ("FGSM", "PGD"):
            R = [r["curve"] for r in T["runs"] if r["method"] == m]
            st = [c["step"] for c in R[0]]
            for key, ls in (("fgsm", "--"), ("pgd", "-")):
                y = np.array([[c[key] for c in r] for r in R])
                ax.plot(st, y.mean(0), ls, color=COL[m], label=f"{LAB[m]}, tested with {key.upper()}")
                ax.fill_between(st, y.min(0), y.max(0), color=COL[m], alpha=0.12, lw=0)
        ax.set(xlabel="training step", ylabel="accuracy under attack", ylim=(-0.03, 1.05),
               title="(c) FGSM training learns to beat FGSM, not PGD")
        ax.legend(fontsize=8)
    if "exact" in res:
        ax = axs[1, 0]
        E = res["exact"]["runs"]
        keys = [("FGSM", "FGSM", "#fca5a5"), ("PGD", "PGD", "#dc2626"), ("exact", "exact (truth)", "#111827"),
                ("crown", "CROWN", "#16a34a"), ("ibp", "IBP", "#86efac")]
        for j, (k, lab, col) in enumerate(keys):
            v = [np.mean(np.array(r[k]) > 0) for r in E]
            b = ax.bar(np.arange(len(E)) + (j - 2) * 0.16, v, 0.16, color=col, label=lab)
            ax.bar_label(b, [f"{100 * q:.0f}" for q in v], fontsize=8)
        ax.set_xticks(range(len(E)), [LAB[r["method"]] for r in E])
        ax.set(ylabel="robust accuracy", ylim=(0, 1.2),
               title=f"(d) Small networks, ε = {res['exact']['eps']}: attacks ≥ truth ≥ certificates")
        ax.legend(fontsize=8, ncol=3, loc="upper left")
    if "masking" in res:
        ax = axs[1, 1]
        rows = res["masking"]["rows"]
        ks = sorted({r["k"] for r in rows})
        for key, lab, col in (("fgsm", "FGSM", "#fca5a5"), ("pgd_ce", "PGD, cross-entropy loss", "#ea580c"),
                              ("pgd_margin", "PGD, margin loss", "#2563eb")):
            y = np.array([[r[key] for r in rows if r["k"] == k] for k in ks])
            ax.plot(ks, y.mean(1), "o-", color=col, label=lab)
            ax.fill_between(ks, y.min(1), y.max(1), color=col, alpha=0.15, lw=0)
        ax.set(xscale="log", xlabel="logits multiplied by", ylabel="accuracy under attack", ylim=(-0.03, 1.05),
               title="(e) Fake robustness: same predictions, broken gradients")
        ax.legend(fontsize=9)
    if "smoothing" in res:
        ax = axs[1, 2]
        S = res["smoothing"]
        r = np.linspace(0, 2.0, 201)
        for q, col in zip(S["runs"], ("#93c5fd", "#2563eb", "#1e3a8a")):
            v = np.array(q["radius"])
            ax.plot(r, [(v >= t).mean() for t in r], color=col, label=f"smoothing σ = {q['sigma']}: certified")
        ax.plot(S["radii"], S["undefended"], "x--", color="#6b7280", label="undefended: L2 attack (upper bound)")
        ax.set(xlabel="L2 radius", ylabel="accuracy", ylim=(-0.03, 1.05), title="(f) Randomized smoothing: guarantees in L2")
        ax.legend(fontsize=8)
    fig.suptitle("Adversarial robustness: what attacks suggest, what certificates prove, and the exact truth in between", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="robustlab")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--quick", action="store_true")
    b.add_argument("--only", nargs="*", choices=list(STAGES))
    b.add_argument("--out", default="docs")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    jp = os.path.join(a.out, "results.json")
    old = json.load(open(jp)) if (a.only and os.path.exists(jp)) else {}
    res = run(a.only, a.quick)
    secs = {**old.get("seconds", {}), **res.pop("seconds")}
    old.update(res)
    old["seconds"] = secs
    with open(jp, "w") as f:
        json.dump(old, f)
    plot(old, os.path.join(a.out, "benchmark.png"))
    print("wrote", jp)
    return 0
