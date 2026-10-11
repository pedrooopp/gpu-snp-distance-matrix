#!/usr/bin/env python3
"""Regenerate the figures in ../figures from ../results/timings.csv."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "results" / "timings.csv")
out = ROOT / "figures"
out.mkdir(exist_ok=True)

BASE = {"color": "black", "marker": "x", "linewidth": 1.8, "markersize": 7, "label": "cuBLAS baseline (SSYRK)"}
PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
MARKERS = ["o", "s", "^", "D", "v", "<"]


def style(ax, title):
    ax.set_yscale("log")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Matrix size  n = m  (individuals = SNPs)")
    ax.set_ylabel("Mean time per run (ms, log scale)")
    ax.set_title(title)
    ax.grid(color="#cccccc", linestyle="--", linewidth=0.6, alpha=0.8, which="both")
    ax.set_axisbelow(True)
    ax.legend(fontsize=9, ncol=2, loc="upper left")


def plot(impl, labels, title, fname):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    cub = df[df.implementation == "cublas"]
    ax.plot(cub.n, cub.mean_ms, **BASE)
    for v, lab in labels.items():
        d = df[(df.implementation == impl) & (df.variant == v)]
        ax.plot(d.n, d.mean_ms, color=PALETTE[v - 1], marker=MARKERS[v - 1], markerfacecolor="white",
                markeredgewidth=1.5, linewidth=1.5, label=lab)
    style(ax, title)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=160, facecolor="white")
    plt.close(fig)


plot("bits", {
    1: "V1: 2-bit, atomicOr encode", 2: "V2: 2-bit, no atomics", 3: "V3: interleaved, 32-bit words",
    4: "V4: interleaved, 64-bit words", 5: "V5: V4 + smem padding", 6: "V6: V5 + coalesced encode"},
    "Bit-encoded popcount kernels vs cuBLAS", "bits_variants.png")

plot("tensor_cores", {
    1: "V1: int8 WMMA", 2: "V2: int4 WMMA", 3: "V3: int4 + coalesced symmetric stores",
    4: "V4: V3, 40x40 tile", 5: "V5: V3, 24x24 tile", 6: "V6: V3, 16x16 tile"},
    "Tensor Core (WMMA) kernels vs cuBLAS", "tensor_cores_variants.png")

fig, ax = plt.subplots(figsize=(9, 5.5))
cub = df[df.implementation == "cublas"]
ax.plot(cub.n, cub.mean_ms, **BASE)
for impl, v, lab, c, m in [("bits", 6, "Best bit-encoded kernel (V6)", "#d62728", "s"),
                           ("tensor_cores", 4, "Best Tensor Core kernel (V4)", "#1f77b4", "o")]:
    d = df[(df.implementation == impl) & (df.variant == v)]
    ax.plot(d.n, d.mean_ms, color=c, marker=m, markerfacecolor="white", markeredgewidth=1.5, linewidth=1.8, label=lab)
style(ax, "Best variants vs cuBLAS")
fig.tight_layout()
fig.savefig(out / "best_vs_cublas.png", dpi=160, facecolor="white")
print("figures written to", out)
