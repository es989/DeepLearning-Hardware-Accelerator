"""Sweep the C LayerNorm approximation (NR iterations N, reciprocal LUT size) against the exact LayerNorm.

The variance of the row decides how far NR with x_0 = var starts from sqrt(var),
so inputs are drawn at several scales. gamma = 1, beta = 0 (they are exact multiplies/adds).

Run: python Python_Simulation/compare_layernorm.py -> Results/layernorm_float/
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from c_bridge import layernorm_approx, nr_sqrt, recip_approx
from layernorm_reference import layernorm_exact
from metrics import mae, max_abs_error, rmse

RESULTS_DIR = Path(__file__).resolve().parent.parent / "Results" / "layernorm_float"
N_VALUES = (1, 2, 3, 4, 5, 6, 8)
LUT_SIZES = (0, 8, 16, 32, 64, 128)
ROW_STD = (0.1, 0.3, 1.0, 3.0, 10.0)
COLS = 64


def plot_components():
    a = np.logspace(-4, 4, 2001)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for n in (1, 2, 3, 4, 6, 8):
        ax1.loglog(a, np.abs(nr_sqrt(a, n) / np.sqrt(a) - 1) + 1e-17, label=f"N={n}")
    ax1.set(xlabel="a (= var + eps)", ylabel="relative error of NR sqrt", title="NR sqrt, x_0 = a",
            ylim=(1e-16, 1e3))
    ax1.legend()
    v = np.logspace(-2, 2, 4001)
    for size in (8, 32, 128):
        ax2.semilogx(v, 100 * (recip_approx(v, size) * v - 1), label=f"LUT size {size}")
    ax2.set(xlabel="v", ylabel="relative error of 1/v [%]", title="Reciprocal, mantissa LUT")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "nr_sqrt_and_recip.png", dpi=130)
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for std in ROW_STD:
        x = rng.normal(0.0, std, size=(2000, COLS)) + rng.normal(0.0, std, size=(2000, 1))
        exact = layernorm_exact(x)
        for n in N_VALUES:
            for size in LUT_SIZES:
                approx = layernorm_approx(x, nr_iters=n, recip_lut_size=size)
                rows.append({"row_std": std, "nr_iters": n, "lut_size": size,
                             "mae": mae(approx, exact), "max_abs": max_abs_error(approx, exact),
                             "rmse": rmse(approx, exact)})

    with open(RESULTS_DIR / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"MAE of normalized output (exact reciprocal), rows of {COLS}:")
    print(f"{'row std':>8}" + "".join(f"{'N=' + str(n):>11}" for n in N_VALUES))
    for std in ROW_STD:
        vals = [r["mae"] for r in rows if r["row_std"] == std and r["lut_size"] == 0]
        print(f"{std:>8}" + "".join(f"{v:>11.2e}" for v in vals))
    print("\nMAE with N=8 (NR converged for these scales) vs. LUT size, row std 1:")
    for r in rows:
        if r["row_std"] == 1.0 and r["nr_iters"] == 8:
            print(f"  size {r['lut_size']:>4}: {r['mae']:.2e}")

    fig, ax = plt.subplots(figsize=(6, 4))
    for std in ROW_STD:
        ax.semilogy(N_VALUES, [r["mae"] + 1e-17 for r in rows if r["row_std"] == std and r["lut_size"] == 0],
                    marker="o", label=f"row std {std}")
    ax.set(xlabel="NR iterations N", ylabel="MAE of normalized output", title="LayerNorm, exact reciprocal")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "mae_vs_N.png", dpi=130)
    plt.close(fig)
    plot_components()
    print(f"\nResults written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
