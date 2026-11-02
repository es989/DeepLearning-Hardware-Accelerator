"""Why max-subtraction hurts at large h: the max element always lands on a PLA node.

After z = x - max(x) the largest element is exactly 0, which is a segment node
whenever h divides 16, so the chord gives e^0 exactly. Every other element falls
inside a segment, where the chord overestimates e^z. The max is therefore the only
element without the overestimate and its probability is pulled down. Without
max-subtraction the max is overestimated like the others and the factors cancel in
the normalization.

Run: python Python_Simulation/maxsub_bias.py -> Results/softmax_float/maxsub_bias.csv
"""
import csv
from pathlib import Path

import numpy as np

from c_bridge import pla_exp, softmax_approx
from softmax_reference import softmax_exact

RESULTS_DIR = Path(__file__).resolve().parent.parent / "Results" / "softmax_float"


def main():
    x = np.random.default_rng(0).normal(0.0, 3.0, size=(20000, 50))
    exact = softmax_exact(x)
    rows = np.arange(len(x))
    top = exact.argmax(1)
    others = np.ones_like(x, dtype=bool)
    others[rows, top] = False

    results = []
    for h in (1.0, 2.0, 4.0, 8.0):
        for subtract_max in (False, True):
            z = x - x.max(1, keepdims=True) if subtract_max else x
            ratio = pla_exp(z, h=h) / np.exp(z)           # overestimate factor of the chord
            approx = softmax_approx(x, h=h, subtract_max=subtract_max)
            results.append({"h": h, "subtract_max": int(subtract_max),
                            "exp_ratio_at_max": float(ratio[rows, top].mean()),
                            "exp_ratio_at_others": float(ratio[others].mean()),
                            "p_max_exact": float(exact[rows, top].mean()),
                            "p_max_approx": float(approx[rows, top].mean())})

    print(f"{'h':>4}{'maxsub':>8}{'ratio@max':>11}{'ratio@others':>14}{'p_max exact':>13}{'p_max approx':>14}")
    for r in results:
        print(f"{r['h']:>4}{r['subtract_max']:>8}{r['exp_ratio_at_max']:>11.3f}{r['exp_ratio_at_others']:>14.3f}"
              f"{r['p_max_exact']:>13.3f}{r['p_max_approx']:>14.3f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "maxsub_bias.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
