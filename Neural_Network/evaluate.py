"""Evaluate one set of trained weights with the exact functions and with the C float approximations.

Three sweeps on the same weights:
  1. Softmax only (attention + output Softmax from C, LayerNorm exact): h x max-subtraction.
  2. LayerNorm only (all 5 LayerNorms from C, Softmax exact): NR iterations, then reciprocal LUT size.
  3. Both together, at candidate operating points.
Also reports the real range of the Softmax inputs (decides how often the [-16, 16]
clamp is active) and of var + eps at each LayerNorm (decides how fast NR with x_0 = a converges).

Run: python Neural_Network/evaluate.py
"""
import csv

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from model import TinyTransformer, c_layernorm, c_softmax, exact_layernorm, exact_softmax
from metrics import total_variation  # Python_Simulation is put on sys.path by model.py
from train import BATCH_SIZE, CHECKPOINT, RESULTS_DIR, load_tensors

H_VALUES = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
NR_VALUES = (1, 2, 3, 4, 5, 6, 8)
LUT_SIZES = (8, 16, 32, 64, 128)
NR_CONVERGED = 8
COMBINED = [(h, n, size) for h in (0.5, 1.0, 2.0) for n, size in ((3, 0), (4, 32), (5, 32), (6, 32), (6, 64))]
CLAMP = 16.0


class RangeRecorder:
    """Wraps a Softmax and records the range of its inputs."""

    def __init__(self, softmax_fn):
        self.softmax_fn = softmax_fn
        self.lo, self.hi = float("inf"), float("-inf")
        self.values = self.outside = self.rows = self.rows_tied = 0

    def __call__(self, x):
        self.lo = min(self.lo, x.min().item())
        self.hi = max(self.hi, x.max().item())
        self.values += x.numel()
        self.outside += (x.abs() > CLAMP).sum().item()
        self.rows += x.numel() // x.shape[-1]
        self.rows_tied += ((x > CLAMP).sum(dim=-1) >= 2).sum().item()   # top elements clamped to a tie
        return self.softmax_fn(x)

    def report(self):
        return {"min": self.lo, "max": self.hi, "outside_fraction": self.outside / self.values,
                "tied_row_fraction": self.rows_tied / self.rows}


class VarianceRecorder:
    """Wraps the exact LayerNorm and records var + eps (the NR input) per LayerNorm site."""

    def __init__(self, model):
        self.names = {id(m): name for name, m in model.named_modules() if isinstance(m, torch.nn.LayerNorm)}
        self.values = {name: [] for name in self.names.values()}

    def __call__(self, x, norm):
        var = x.var(dim=-1, unbiased=False) + norm.eps
        self.values[self.names[id(norm)]].append(var.reshape(-1).numpy())
        return exact_layernorm(x, norm)

    def report(self):
        out = []
        for name, chunks in self.values.items():
            v = np.concatenate(chunks)
            p = np.percentile(v, [0, 1, 50, 99, 100])
            out.append({"site": name, "min": p[0], "p1": p[1], "median": p[2], "p99": p[3], "max": p[4]})
        return out


@torch.no_grad()
def run(model, loader, attn_softmax, output_softmax, layernorm_fn):
    probs = [output_softmax(model(x, attn_softmax, layernorm_fn)) for x, _ in loader]
    return torch.cat(probs).numpy()


def config_rows():
    """(softmax h, subtract_max, NR iterations, LUT size); None means the exact function."""
    rows = [(h, sm, None, None) for h in H_VALUES for sm in (False, True)]
    rows += [(None, None, n, 0) for n in NR_VALUES]
    rows += [(None, None, NR_CONVERGED, size) for size in LUT_SIZES]
    rows += [(h, False, n, size) for h, n, size in COMBINED]
    return rows


def main():
    images, labels = load_tensors(train=False)
    loader = DataLoader(TensorDataset(images, labels), batch_size=BATCH_SIZE)
    labels = labels.numpy()

    model = TinyTransformer()
    model.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
    model.eval()

    attn_range, output_range = RangeRecorder(exact_softmax), RangeRecorder(exact_softmax)
    variances = VarianceRecorder(model)
    exact = run(model, loader, attn_range, output_range, variances)
    exact_pred = exact.argmax(1)
    exact_acc = float((exact_pred == labels).mean())

    rows = [{"softmax": "exact", "h": "", "subtract_max": "", "layernorm": "exact", "nr_iters": "",
             "lut_size": "", "accuracy": exact_acc, "delta_points": 0.0, "pred_agreement": 1.0, "output_tv": 0.0}]
    for h, subtract_max, nr_iters, lut_size in config_rows():
        sm_fn = exact_softmax if h is None else c_softmax(h, subtract_max)
        ln_fn = exact_layernorm if nr_iters is None else c_layernorm(nr_iters, lut_size)
        approx = run(model, loader, sm_fn, sm_fn, ln_fn)
        pred = approx.argmax(1)
        acc = float((pred == labels).mean())
        rows.append({"softmax": "exact" if h is None else "c_pla", "h": "" if h is None else h,
                     "subtract_max": "" if h is None else int(subtract_max),
                     "layernorm": "exact" if nr_iters is None else "c_nr",
                     "nr_iters": "" if nr_iters is None else nr_iters,
                     "lut_size": "" if nr_iters is None else lut_size,
                     "accuracy": acc, "delta_points": 100 * (acc - exact_acc),
                     "pred_agreement": float((pred == exact_pred).mean()),
                     "output_tv": total_variation(exact.astype(np.float64), approx.astype(np.float64))})
        print(".", end="", flush=True)

    print(f"\nTest images: {len(labels)}\n")
    print(f"{'softmax':<8}{'h':>6}{'maxsub':>7}{'layernorm':>10}{'N':>4}{'LUT':>5}"
          f"{'accuracy':>10}{'delta':>8}{'agree':>9}{'out_tv':>9}")
    for r in rows:
        print(f"{r['softmax']:<8}{r['h']:>6}{r['subtract_max']:>7}{r['layernorm']:>10}{r['nr_iters']:>4}"
              f"{r['lut_size']:>5}{100 * r['accuracy']:>9.2f}%{r['delta_points']:>+8.2f}"
              f"{100 * r['pred_agreement']:>8.2f}%{r['output_tv']:>9.4f}")

    ranges = {"attention": attn_range.report(), "output": output_range.report()}
    print("\nSoftmax input range (exact run):")
    for name, r in ranges.items():
        print(f"  {name:<10} [{r['min']:.2f}, {r['max']:.2f}]  outside +-{CLAMP:.0f}: "
              f"{100 * r['outside_fraction']:.4f}%  rows with tied clamped top: {100 * r['tied_row_fraction']:.4f}%")
    var_report = variances.report()
    print("\nvar + eps at each LayerNorm (exact run): min / p1 / median / p99 / max")
    for r in var_report:
        print(f"  {r['site']:<16} {r['min']:.3g} / {r['p1']:.3g} / {r['median']:.3g} / {r['p99']:.3g} / {r['max']:.3g}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "accuracy.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(RESULTS_DIR / "softmax_input_range.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["site", "min", "max", "outside_fraction", "tied_row_fraction"])
        writer.writeheader()
        writer.writerows({"site": name, **r} for name, r in ranges.items())
    with open(RESULTS_DIR / "layernorm_variance.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(var_report[0].keys()))
        writer.writeheader()
        writer.writerows(var_report)
    print(f"\nResults written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
