"""Evaluate one set of trained weights with the exact Softmax and with the C approximation.

The approximation replaces both the attention Softmax and the output Softmax.
LayerNorm stays exact. Also reports the real range of the Softmax inputs, which
decides how often the [-16, 16] clamp is active.

Run: python Neural_Network/evaluate.py
"""
import csv

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from model import TinyTransformer, c_softmax, exact_softmax
from metrics import total_variation  # Python_Simulation is put on sys.path by model.py
from train import BATCH_SIZE, CHECKPOINT, RESULTS_DIR, load_tensors

H_VALUES = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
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


@torch.no_grad()
def run(model, loader, attn_softmax, output_softmax):
    probs = [output_softmax(model(x, attn_softmax)) for x, _ in loader]
    return torch.cat(probs).numpy()


def main():
    images, labels = load_tensors(train=False)
    loader = DataLoader(TensorDataset(images, labels), batch_size=BATCH_SIZE)
    labels = labels.numpy()

    model = TinyTransformer()
    model.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
    model.eval()

    attn_range, output_range = RangeRecorder(exact_softmax), RangeRecorder(exact_softmax)
    exact = run(model, loader, attn_range, output_range)
    exact_pred = exact.argmax(1)
    exact_acc = float((exact_pred == labels).mean())

    rows = [{"softmax": "exact", "h": "", "subtract_max": "", "accuracy": exact_acc,
             "delta_points": 0.0, "pred_agreement": 1.0, "output_tv": 0.0}]
    for h in H_VALUES:
        for subtract_max in (False, True):
            fn = c_softmax(h, subtract_max)
            approx = run(model, loader, fn, fn)
            pred = approx.argmax(1)
            acc = float((pred == labels).mean())
            rows.append({"softmax": "c_pla", "h": h, "subtract_max": int(subtract_max), "accuracy": acc,
                         "delta_points": 100 * (acc - exact_acc),
                         "pred_agreement": float((pred == exact_pred).mean()),
                         "output_tv": total_variation(exact.astype(np.float64), approx.astype(np.float64))})

    print(f"Test images: {len(labels)}\n")
    print(f"{'softmax':<9}{'h':>6}{'maxsub':>8}{'accuracy':>10}{'delta':>8}{'agree':>9}{'out_tv':>9}")
    for r in rows:
        print(f"{r['softmax']:<9}{r['h']:>6}{r['subtract_max']:>8}{100 * r['accuracy']:>9.2f}%"
              f"{r['delta_points']:>+8.2f}{100 * r['pred_agreement']:>8.2f}%{r['output_tv']:>9.4f}")

    ranges = {"attention": attn_range.report(), "output": output_range.report()}
    print("\nSoftmax input range (exact run):")
    for name, r in ranges.items():
        print(f"  {name:<10} [{r['min']:.2f}, {r['max']:.2f}]  outside +-{CLAMP:.0f}: "
              f"{100 * r['outside_fraction']:.4f}%  rows with tied clamped top: {100 * r['tied_row_fraction']:.4f}%")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "accuracy.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(RESULTS_DIR / "softmax_input_range.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["site", "min", "max", "outside_fraction", "tied_row_fraction"])
        writer.writeheader()
        writer.writerows({"site": name, **r} for name, r in ranges.items())
    print(f"\nResults written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
