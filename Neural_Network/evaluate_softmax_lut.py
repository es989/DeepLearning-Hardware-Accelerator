"""Evaluate the trained weights with the exact Softmax, the C PLA Softmax and the C exp-ROM Softmax (8 bits).

LayerNorm stays exact in every run, so only the Softmax changes. Both approximate paths use the
same calibrated input format (Q4.3 at 8 bits, evaluate_fixed.Calibration on the same 2,000 training
images), the same Q0.8 output and the same reciprocal LUT size.

Run: python Neural_Network/evaluate_softmax_lut.py -> Results/fashion_mnist_lut/
"""
import csv

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from model import TinyTransformer, _rows, exact_layernorm, exact_softmax
from c_bridge import softmax_lut  # Python_Simulation is put on sys.path by model.py
from evaluate_fixed import CALIBRATION_IMAGES, Calibration, fixed_softmax, formats, run
from fixed_point import dequantize, quantize
from train import BATCH_SIZE, CHECKPOINT, RESULTS_DIR, load_tensors

OUT_DIR = RESULTS_DIR.parent / "fashion_mnist_lut"
BITS, PLA_H = 8, 1.0
LUT_FRAC = 3                     # the exp ROM is built for Q4.3 input
RECIP_SIZES = (0, 32)


def lut_softmax(frac, lut_size):
    """Like evaluate_fixed.fixed_softmax, with the exp ROM instead of the PLA."""
    if frac != LUT_FRAC:
        raise ValueError(f"the exp ROM needs Q4.3 input, but the calibrated format has frac {frac}")

    def fn(x):
        p = softmax_lut(quantize(_rows(x), frac, BITS), lut_size)
        return torch.from_numpy(dequantize(p, BITS).reshape(x.shape)).to(x.dtype)
    return fn


class ErrorRecorder:
    """Wraps a Softmax; records |approx - exact Softmax of the same float input| in Q0.8 LSBs."""

    def __init__(self, softmax_fn):
        self.softmax_fn = softmax_fn
        self.total, self.count, self.max = 0.0, 0, 0.0

    def __call__(self, x):
        y = self.softmax_fn(x)
        err = (y - exact_softmax(x)).abs() * 2 ** BITS
        self.total += err.sum().item()
        self.count += err.numel()
        self.max = max(self.max, err.max().item())
        return y

    def report(self):
        return self.total / self.count, self.max


def tied_top_fraction(probs):
    """Fraction of images whose two largest output probabilities are equal (argmax takes the first)."""
    top2 = np.sort(probs, axis=1)[:, -2:]
    return float((top2[:, 0] == top2[:, 1]).mean())


def main():
    model = TinyTransformer()
    model.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
    model.eval()

    # Calibration exactly as in evaluate_fixed.main (same 2,000 training images, seed 1).
    cal = Calibration(model)
    train_images, train_labels = load_tensors(train=True)
    idx = torch.randperm(len(train_images), generator=torch.Generator().manual_seed(1))[:CALIBRATION_IMAGES]
    run(model, DataLoader(TensorDataset(train_images[idx], train_labels[idx]), batch_size=BATCH_SIZE),
        cal.softmax("attention"), cal.softmax("output"), cal.layernorm)
    fmt = formats(cal, BITS)
    print(f"Calibrated input format at {BITS} bits: attention frac {fmt['attention']}, output frac {fmt['output']}")

    images, labels = load_tensors(train=False)
    loader = DataLoader(TensorDataset(images, labels), batch_size=BATCH_SIZE)
    labels = labels.numpy()
    exact = run(model, loader, exact_softmax, exact_softmax, exact_layernorm)
    exact_pred = exact.argmax(1)
    exact_acc = float((exact_pred == labels).mean())

    rows = [{"softmax": "exact", "recip_lut": "", "accuracy": exact_acc, "delta_points": 0.0,
             "pred_agreement": 1.0, "tied_top_fraction": tied_top_fraction(exact),
             "attn_err_mean_lsb": 0.0, "attn_err_max_lsb": 0.0, "out_err_mean_lsb": 0.0, "out_err_max_lsb": 0.0}]
    for size in RECIP_SIZES:
        for name, make in (("pla_h1", lambda f: fixed_softmax(BITS, f, PLA_H, size)),
                           ("lut_w10", lambda f: lut_softmax(f, size))):
            attn, out = ErrorRecorder(make(fmt["attention"])), ErrorRecorder(make(fmt["output"]))
            probs = run(model, loader, attn, out, exact_layernorm)
            pred = probs.argmax(1)
            acc = float((pred == labels).mean())
            (am, ax), (om, ox) = attn.report(), out.report()
            rows.append({"softmax": name, "recip_lut": size, "accuracy": acc,
                         "delta_points": 100 * (acc - exact_acc),
                         "pred_agreement": float((pred == exact_pred).mean()),
                         "tied_top_fraction": tied_top_fraction(probs),
                         "attn_err_mean_lsb": am, "attn_err_max_lsb": ax,
                         "out_err_mean_lsb": om, "out_err_max_lsb": ox})
            print(".", end="", flush=True)

    print(f"\nTest images: {len(labels)}. LayerNorm exact in every run.\n")
    print(f"{'softmax':<9}{'recip':>6}{'accuracy':>10}{'delta':>8}{'agree':>9}{'ties':>8}"
          f"{'attn err mean/max':>20}{'out err mean/max':>19}")
    for r in rows:
        print(f"{r['softmax']:<9}{r['recip_lut']:>6}{100 * r['accuracy']:>9.2f}%{r['delta_points']:>+8.2f}"
              f"{100 * r['pred_agreement']:>8.2f}%{100 * r['tied_top_fraction']:>7.2f}%"
              f"{r['attn_err_mean_lsb']:>12.3f}/{r['attn_err_max_lsb']:<7.2f}"
              f"{r['out_err_mean_lsb']:>11.3f}/{r['out_err_max_lsb']:<7.2f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "accuracy.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults written to {OUT_DIR}")


if __name__ == "__main__":
    main()
