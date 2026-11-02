"""Evaluate the trained weights with the C fixed-point Softmax and LayerNorm.

Each Softmax / LayerNorm call quantizes its float input to the integer format, runs
the C integer datapath, and dequantizes the output. Everything else in the network
stays float, so the measured loss is that of the two accelerated functions only.

Formats (power-of-two scales, [OURS]) are calibrated on training images, never on
the test set: for each signal the largest number of fractional bits that still fits
its calibrated max |value| in `bits` signed bits.

Two sweeps:
  1. Quantization only: approximations made nearly exact (smallest valid h, N=8, exact
     reciprocal), bit width 6 / 8 / 10 / 12, Softmax only, LayerNorm only, both.
  2. 8 bits, both functions: one approximation parameter at a time around a base point.

Run: python Neural_Network/evaluate_fixed.py -> Results/fashion_mnist_fixed/
"""
import csv

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from model import TinyTransformer, _rows, _vector, exact_layernorm, exact_softmax
from c_bridge import layernorm_fixed, softmax_fixed  # Python_Simulation is put on sys.path by model.py
from fixed_point import dequantize, frac_bits, quantize
from train import BATCH_SIZE, CHECKPOINT, RESULTS_DIR, load_tensors

OUT_DIR = RESULTS_DIR.parent / "fashion_mnist_fixed"
CALIBRATION_IMAGES = 2000
BITS_VALUES = (6, 8, 10, 12)
BASE = {"h": 1.0, "nr_iters": 5, "lut_size": 32}
VARIATIONS = [{"h": 0.5}, {"h": 2.0}, {"h": 4.0}, {"nr_iters": 3}, {"nr_iters": 4}, {"nr_iters": 6},
              {"nr_iters": 8}, {"lut_size": 0}, {"lut_size": 8}, {"lut_size": 16}, {"lut_size": 64},
              {"lut_size": 128}, {"h": 4.0, "nr_iters": 3}]


class Calibration:
    """Max |value| of every signal that gets a fixed-point format, from an exact run."""

    def __init__(self, model):
        self.names = {id(m): name for name, m in model.named_modules() if isinstance(m, torch.nn.LayerNorm)}
        self.max = {}

    def _update(self, key, t):
        self.max[key] = max(self.max.get(key, 0.0), t.abs().max().item())

    def softmax(self, site):
        def fn(x):
            self._update(site, x)
            return exact_softmax(x)
        return fn

    def layernorm(self, x, norm):
        name = self.names[id(norm)]
        mean, var = x.mean(-1, keepdim=True), x.var(-1, unbiased=False, keepdim=True)
        y = norm(x)
        self._update(name + ".in", x)
        self._update(name + ".norm", (x - mean) / torch.sqrt(var + norm.eps))
        self._update(name + ".out", y)
        self._update(name + ".gamma", norm.weight.detach())
        return y


def formats(cal, bits):
    """Fractional bits per signal for a given bit width."""
    return {key: frac_bits(value, bits) for key, value in cal.max.items()}


def fixed_softmax(bits, frac, h, lut_size):
    h = max(h, 2.0 ** -frac)                 # h * 2^frac must be at least one LSB

    def fn(x):
        p = softmax_fixed(quantize(_rows(x), frac, bits), bits, frac, h, lut_size)
        return torch.from_numpy(dequantize(p, bits).reshape(x.shape)).to(x.dtype)
    fn.h = h
    return fn


def fixed_layernorm(cal, fmt, bits, nr_iters, lut_size):
    def fn(x, norm):
        name = cal.names[id(norm)]
        f, gf, nf, of = (fmt[name + s] for s in (".in", ".gamma", ".norm", ".out"))
        g = quantize(_vector(norm.weight), gf, bits)
        b = quantize(_vector(norm.bias), nf + gf, 32)
        y = layernorm_fixed(quantize(_rows(x), f, bits), g, b, bits, f, gf, nf, of,
                            norm.eps, nr_iters, lut_size)
        return torch.from_numpy(dequantize(y, of).reshape(x.shape)).to(x.dtype)
    return fn


@torch.no_grad()
def run(model, loader, attn_softmax, output_softmax, layernorm_fn):
    probs = [output_softmax(model(x, attn_softmax, layernorm_fn)) for x, _ in loader]
    return torch.cat(probs).numpy()


def main():
    model = TinyTransformer()
    model.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
    model.eval()

    cal = Calibration(model)
    train_images, train_labels = load_tensors(train=True)
    idx = torch.randperm(len(train_images), generator=torch.Generator().manual_seed(1))[:CALIBRATION_IMAGES]
    run(model, DataLoader(TensorDataset(train_images[idx], train_labels[idx]), batch_size=BATCH_SIZE),
        cal.softmax("attention"),
        cal.softmax("output"), cal.layernorm)

    images, labels = load_tensors(train=False)
    loader = DataLoader(TensorDataset(images, labels), batch_size=BATCH_SIZE)
    labels = labels.numpy()
    exact = run(model, loader, exact_softmax, exact_softmax, exact_layernorm)
    exact_pred = exact.argmax(1)
    exact_acc = float((exact_pred == labels).mean())

    def evaluate(sweep, bits, functions, h, nr_iters, lut_size):
        fmt = formats(cal, bits)
        attn = out = exact_softmax
        ln = exact_layernorm
        h_used = ""
        if "softmax" in functions:
            attn = fixed_softmax(bits, fmt["attention"], h, lut_size)
            out = fixed_softmax(bits, fmt["output"], h, lut_size)
            h_used = attn.h if attn.h == out.h else f"{attn.h}/{out.h}"
        if "layernorm" in functions:
            ln = fixed_layernorm(cal, fmt, bits, nr_iters, lut_size)
        probs = run(model, loader, attn, out, ln)
        pred = probs.argmax(1)
        top2 = np.sort(probs, axis=1)[:, -2:]
        acc = float((pred == labels).mean())
        print(".", end="", flush=True)
        return {"sweep": sweep, "bits": bits, "functions": "+".join(functions), "h": h_used,
                "nr_iters": nr_iters if "layernorm" in functions else "",
                "lut_size": lut_size, "accuracy": acc, "delta_points": 100 * (acc - exact_acc),
                "pred_agreement": float((pred == exact_pred).mean()),
                "tied_top_fraction": float((top2[:, 0] == top2[:, 1]).mean())}

    rows = []
    for bits in BITS_VALUES:
        for functions in (("softmax",), ("layernorm",), ("softmax", "layernorm")):
            rows.append(evaluate("quantization_only", bits, functions, 0.25, 8, 0))
    for change in [{}] + VARIATIONS:
        p = {**BASE, **change}
        rows.append(evaluate("approx_at_8_bits", 8, ("softmax", "layernorm"), p["h"], p["nr_iters"], p["lut_size"]))

    print(f"\nTest images: {len(labels)}. Exact float accuracy: {100 * exact_acc:.2f}%\n")
    print(f"{'sweep':<18}{'bits':>5}{'functions':>19}{'h':>6}{'N':>4}{'LUT':>5}"
          f"{'accuracy':>10}{'delta':>8}{'agree':>9}{'ties':>8}")
    for r in rows:
        print(f"{r['sweep']:<18}{r['bits']:>5}{r['functions']:>19}{r['h']:>6}{r['nr_iters']:>4}{r['lut_size']:>5}"
              f"{100 * r['accuracy']:>9.2f}%{r['delta_points']:>+8.2f}{100 * r['pred_agreement']:>8.2f}%"
              f"{100 * r['tied_top_fraction']:>7.2f}%")

    print("\nCalibrated max |value| and fractional bits at 8 bits:")
    fmt8 = formats(cal, 8)
    for key, value in cal.max.items():
        print(f"  {key:<24} {value:8.3f}  -> frac {fmt8[key]}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "accuracy.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(OUT_DIR / "formats.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["signal", "calibrated_max_abs"] + [f"frac_{b}bit" for b in BITS_VALUES])
        for key, value in cal.max.items():
            writer.writerow([key, value] + [formats(cal, b)[key] for b in BITS_VALUES])
    print(f"\nResults written to {OUT_DIR}")


if __name__ == "__main__":
    main()
