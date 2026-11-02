"""Exact LayerNorm in float64 (golden reference) and NumPy models used only to verify C."""
import numpy as np


def layernorm_exact(x, gamma=None, beta=None, eps=1e-5):
    """(x - mean) / sqrt(var + eps) * gamma + beta along the last axis, biased variance (as PyTorch)."""
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    y = (x - mean) / np.sqrt(var + eps)
    if gamma is not None:
        y = y * gamma
    if beta is not None:
        y = y + beta
    return y


def nr_sqrt_model(a, iters):
    """Mirror of the C Newton-Raphson sqrt (x_0 = a), for verification only."""
    a = np.asarray(a, dtype=np.float64)
    x = a.copy()
    for _ in range(iters):
        x = 0.5 * (x + a / x)
    return x


def recip_model(v, size):
    """Mirror of the C mantissa-LUT reciprocal, for verification only."""
    v = np.asarray(v, dtype=np.float64)
    if size == 0:
        return 1.0 / v
    m, e = np.frexp(v)
    m, e = 2.0 * m, e - 1
    idx = np.minimum(((m - 1.0) * size).astype(int), size - 1)
    return np.ldexp(1.0 / (1.0 + (idx + 0.5) / size), -e)
