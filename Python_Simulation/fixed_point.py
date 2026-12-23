"""Fixed-point formats (power-of-two scales) and NumPy models of the C fixed-point stage.

The quantize / frac_bits helpers are used by experiments to move between float and
the integer formats. The *_model functions mirror the C integer datapath step by step
and exist only to verify the C code bit-exactly; experiments always run through C.
"""
import math

import numpy as np


def frac_bits(max_abs, bits):
    """Most fractional bits f such that max_abs still fits in a signed `bits` integer (f >= 0)."""
    if max_abs <= 0:
        return bits - 1
    f = math.floor(math.log2((2 ** (bits - 1) - 1) / max_abs))
    return int(min(max(f, 0), bits))


def quantize(x, frac, bits, signed=True):
    """round(x * 2^frac), half up, saturated to `bits`. Returns int32."""
    q = np.floor(np.asarray(x, dtype=np.float64) * 2.0 ** frac + 0.5)
    lo, hi = (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if signed else (0, 2 ** bits - 1)
    return np.clip(q, lo, hi).astype(np.int32)


def dequantize(q, frac):
    return np.asarray(q, dtype=np.float64) * 2.0 ** -frac


# ---- Mirrors of the C integer operations (verification only) ----

def _shr_round(v, s):
    v, s = np.asarray(v, dtype=np.int64), np.asarray(s, dtype=np.int64)
    s_pos, s_neg = np.maximum(s, 1), np.maximum(-s, 0)
    right = (v + (np.int64(1) << (s_pos - 1))) >> s_pos
    return np.where(s > 0, right, v * (np.int64(1) << s_neg))


def _div_round(a, b):
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    return np.floor_divide(2 * a + b, 2 * b)


def _sat(v, bits, signed=True):
    lo, hi = (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if signed else (0, 2 ** bits - 1)
    return np.clip(v, lo, hi)


def recip_fixed_model(v, v_frac, bits, size):
    """Mirror of recip_fixed(): returns (r, k) with 1/v ~= r * 2^-bits * 2^-k."""
    v = np.asarray(v, dtype=np.int64)
    _, e = np.frexp(v.astype(np.float64))
    p = e.astype(np.int64) - 1
    scale = 2.0 ** bits
    if size == 0:
        value = scale / np.ldexp(v.astype(np.float64), -p)
    else:
        sbits = int(size).bit_length() - 1
        frac = v - (np.int64(1) << p)
        idx = np.where(p >= sbits, frac >> np.maximum(p - sbits, 0), frac << np.maximum(sbits - p, 0))
        value = scale / (1.0 + (idx + 0.5) / size)
    r = np.minimum(np.floor(value + 0.5).astype(np.int64), 2 ** bits - 1)
    return r, p - v_frac


def softmax_fixed_model(q, Y, w, bits, in_frac, h, recip_lut_size):
    """Mirror of softmax_fixed_batch() for 2-D q, using the C tables Y, w."""
    q = np.asarray(q, dtype=np.int64)
    seg_lsb = int(round(h * 2 ** in_frac))
    n_seg = len(w)
    w_ext = np.append(np.asarray(w, dtype=np.int64), 0)            # z = 0: node n_seg, offset 0
    u = np.maximum(q - q.max(axis=1, keepdims=True) + n_seg * seg_lsb, 0)
    i = u // seg_lsb
    off = u - i * seg_lsb
    e = np.asarray(Y, dtype=np.int64)[i] + w_ext[i] * off * (1 << (bits - in_frac))
    r, k = recip_fixed_model(e.sum(axis=1), 2 * bits, bits, recip_lut_size)
    e_b = _sat(_shr_round(e, bits), bits, signed=False)
    return _sat(_shr_round(e_b * r[:, None], (bits + k)[:, None]), bits, signed=False)


def softmax_lut_model(q, T, width, bits, recip_lut_size):
    """Mirror of softmax_lut_batch() for 2-D q: T is the exp ROM (T[0..d_max], Q0.width),
    addresses past d_max read 0."""
    q = np.asarray(q, dtype=np.int64)
    t = np.asarray(T, dtype=np.int64)
    d = q.max(axis=1, keepdims=True) - q
    e = np.where(d < len(t), t[np.minimum(d, len(t) - 1)], 0)
    r, k = recip_fixed_model(e.sum(axis=1), width, bits, recip_lut_size)
    e_b = _sat(_shr_round(e, width - bits), bits, signed=False)
    return _sat(_shr_round(e_b * r[:, None], (bits + k)[:, None]), bits, signed=False)


def layernorm_fixed_model(q, gamma_q, beta_q, bits, in_frac, gamma_frac, norm_frac, out_frac,
                          eps, nr_iters, recip_lut_size):
    """Mirror of layernorm_fixed_batch() for 2-D q."""
    q = np.asarray(q, dtype=np.int64)
    n, f = q.shape[1], in_frac
    mean = _div_round(q.sum(axis=1), n)
    d = _sat(q - mean[:, None], bits)
    a = _div_round((d * d).sum(axis=1) << bits, n) + int(math.floor(math.ldexp(eps, 2 * f + bits) + 0.5))
    x = np.maximum(_shr_round(a, f), 1)
    for _ in range(nr_iters):
        x = np.maximum(_shr_round(x + _div_round(a << bits, x), 1), 1)
    r, k = recip_fixed_model(x, f + bits, bits, recip_lut_size)
    shift = np.maximum(f + bits + k - norm_frac, -(62 - 2 * bits))
    nrm = _sat(_shr_round(d * r[:, None], shift[:, None]), bits)
    y = nrm * np.asarray(gamma_q, dtype=np.int64) + np.asarray(beta_q, dtype=np.int64)
    return _sat(_shr_round(y, norm_frac + gamma_frac - out_frac), bits)
