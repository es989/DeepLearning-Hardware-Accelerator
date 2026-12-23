"""ctypes bridge to the C approximation library (C_Simulation/build).

Python never re-implements the approximation: it passes NumPy arrays to C in
one batch call and gets the approximate results back.
"""
import ctypes
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_LIB_NAME = "dlha_approx.dll" if sys.platform == "win32" else "libdlha_approx.so"
LIB_PATH = _ROOT / "C_Simulation" / "build" / _LIB_NAME

_ERRORS = {
    -1: "invalid argument (sizes, h, iteration count, LUT size or fixed-point format)",
    -2: "numerical error (non-positive exponential sum or zero variance)",
}

_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    if not LIB_PATH.exists():
        raise FileNotFoundError(f"{LIB_PATH} not found. Build it first: cd C_Simulation && mingw32-make")

    lib = ctypes.CDLL(str(LIB_PATH))
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")

    lib.softmax_approx_batch.argtypes = [f64, f64, ctypes.c_int, ctypes.c_int,
                                         ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                         ctypes.c_int]
    lib.softmax_approx_batch.restype = ctypes.c_int

    lib.pla_exp_batch.argtypes = [f64, f64, ctypes.c_int,
                                  ctypes.c_double, ctypes.c_double, ctypes.c_double]
    lib.pla_exp_batch.restype = ctypes.c_int

    f64_or_null = ctypes.c_void_p
    lib.layernorm_approx_batch.argtypes = [f64, f64, ctypes.c_int, ctypes.c_int, f64_or_null, f64_or_null,
                                           ctypes.c_double, ctypes.c_int, ctypes.c_int]
    lib.layernorm_approx_batch.restype = ctypes.c_int

    lib.nr_sqrt_batch.argtypes = [f64, f64, ctypes.c_int, ctypes.c_int]
    lib.nr_sqrt_batch.restype = ctypes.c_int

    lib.recip_approx_batch.argtypes = [f64, f64, ctypes.c_int, ctypes.c_int]
    lib.recip_approx_batch.restype = ctypes.c_int

    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    lib.softmax_fixed_batch.argtypes = [i32, i32, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int]
    lib.softmax_fixed_batch.restype = ctypes.c_int

    lib.softmax_fixed_table.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, i64, i32,
                                        ctypes.POINTER(ctypes.c_int)]
    lib.softmax_fixed_table.restype = ctypes.c_int

    lib.softmax_lut_batch.argtypes = [i32, i32, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.softmax_lut_batch.restype = ctypes.c_int

    lib.layernorm_fixed_batch.argtypes = [i32, i32, ctypes.c_int, ctypes.c_int, i32, i32,
                                          ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                          ctypes.c_double, ctypes.c_int, ctypes.c_int]
    lib.layernorm_fixed_batch.restype = ctypes.c_int

    _lib = lib
    return lib


def _check(rc):
    if rc != 0:
        raise ValueError(f"C library returned {rc}: {_ERRORS.get(rc, 'unknown error')}")


def softmax_approx(x, h=1.0, x_min=-16.0, x_max=16.0, subtract_max=False):
    """Approximate Softmax along the last axis. x: 1-D vector or 2-D (rows, n) array."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.ndim not in (1, 2):
        raise ValueError("x must be 1-D or 2-D")
    x2 = x.reshape(1, -1) if x.ndim == 1 else x
    out = np.empty_like(x2)
    rows, cols = x2.shape
    _check(_load().softmax_approx_batch(x2, out, rows, cols, h, x_min, x_max, int(subtract_max)))
    return out.reshape(x.shape)


def pla_exp(x, h=1.0, x_min=-16.0, x_max=16.0):
    """Element-wise PLA approximation of e^x (any shape)."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    flat = x.reshape(-1)
    out = np.empty_like(flat)
    _check(_load().pla_exp_batch(flat, out, flat.size, h, x_min, x_max))
    return out.reshape(x.shape)


def _vector_or_null(v, n):
    """A contiguous float64 vector of length n as a raw pointer, or None (NULL) for v=None.

    Returns (keepalive, pointer): the array must stay referenced during the C call.
    """
    if v is None:
        return None, None
    v = np.ascontiguousarray(v, dtype=np.float64).reshape(-1)
    if v.size != n:
        raise ValueError(f"expected {n} values, got {v.size}")
    return v, v.ctypes.data


def layernorm_approx(x, gamma=None, beta=None, eps=1e-5, nr_iters=3, recip_lut_size=0):
    """Approximate LayerNorm along the last axis. x: 1-D or 2-D (rows, n) array."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.ndim not in (1, 2):
        raise ValueError("x must be 1-D or 2-D")
    x2 = x.reshape(1, -1) if x.ndim == 1 else x
    out = np.empty_like(x2)
    rows, cols = x2.shape
    g, g_ptr = _vector_or_null(gamma, cols)
    b, b_ptr = _vector_or_null(beta, cols)
    _check(_load().layernorm_approx_batch(x2, out, rows, cols, g_ptr, b_ptr, eps, nr_iters, recip_lut_size))
    return out.reshape(x.shape)


def nr_sqrt(a, nr_iters=3):
    """Element-wise Newton-Raphson sqrt with x_0 = a (any shape, a > 0)."""
    a = np.ascontiguousarray(a, dtype=np.float64)
    flat = a.reshape(-1)
    out = np.empty_like(flat)
    _check(_load().nr_sqrt_batch(flat, out, flat.size, nr_iters))
    return out.reshape(a.shape)


def recip_approx(v, size=0):
    """Element-wise reciprocal from the mantissa LUT (any shape, v > 0). size=0: exact."""
    v = np.ascontiguousarray(v, dtype=np.float64)
    flat = v.reshape(-1)
    out = np.empty_like(flat)
    _check(_load().recip_approx_batch(flat, out, flat.size, size))
    return out.reshape(v.shape)


def _int_rows(q):
    q = np.ascontiguousarray(q, dtype=np.int32)
    if q.ndim not in (1, 2):
        raise ValueError("q must be 1-D or 2-D")
    return q, q.reshape(1, -1) if q.ndim == 1 else q


def softmax_fixed(q, bits=8, in_frac=3, h=1.0, recip_lut_size=0):
    """Fixed-point Softmax along the last axis. q: signed integers (`bits` wide) with in_frac
    fractional bits. Returns unsigned Q0.bits probabilities as int32, same shape."""
    q, q2 = _int_rows(q)
    out = np.empty_like(q2)
    rows, cols = q2.shape
    _check(_load().softmax_fixed_batch(q2, out, rows, cols, bits, in_frac, h, recip_lut_size))
    return out.reshape(q.shape)


def softmax_fixed_table(bits=8, in_frac=3, h=1.0):
    """The fixed-point PLA tables: Y (n_seg + 1 values, Q0.2bits) and w (n_seg values, Q0.bits)."""
    Y = np.empty(1025, dtype=np.int64)
    w = np.empty(1024, dtype=np.int32)
    n_seg = ctypes.c_int()
    _check(_load().softmax_fixed_table(bits, in_frac, h, Y, w, ctypes.byref(n_seg)))
    return Y[:n_seg.value + 1].copy(), w[:n_seg.value].copy()


def softmax_lut(q, recip_lut_size=0):
    """Fixed-point Softmax with the exp ROM (softmax_exp_lut.h): q signed Q4.3 (8 bits).
    Returns unsigned Q0.8 probabilities as int32, same shape."""
    q, q2 = _int_rows(q)
    out = np.empty_like(q2)
    rows, cols = q2.shape
    _check(_load().softmax_lut_batch(q2, out, rows, cols, recip_lut_size))
    return out.reshape(q.shape)


def layernorm_fixed(q, gamma_q, beta_q, bits=8, in_frac=4, gamma_frac=6, norm_frac=4, out_frac=4,
                    eps=1e-5, nr_iters=5, recip_lut_size=0):
    """Fixed-point LayerNorm along the last axis. beta_q has norm_frac + gamma_frac fractional bits."""
    q, q2 = _int_rows(q)
    out = np.empty_like(q2)
    rows, cols = q2.shape
    g = np.ascontiguousarray(gamma_q, dtype=np.int32).reshape(-1)
    b = np.ascontiguousarray(beta_q, dtype=np.int32).reshape(-1)
    if g.size != cols or b.size != cols:
        raise ValueError(f"gamma and beta need {cols} values")
    _check(_load().layernorm_fixed_batch(q2, out, rows, cols, g, b, bits, in_frac, gamma_frac, norm_frac,
                                         out_frac, eps, nr_iters, recip_lut_size))
    return out.reshape(q.shape)


if __name__ == "__main__":
    v = np.array([-3.0, -0.5, 0.0, 1.2, 2.7])
    for h in (0.5, 1.0, 2.0, 4.0):
        y = softmax_approx(v, h=h)
        print(f"h={h:<4} softmax_approx={np.round(y, 4)}  sum={y.sum():.12f}")
