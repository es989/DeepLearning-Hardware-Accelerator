"""Correctness tests of the C LayerNorm approximation (run: python test_layernorm_c.py, or pytest).

These check that C implements the documented algorithm. How good the approximation
is, is measured separately in compare_layernorm.py.
"""
import numpy as np

from c_bridge import layernorm_approx, nr_sqrt, recip_approx
from layernorm_reference import layernorm_exact, nr_sqrt_model, recip_model


def test_c_nr_sqrt_matches_python_model():
    a = np.logspace(-6, 4, 2001)
    for n in range(0, 8):
        assert np.max(np.abs(nr_sqrt(a, n) - nr_sqrt_model(a, n)) / nr_sqrt_model(a, n)) < 1e-14, f"N={n}"


def test_c_recip_matches_python_model():
    v = np.logspace(-6, 6, 5001)
    for size in (0, 1, 4, 16, 64, 256):
        assert np.max(np.abs(recip_approx(v, size) - recip_model(v, size)) * v) < 1e-14, f"size={size}"


def test_c_layernorm_matches_python_model():
    rng = np.random.default_rng(3)
    x = rng.normal(0.5, 2.0, size=(300, 64))
    gamma, beta = rng.normal(1.0, 0.2, 64), rng.normal(0.0, 0.1, 64)
    for n in (1, 3, 6):
        for size in (0, 16, 128):
            mean = x.mean(1, keepdims=True)
            var = ((x - mean) ** 2).mean(1, keepdims=True) + 1e-5
            expected = (x - mean) * recip_model(nr_sqrt_model(var, n), size) * gamma + beta
            got = layernorm_approx(x, gamma, beta, nr_iters=n, recip_lut_size=size)
            assert np.max(np.abs(got - expected)) < 1e-12, f"N={n} size={size}"


def test_converged_equals_exact():
    x = np.random.default_rng(4).normal(size=(50, 32)) * 3.0
    assert np.max(np.abs(layernorm_approx(x, nr_iters=40) - layernorm_exact(x))) < 1e-12


def test_gamma_beta_optional_and_1d():
    x = np.array([1.0, 2.0, 4.0, 7.0])
    assert np.allclose(layernorm_approx(x, nr_iters=40), layernorm_exact(x))
    assert np.allclose(layernorm_approx(x, np.full(4, 2.0), np.ones(4), nr_iters=40),
                       layernorm_exact(x) * 2.0 + 1.0)


def test_invalid_arguments_rejected():
    for kwargs in ({"nr_iters": -1}, {"recip_lut_size": -2}, {"eps": -1.0}):
        try:
            layernorm_approx(np.zeros((2, 4)) + np.arange(4), **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"{kwargs} should be rejected")


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"{len(tests)} tests passed.")
