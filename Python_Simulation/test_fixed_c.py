"""Correctness tests of the C fixed-point stage (run: python test_fixed_c.py, or pytest).

The C integer datapath must match the NumPy mirror in fixed_point.py bit for bit.
Accuracy (how close it is to the exact functions) is measured separately.
"""
import numpy as np

from c_bridge import layernorm_fixed, softmax_fixed, softmax_fixed_table
from fixed_point import (dequantize, frac_bits, layernorm_fixed_model, quantize,
                         softmax_fixed_model)
from layernorm_reference import layernorm_exact
from softmax_reference import softmax_exact

from c_bridge import softmax_lut
from fixed_point import recip_fixed_model, softmax_lut_model
from gen_exp_lut import (OUT, PROJECT_CONFIG, RECIP_CONFIG, RECIP_OUT, exp_lut, header_text,
                         recip_header_text, recip_lut)

SM_CASES = [(bits, f, h) for bits, f in ((6, 2), (8, 3), (8, 5), (10, 5), (12, 6))
            for h in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0) if 1 <= h * 2 ** f <= 2 ** bits]


def test_softmax_table_matches_exp():
    for bits, f, h in SM_CASES:
        Y, w = softmax_fixed_table(bits, f, h)
        x = -16.0 + h * np.arange(len(Y))
        assert np.max(np.abs(Y - np.exp(x) * 2.0 ** (2 * bits))) <= 0.5 + 1e-6
        slope = np.minimum((np.exp(x[1:]) - np.exp(x[:-1])) / h * 2.0 ** bits, 2 ** bits - 1)
        assert np.max(np.abs(w - slope)) <= 0.5 + 1e-6


def test_softmax_bit_exact():
    rng = np.random.default_rng(5)
    for bits, f, h in SM_CASES:
        q = quantize(rng.normal(0.0, 4.0, size=(300, 37)), f, bits)
        Y, w = softmax_fixed_table(bits, f, h)
        for size in (0, 8, 32):
            got = softmax_fixed(q, bits, f, h, size)
            assert np.array_equal(got, softmax_fixed_model(q, Y, w, bits, f, h, size)), (bits, f, h, size)


def test_layernorm_bit_exact():
    rng = np.random.default_rng(6)
    for bits in (6, 8, 10, 12):
        for scale in (0.1, 1.0, 4.0):
            x = rng.normal(0.3, scale, size=(200, 64))
            f = frac_bits(np.abs(x).max(), bits)
            gamma, beta = rng.normal(1.0, 0.3, 64), rng.normal(0.0, 0.2, 64)
            gf = frac_bits(np.abs(gamma).max(), bits)
            nf, of = bits - 4, frac_bits(4.0, bits)
            g, b = quantize(gamma, gf, bits), quantize(beta, nf + gf, 32)
            for n in (0, 1, 3, 6):
                for size in (0, 16, 64):
                    args = (bits, f, gf, nf, of, 1e-5, n, size)
                    got = layernorm_fixed(quantize(x, f, bits), g, b, *args)
                    expected = layernorm_fixed_model(quantize(x, f, bits), g, b, *args)
                    assert np.array_equal(got, expected), (bits, scale, n, size)


def test_wide_formats_approach_exact():
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 2.0, size=(100, 50))
    p = dequantize(softmax_fixed(quantize(x, 6, 12), 12, 6, 0.25, 0), 12)
    assert np.max(np.abs(p - softmax_exact(quantize(x, 6, 12) / 64.0))) < 0.01

    y = layernorm_fixed(quantize(x, 7, 12), np.full(50, 1 << 10), np.zeros(50), bits=12, in_frac=7,
                        gamma_frac=10, norm_frac=8, out_frac=8, nr_iters=8)
    assert np.max(np.abs(dequantize(y, 8) - layernorm_exact(quantize(x, 7, 12) / 128.0))) < 0.02


def test_invalid_arguments_rejected():
    q = np.zeros((2, 4), dtype=np.int32)
    bad = [lambda: softmax_fixed(q, 8, 3, 3.0),                  # h not a power of two
           lambda: softmax_fixed(q, 8, 1, 0.25),                 # h * 2^f not an integer
           lambda: softmax_fixed(q, 8, 3, 1.0, 12),              # LUT size not a power of two
           lambda: softmax_fixed(q + 200, 8, 3, 1.0),            # input outside int8
           lambda: layernorm_fixed(q, np.ones(4), np.zeros(4), bits=20)]
    for call in bad:
        try:
            call()
        except ValueError:
            continue
        raise AssertionError("call should be rejected")


# ---- Softmax with the exp ROM (softmax_lut_batch, project format Q4.3 / Q0.10 / Q0.8) ----

LUT_T = exp_lut(**PROJECT_CONFIG)
LUT_W, LUT_BITS, LUT_F = PROJECT_CONFIG["width"], PROJECT_CONFIG["bits"], PROJECT_CONFIG["in_frac"]
LUT_R = recip_lut(**RECIP_CONFIG)


def test_lut_headers_match_generator():
    # The checked-in ROM headers must be exactly what the generator writes for the project config.
    assert OUT.read_text(encoding="utf-8") == header_text(LUT_T, **PROJECT_CONFIG)
    assert RECIP_OUT.read_text(encoding="utf-8") == recip_header_text(LUT_R, **RECIP_CONFIG)


def test_lut_table_matches_exp():
    t = np.asarray(LUT_T)
    d = np.arange(len(t))
    exact = np.exp(-d / 2.0 ** LUT_F) * 2.0 ** LUT_W
    assert t[0] == 2 ** LUT_W - 1                                  # 1.0 saturated on purpose
    assert np.max(np.abs(t[1:] - exact[1:])) <= 0.5 + 1e-9         # T[0] excluded (saturated)
    assert t[-1] >= 1                                              # last stored word (d = 60) is not 0
    assert np.exp(-len(t) / 2.0 ** LUT_F) * 2.0 ** LUT_W < 0.5     # next address (d = 61) rounds to 0


def test_recip_rom_matches_recip_fixed():
    # ROM entry i must equal what recip_fixed(size 32) computed at run time for mantissa bin i.
    size, bits = RECIP_CONFIG["size"], RECIP_CONFIG["bits"]
    r, _ = recip_fixed_model(size + np.arange(size), 0, bits, size)   # v = 1iiiii: index bits = i
    assert LUT_R == r.tolist() and max(LUT_R) < 2 ** bits


def test_softmax_lut_bit_exact():
    # The model keeps the old reciprocal (recip_fixed), so this also checks the ROM path against it.
    rng = np.random.default_rng(8)
    for scale in (1.0, 4.0, 10.0):
        q = quantize(rng.normal(0.0, scale, size=(300, 37)), LUT_F, LUT_BITS)
        for size in (0, 32):                                       # the only sizes softmax_lut accepts
            got = softmax_lut(q, size)
            assert np.array_equal(got, softmax_lut_model(q, LUT_T, LUT_W, LUT_BITS, size)), (scale, size)


def test_softmax_lut_edge_cases():
    assert softmax_lut(np.array([[5]]))[0, 0] == 255                # n = 1: 1.0 -> 255/256
    assert softmax_lut(np.array([[127, 127, -128, 0]])).tolist() == [[128, 128, 0, 0]]
    # d = 60 is stored (adds to S), d = 61 is neglected (S as for n = 1). Their own outputs may both be 0.
    d_max = len(LUT_T) - 1
    y60 = softmax_lut(np.array([[0] + [-d_max] * 49]))
    y61 = softmax_lut(np.array([[0] + [-(d_max + 1)] * 49]))
    assert y61[0, 0] == 255 and not y61[0, 1:].any()
    assert y60[0, 0] < y61[0, 0]


def test_softmax_lut_invalid_arguments_rejected():
    q = np.zeros((2, 4), dtype=np.int32)
    bad = [lambda: softmax_lut(q + 200),                           # input outside int8
           lambda: softmax_lut(q, 8),                              # recip size other than 0 / 32
           lambda: softmax_lut(q, 64),
           lambda: softmax_lut(np.zeros((1, 4097), dtype=np.int32))]   # cols > FIXED_MAX_COLS
    for call in bad:
        try:
            call()
        except ValueError:
            continue
        raise AssertionError("call should be rejected")


def test_quantize_helpers():
    assert frac_bits(12.3, 8) == 3 and frac_bits(0.9, 8) == 7 and frac_bits(1000.0, 8) == 0
    assert np.array_equal(quantize([0.5, -0.5, 100.0, -100.0], 2, 8), [2, -2, 127, -128])


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"{len(tests)} tests passed.")
