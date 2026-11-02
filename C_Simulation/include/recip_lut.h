#ifndef RECIP_LUT_H
#define RECIP_LUT_H

/*
 * Reciprocal 1/v by lookup table.
 *
 * [PAPER] Sec. 5.3: division is done as a * (1/b), with 1/b read from a
 *         reciprocal LUT ([0, 2] for LayerNorm, log-spaced [1e-6, 1] for Softmax).
 *         The paper does not give the LUT size or the lookup rule.
 *
 * [OURS]  One LUT for both functions, indexed by the mantissa instead of the value:
 *           v = m * 2^k, m in [1, 2)        (leading-one detector + shift in HW)
 *           1/v = LUT[idx(m)] * 2^-k
 *         The LUT holds 1/m at the centre of each of `size` uniform bins of [1, 2).
 *         This covers any positive v with one small table, so no range limit
 *         like [0, 2] has to be chosen. The relative error depends only on the
 *         bin width: at most about 1 / (2 * size).
 *         size = 0 means the exact reciprocal (to isolate other errors).
 */

#include "dlha_common.h"

#define RECIP_LUT_MAX_SIZE 4096

/* Floating-point stage. v must be > 0. size = 0 gives the exact 1/v. */
double recip_approx(double v, int size);

/*
 * Fixed-point stage: v = v_int * 2^-v_frac > 0.
 * Returns the mantissa reciprocal r (unsigned, `bits` bits, Q0.bits) and the
 * exponent k, so that 1/v ~= r * 2^-bits * 2^-k.
 * size = 0: r is the exact 1/m rounded to `bits` bits (no LUT error, only rounding).
 * size must be 0 or a power of two.
 */
void recip_fixed(long long v_int, int v_frac, int bits, int size, int *r, int *k);

DLHA_API int recip_approx_batch(const double *in, double *out, int n, int size);

#endif /* RECIP_LUT_H */
