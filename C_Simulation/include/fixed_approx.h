#ifndef FIXED_APPROX_H
#define FIXED_APPROX_H

/*
 * Fixed-point stage of Softmax and LayerNorm (integer arithmetic only at run time).
 *
 * [REQUIREMENT] Inputs, outputs and every multiplier input are `bits` wide
 *               (8 for the project); wider intermediates and accumulators are allowed.
 * [OURS]        Everything below the requirement is our design, not from the paper
 *               (the paper uses Q5.26 / Q26.5):
 *   - Power-of-two scales: a signal with f fractional bits is v = q * 2^-f.
 *     The formats (f per signal) are chosen by the caller (Python calibrates them).
 *   - Rounding: round half up, (v + 2^(s-1)) >> s; saturation to `bits` everywhere
 *     a value goes back to a `bits`-wide signal.
 *   - Integers are carried in int32 containers; their values must fit in `bits`.
 *
 * Softmax (signed input, unsigned output Q0.bits, i.e. 1.0 saturates to 1 - 2^-bits):
 *   1. z_j = x_j - max(x)                 max-subtraction is required here: without it e^x on
 *                                          [-16, 16] needs about 46 bits of dynamic range
 *   2. z_j clamped to [-16, 0], segment i and offset t_j = z_j - x_i in [0, h)
 *   3. e_j = Y_i + w_i * t_j              chord PLA in offset form: Y_i = e^{x_i} (Q0.2bits,
 *                                          only added), w_i (Q0.bits) and t_j (`bits` wide) multiplied
 *   4. S = sum_j e_j                       wide accumulator, S >= 1 because e(0) = 1 exactly
 *   5. 1/S = r * 2^-bits * 2^-k            mantissa reciprocal LUT (recip_lut.h)
 *   6. y_j = round(e_j to `bits`) * r >> (bits + k)
 *   h must be a power of two with h * 2^in_frac an integer <= 2^bits.
 *
 * LayerNorm (signed in/out):
 *   1. mu   = round(sum / n)               same format as x (a shift when n is a power of two)
 *   2. d_j  = sat(x_j - mu)                `bits` wide: d_j is a multiplier input (d_j^2, d_j * r)
 *   3. a    = round(sum d_j^2 * 2^bits / n) + eps      frac 2*in_frac + bits (wide)
 *   4. sigma = NR sqrt, x_0 = a, N iterations, frac in_frac + bits (wide, one divider)
 *   5. 1/sigma = r * 2^-bits * 2^-k        mantissa reciprocal LUT
 *   6. n_j  = sat(d_j * r), to norm_frac   [LN_NORM]
 *   7. y_j  = sat(n_j * gamma_j + beta_j), to out_frac      [LN_WGT], [LN_BIAS]
 *   beta is given with frac norm_frac + gamma_frac (it is only added, so it may be wider).
 */

#include <stdint.h>

#include "dlha_common.h"

#define FIXED_MIN_BITS 4
#define FIXED_MAX_BITS 15
#define FIXED_MAX_COLS 4096

DLHA_API int softmax_fixed_batch(const int32_t *in, int32_t *out, int rows, int cols,
                                 int bits, int in_frac, double h, int recip_lut_size);

/* The PLA tables (contents of exponential_mem): n_seg + 1 values of Y and n_seg of w. */
DLHA_API int softmax_fixed_table(int bits, int in_frac, double h, int64_t *Y, int32_t *w, int *n_seg);

DLHA_API int layernorm_fixed_batch(const int32_t *in, int32_t *out, int rows, int cols,
                                   const int32_t *gamma, const int32_t *beta,
                                   int bits, int in_frac, int gamma_frac, int norm_frac, int out_frac,
                                   double eps, int nr_iters, int recip_lut_size);

#endif /* FIXED_APPROX_H */
