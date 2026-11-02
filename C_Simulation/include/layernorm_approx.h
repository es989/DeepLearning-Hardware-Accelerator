#ifndef LAYERNORM_APPROX_H
#define LAYERNORM_APPROX_H

/*
 * Approximate LayerNorm -- floating-point stage.
 *
 * Per row of length n (states of the paper's FSM in brackets):
 *   1. mu    = (1/n) sum_j x_j                    [LN_MEAN]  exact
 *   2. var   = (1/n) sum_j (x_j - mu)^2           [LN_VAR]   exact
 *   3. sigma = NR_sqrt(var + eps, N)              [LN_STD]   [PAPER] Sec. 4.2
 *   4. r     = 1 / sigma                          reciprocal LUT, see recip_lut.h
 *   5. y_j   = (x_j - mu) * r                     [LN_NORM]  division as a * (1/b)
 *   6. y_j   = y_j * gamma_j + beta_j             [LN_WGT], [LN_BIAS]
 *
 * [PAPER] Newton-Raphson for sqrt(a): x_{k+1} = (x_k + a / x_k) / 2, x_0 = a,
 *         N iterations (the paper reports timings at N = 3).
 * [OURS]  eps is added to the variance as in PyTorch's nn.LayerNorm, so the same
 *         trained weights can be used; the paper does not mention eps.
 */

#include "dlha_common.h"

/* N Newton-Raphson iterations for sqrt(a), a > 0, starting from x_0 = a. N = 0 returns a. */
double nr_sqrt(double a, int iters);

/* One row. gamma/beta may be NULL (then 1 and 0). in and out may be the same buffer. */
int layernorm_approx_row(const double *in, double *out, int n,
                         const double *gamma, const double *beta,
                         double eps, int nr_iters, int recip_lut_size);

/* Batch entry point: in/out are rows * cols, gamma/beta have cols entries (or NULL). */
DLHA_API int layernorm_approx_batch(const double *in, double *out, int rows, int cols,
                                    const double *gamma, const double *beta,
                                    double eps, int nr_iters, int recip_lut_size);

/* Element-wise NR sqrt, exposed so Python can measure the sqrt error by itself. */
DLHA_API int nr_sqrt_batch(const double *in, double *out, int n, int nr_iters);

#endif /* LAYERNORM_APPROX_H */
