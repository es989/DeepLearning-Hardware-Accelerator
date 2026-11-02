#include "fixed_approx.h"

#include <math.h>
#include <stddef.h>

#include "fixed_ops.h"
#include "recip_lut.h"

#define NR_MAX_ITERS 64

typedef struct {
    int bits, in_frac, gamma_frac, norm_frac, out_frac, nr_iters, recip_lut_size;
    int64_t eps_q;                          /* eps in the variance format */
} ln_params_t;

static int layernorm_fixed_row(const ln_params_t *p, const int32_t *in, int32_t *out, int n,
                               const int32_t *gamma, const int32_t *beta, int64_t *d)
{
    int bits = p->bits, f = p->in_frac;

    /* LN_MEAN */
    int64_t sum = 0;
    for (int j = 0; j < n; j++)
        sum += in[j];
    int64_t mean = div_round(sum, n);

    /* LN_VAR: a = var + eps with frac 2f + bits */
    int64_t acc = 0;
    for (int j = 0; j < n; j++) {
        d[j] = sat_signed((int64_t)in[j] - mean, bits);
        acc += d[j] * d[j];
    }
    int64_t a = div_round(acc * ((int64_t)1 << bits), n) + p->eps_q;
    if (a <= 0)
        return DLHA_ERR_NUMERIC;            /* constant row and eps rounds to 0 */

    /* LN_STD: NR with x_0 = a, sigma with frac f + bits; a / x by the divider */
    int64_t x = shr_round(a, f);
    if (x < 1)
        x = 1;
    for (int k = 0; k < p->nr_iters; k++) {
        x = shr_round(x + div_round(a * ((int64_t)1 << bits), x), 1);
        if (x < 1)
            x = 1;
    }

    int r, k;
    recip_fixed(x, f + bits, bits, p->recip_lut_size, &r, &k);

    /* LN_NORM, LN_WGT, LN_BIAS */
    int norm_shift = f + bits + k - p->norm_frac;
    int min_shift = -(62 - 2 * bits);       /* any larger left shift saturates anyway */
    if (norm_shift < min_shift)
        norm_shift = min_shift;
    for (int j = 0; j < n; j++) {
        int64_t nrm = sat_signed(shr_round(d[j] * r, norm_shift), bits);
        int64_t y = nrm * gamma[j] + beta[j];
        out[j] = (int32_t)sat_signed(shr_round(y, p->norm_frac + p->gamma_frac - p->out_frac), bits);
    }
    return DLHA_OK;
}

int layernorm_fixed_batch(const int32_t *in, int32_t *out, int rows, int cols,
                          const int32_t *gamma, const int32_t *beta,
                          int bits, int in_frac, int gamma_frac, int norm_frac, int out_frac,
                          double eps, int nr_iters, int recip_lut_size)
{
    if (in == NULL || out == NULL || gamma == NULL || beta == NULL || rows < 0 || cols < 1 ||
        cols > FIXED_MAX_COLS || bits < FIXED_MIN_BITS || bits > FIXED_MAX_BITS ||
        in_frac < 0 || in_frac > bits || norm_frac < 0 || norm_frac > bits ||
        gamma_frac < 0 || gamma_frac > 2 * bits || out_frac < 0 || out_frac > 2 * bits ||
        !(eps >= 0.0) || nr_iters < 0 || nr_iters > NR_MAX_ITERS ||
        recip_lut_size < 0 || recip_lut_size > RECIP_LUT_MAX_SIZE ||
        (recip_lut_size != 0 && !is_pow2(recip_lut_size)))
        return DLHA_ERR_ARG;

    size_t total = (size_t)rows * (size_t)cols;
    for (size_t j = 0; j < total; j++)
        if (!fits_signed(in[j], bits))
            return DLHA_ERR_ARG;
    for (int j = 0; j < cols; j++)
        if (!fits_signed(gamma[j], bits))
            return DLHA_ERR_ARG;

    ln_params_t p = {bits, in_frac, gamma_frac, norm_frac, out_frac, nr_iters, recip_lut_size,
                     (int64_t)floor(ldexp(eps, 2 * in_frac + bits) + 0.5)};
    int64_t d[FIXED_MAX_COLS];
    for (int r = 0; r < rows; r++) {
        size_t offset = (size_t)r * (size_t)cols;
        int rc = layernorm_fixed_row(&p, in + offset, out + offset, cols, gamma, beta, d);
        if (rc != DLHA_OK)
            return rc;
    }
    return DLHA_OK;
}
