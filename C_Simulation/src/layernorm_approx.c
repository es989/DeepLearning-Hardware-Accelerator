#include "layernorm_approx.h"

#include <stddef.h>

#include "recip_lut.h"

#define NR_MAX_ITERS 64

double nr_sqrt(double a, int iters)
{
    double x = a;                       /* [PAPER] initial guess x_0 = a */
    for (int k = 0; k < iters; k++)
        x = 0.5 * (x + a / x);
    return x;
}

static int check_params(double eps, int nr_iters, int recip_lut_size)
{
    if (!(eps >= 0.0) || nr_iters < 0 || nr_iters > NR_MAX_ITERS ||
        recip_lut_size < 0 || recip_lut_size > RECIP_LUT_MAX_SIZE)
        return DLHA_ERR_ARG;
    return DLHA_OK;
}

int layernorm_approx_row(const double *in, double *out, int n,
                         const double *gamma, const double *beta,
                         double eps, int nr_iters, int recip_lut_size)
{
    if (in == NULL || out == NULL || n < 1)
        return DLHA_ERR_ARG;

    /* LN_MEAN */
    double sum = 0.0;
    for (int j = 0; j < n; j++)
        sum += in[j];
    double mean = sum / n;

    /* LN_VAR */
    double sq = 0.0;
    for (int j = 0; j < n; j++) {
        double d = in[j] - mean;
        sq += d * d;
    }
    double var = sq / n + eps;
    if (!(var > 0.0))
        return DLHA_ERR_NUMERIC;        /* constant row with eps = 0 */

    /* LN_STD, then the reciprocal */
    double r = recip_approx(nr_sqrt(var, nr_iters), recip_lut_size);

    /* LN_NORM, LN_WGT, LN_BIAS */
    for (int j = 0; j < n; j++) {
        double y = (in[j] - mean) * r;
        if (gamma != NULL)
            y *= gamma[j];
        if (beta != NULL)
            y += beta[j];
        out[j] = y;
    }
    return DLHA_OK;
}

int layernorm_approx_batch(const double *in, double *out, int rows, int cols,
                           const double *gamma, const double *beta,
                           double eps, int nr_iters, int recip_lut_size)
{
    if (in == NULL || out == NULL || rows < 0 || cols < 1)
        return DLHA_ERR_ARG;
    int rc = check_params(eps, nr_iters, recip_lut_size);
    if (rc != DLHA_OK)
        return rc;

    for (int r = 0; r < rows; r++) {
        size_t offset = (size_t)r * (size_t)cols;
        rc = layernorm_approx_row(in + offset, out + offset, cols, gamma, beta,
                                  eps, nr_iters, recip_lut_size);
        if (rc != DLHA_OK)
            return rc;
    }
    return DLHA_OK;
}

int nr_sqrt_batch(const double *in, double *out, int n, int nr_iters)
{
    if (in == NULL || out == NULL || n < 0 || nr_iters < 0 || nr_iters > NR_MAX_ITERS)
        return DLHA_ERR_ARG;
    for (int j = 0; j < n; j++) {
        if (!(in[j] > 0.0))
            return DLHA_ERR_ARG;
        out[j] = nr_sqrt(in[j], nr_iters);
    }
    return DLHA_OK;
}
