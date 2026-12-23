#include "fixed_approx.h"

#include <math.h>
#include <stddef.h>

#include "fixed_ops.h"
#include "pla_exp.h"
#include "recip_lut.h"
#include "softmax_exp_lut.h"

#define SM_X_MIN (-16.0)        /* after max-subtraction the domain is [-16, 0] */

typedef struct {
    int     bits, in_frac, n_seg;
    int64_t seg_lsb;                        /* h in input LSBs: h * 2^in_frac */
    int64_t Y[PLA_MAX_SEGMENTS + 1];        /* e^{x_i}, Q0.(2*bits) */
    int32_t w[PLA_MAX_SEGMENTS];            /* chord slope, Q0.bits */
} sm_table_t;

static int build_table(sm_table_t *t, int bits, int in_frac, double h)
{
    if (bits < FIXED_MIN_BITS || bits > FIXED_MAX_BITS || in_frac < 0 || in_frac > bits || !(h > 0.0))
        return DLHA_ERR_ARG;

    int e;
    if (frexp(h, &e) != 0.5)                /* h must be a power of two */
        return DLHA_ERR_ARG;
    double seg_lsb = ldexp(h, in_frac);
    double n_seg = -SM_X_MIN / h;
    if (seg_lsb < 1.0 || seg_lsb > ldexp(1.0, bits) || n_seg < 1.0 || n_seg > PLA_MAX_SEGMENTS)
        return DLHA_ERR_ARG;

    t->bits = bits;
    t->in_frac = in_frac;
    t->n_seg = (int)n_seg;
    t->seg_lsb = (int64_t)seg_lsb;

    /* Offline coefficient generation (the only use of exp()). */
    double y_scale = ldexp(1.0, 2 * bits), w_scale = ldexp(1.0, bits);
    int64_t w_max = ((int64_t)1 << bits) - 1;
    for (int i = 0; i <= t->n_seg; i++)
        t->Y[i] = (int64_t)floor(exp(SM_X_MIN + i * h) * y_scale + 0.5);
    for (int i = 0; i < t->n_seg; i++) {
        double x0 = SM_X_MIN + i * h;
        int64_t w = (int64_t)floor((exp(x0 + h) - exp(x0)) / h * w_scale + 0.5);
        t->w[i] = (int32_t)(w > w_max ? w_max : w);
    }
    return DLHA_OK;
}

static int softmax_fixed_row(const sm_table_t *t, const int32_t *in, int32_t *out, int n,
                             int recip_lut_size, int64_t *e)
{
    int bits = t->bits;
    int32_t m = in[0];
    for (int j = 1; j < n; j++)
        if (in[j] > m)
            m = in[j];

    /* SM_EXP: offset-form PLA; z = 0 lands exactly on the last node. */
    int64_t u_max = (int64_t)t->n_seg * t->seg_lsb;          /* 16 * 2^in_frac */
    int64_t sum = 0;
    for (int j = 0; j < n; j++) {
        int64_t u = (int64_t)in[j] - m + u_max;              /* z - x_min, >= 0 after the clamp */
        if (u < 0)
            u = 0;
        int64_t i = u / t->seg_lsb;                          /* a shift: seg_lsb is a power of two */
        int64_t off = u - i * t->seg_lsb;                    /* t_j, fits in `bits` unsigned */
        e[j] = i >= t->n_seg ? t->Y[t->n_seg]
                             : t->Y[i] + ((int64_t)t->w[i] * off) * ((int64_t)1 << (bits - t->in_frac));
        sum += e[j];
    }

    /* SM_DIV: 1/S from the LUT, then one bits x bits multiply per element. */
    int r, k;
    recip_fixed(sum, 2 * bits, bits, recip_lut_size, &r, &k);
    for (int j = 0; j < n; j++) {
        int64_t e_b = sat_unsigned(shr_round(e[j], bits), bits);
        out[j] = (int32_t)sat_unsigned(shr_round(e_b * r, bits + k), bits);
    }
    return DLHA_OK;
}

int softmax_fixed_batch(const int32_t *in, int32_t *out, int rows, int cols,
                        int bits, int in_frac, double h, int recip_lut_size)
{
    if (in == NULL || out == NULL || rows < 0 || cols < 1 || cols > FIXED_MAX_COLS ||
        recip_lut_size < 0 || recip_lut_size > RECIP_LUT_MAX_SIZE ||
        (recip_lut_size != 0 && !is_pow2(recip_lut_size)))
        return DLHA_ERR_ARG;

    sm_table_t table;
    int rc = build_table(&table, bits, in_frac, h);
    if (rc != DLHA_OK)
        return rc;

    size_t total = (size_t)rows * (size_t)cols;
    for (size_t j = 0; j < total; j++)
        if (!fits_signed(in[j], bits))
            return DLHA_ERR_ARG;

    int64_t e[FIXED_MAX_COLS];
    for (int r = 0; r < rows; r++) {
        size_t offset = (size_t)r * (size_t)cols;
        rc = softmax_fixed_row(&table, in + offset, out + offset, cols, recip_lut_size, e);
        if (rc != DLHA_OK)
            return rc;
    }
    return DLHA_OK;
}

int softmax_fixed_table(int bits, int in_frac, double h, int64_t *Y, int32_t *w, int *n_seg)
{
    if (Y == NULL || w == NULL || n_seg == NULL)
        return DLHA_ERR_ARG;
    sm_table_t table;
    int rc = build_table(&table, bits, in_frac, h);
    if (rc != DLHA_OK)
        return rc;
    *n_seg = table.n_seg;
    for (int i = 0; i <= table.n_seg; i++)
        Y[i] = table.Y[i];
    for (int i = 0; i < table.n_seg; i++)
        w[i] = table.w[i];
    return DLHA_OK;
}

/* ---- Direct exp ROM: alternative to the PLA above, which is kept unchanged as the baseline ---- */

/* One ROM read. Address d = max - x (0..255); addresses past D_MAX are neglected (0). */
static int64_t lut_exp(int32_t m, int32_t x)
{
    int32_t d = m - x;
    return d > SM_LUT_D_MAX ? 0 : SM_EXP_LUT[d];
}

static void softmax_lut_row(const int32_t *in, int32_t *out, int n, int recip_lut_size)
{
    int32_t m = in[0];
    for (int j = 1; j < n; j++)
        if (in[j] > m)
            m = in[j];

    /* SM_EXP: one ROM read per element, summed in a wide accumulator; S >= T[0] > 0. */
    int64_t sum = 0;
    for (int j = 0; j < n; j++)
        sum += lut_exp(m, in[j]);

    /* SM_DIV: 1/S from the reciprocal LUT (unchanged), then one 8x8 multiply per element.
     * e is read from the ROM again (from the buffered input) instead of being stored. */
    int r, k;
    recip_fixed(sum, SM_LUT_WIDTH, SM_LUT_BITS, recip_lut_size, &r, &k);
    for (int j = 0; j < n; j++) {
        int64_t e_b = sat_unsigned(shr_round(lut_exp(m, in[j]), SM_LUT_WIDTH - SM_LUT_BITS), SM_LUT_BITS);
        out[j] = (int32_t)sat_unsigned(shr_round(e_b * r, SM_LUT_BITS + k), SM_LUT_BITS);
    }
}

int softmax_lut_batch(const int32_t *in, int32_t *out, int rows, int cols, int recip_lut_size)
{
    /* Same input limits as softmax_fixed_batch. */
    if (in == NULL || out == NULL || rows < 0 || cols < 1 || cols > FIXED_MAX_COLS ||
        recip_lut_size < 0 || recip_lut_size > RECIP_LUT_MAX_SIZE ||
        (recip_lut_size != 0 && !is_pow2(recip_lut_size)))
        return DLHA_ERR_ARG;

    size_t total = (size_t)rows * (size_t)cols;
    for (size_t j = 0; j < total; j++)
        if (!fits_signed(in[j], SM_LUT_BITS))
            return DLHA_ERR_ARG;

    for (int r = 0; r < rows; r++) {
        size_t offset = (size_t)r * (size_t)cols;
        softmax_lut_row(in + offset, out + offset, cols, recip_lut_size);
    }
    return DLHA_OK;
}
