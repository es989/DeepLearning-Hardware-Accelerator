#include "recip_lut.h"

#include <math.h>
#include <stddef.h>

double recip_approx(double v, int size)
{
    if (size == 0)
        return 1.0 / v;

    int e;
    double m = 2.0 * frexp(v, &e);      /* v = m * 2^(e-1), m in [1, 2) */
    int idx = (int)((m - 1.0) * size);
    if (idx >= size)
        idx = size - 1;
    double m_mid = 1.0 + (idx + 0.5) / size;
    return ldexp(1.0 / m_mid, -(e - 1));
}

static int msb_index(long long v)
{
    int p = -1;
    while (v > 0) {
        v >>= 1;
        p++;
    }
    return p;
}

static int log2_int(int size)
{
    int s = 0;
    while ((1 << s) < size)
        s++;
    return s;
}

void recip_fixed(long long v_int, int v_frac, int bits, int size, int *r, int *k)
{
    int p = msb_index(v_int);           /* v_int = m * 2^p, m in [1, 2) */
    *k = p - v_frac;

    /*
     * The table entries are computed offline (the contents of the LUT memory);
     * only the index extraction and the read happen at run time.
     */
    double scale = ldexp(1.0, bits);
    double value;
    if (size == 0) {
        value = scale / ldexp((double)v_int, -p);
    } else {
        int sbits = log2_int(size);
        long long frac = v_int - (1LL << p);                /* bits below the leading one */
        long long idx = p >= sbits ? frac >> (p - sbits) : frac << (sbits - p);
        value = scale / (1.0 + (idx + 0.5) / size);
    }

    long long q = (long long)floor(value + 0.5);
    long long max = (1LL << bits) - 1;  /* 1/m = 1 (m = 1) is not representable in Q0.bits */
    *r = (int)(q > max ? max : q);
}

int recip_approx_batch(const double *in, double *out, int n, int size)
{
    if (in == NULL || out == NULL || n < 0 || size < 0 || size > RECIP_LUT_MAX_SIZE)
        return DLHA_ERR_ARG;
    for (int j = 0; j < n; j++) {
        if (!(in[j] > 0.0))
            return DLHA_ERR_ARG;
        out[j] = recip_approx(in[j], size);
    }
    return DLHA_OK;
}
