#ifndef FIXED_OPS_H
#define FIXED_OPS_H

/*
 * Integer helpers for the fixed-point stage (private to src/).
 * Right shifts of negative values are arithmetic (GCC guarantees this; it is
 * implementation-defined in ISO C), matching a sign-extending shifter in HW.
 */

#include <stdint.h>

/* v * 2^-s rounded half up; s <= 0 is an exact left shift. */
static inline int64_t shr_round(int64_t v, int s)
{
    if (s <= 0)
        return v * ((int64_t)1 << -s);
    return (v + ((int64_t)1 << (s - 1))) >> s;
}

/* a / b rounded half up, b > 0 (floor division, also for negative a). */
static inline int64_t div_round(int64_t a, int64_t b)
{
    int64_t num = 2 * a + b, den = 2 * b;
    int64_t q = num / den;
    if (num % den != 0 && num < 0)
        q--;
    return q;
}

static inline int64_t sat_signed(int64_t v, int bits)
{
    int64_t hi = ((int64_t)1 << (bits - 1)) - 1;
    return v > hi ? hi : (v < -hi - 1 ? -hi - 1 : v);
}

static inline int64_t sat_unsigned(int64_t v, int bits)
{
    int64_t hi = ((int64_t)1 << bits) - 1;
    return v > hi ? hi : (v < 0 ? 0 : v);
}

static inline int fits_signed(int64_t v, int bits)
{
    return sat_signed(v, bits) == v;
}

static inline int is_pow2(int v)
{
    return v > 0 && (v & (v - 1)) == 0;
}

#endif /* FIXED_OPS_H */
