/*
 * Structural sanity tests for the LayerNorm approximation and the reciprocal LUT.
 * Accuracy against the exact LayerNorm is measured in Python (golden reference);
 * sqrt() appears here only to check NR convergence.
 */
#include "layernorm_approx.h"
#include "recip_lut.h"

#include <math.h>
#include <stdio.h>

static int failures = 0;

#define CHECK(cond, msg)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            printf("FAIL: %s (line %d)\n", msg, __LINE__);  \
            failures++;                                     \
        }                                                   \
    } while (0)

static void test_nr_sqrt(void)
{
    CHECK(nr_sqrt(4.0, 0) == 4.0, "N=0 returns x_0 = a");
    CHECK(nr_sqrt(4.0, 1) == 2.5, "one step: (4 + 4/4) / 2");
    CHECK(fabs(nr_sqrt(2.0, 6) - sqrt(2.0)) < 1e-15, "converges near a = 1");
    CHECK(nr_sqrt(1.0, 3) == 1.0, "a = 1 is a fixed point");
    CHECK(nr_sqrt(1e-4, 3) > 10.0 * sqrt(1e-4), "x_0 = a converges slowly for small a");
}

static void test_recip_lut(void)
{
    CHECK(recip_approx(3.0, 0) == 1.0 / 3.0, "size 0 is exact");
    for (int size = 4; size <= 256; size *= 4) {
        double worst = 0.0;
        for (double v = 1e-3; v < 1e3; v *= 1.0137) {
            double rel = fabs(recip_approx(v, size) * v - 1.0);
            if (rel > worst)
                worst = rel;
        }
        CHECK(worst <= 0.5 / size + 1e-12, "relative error bounded by half a bin");
    }

    int r, k;
    recip_fixed(3, 0, 8, 0, &r, &k);           /* 3 = 1.5 * 2^1 */
    CHECK(k == 1 && r == 171, "exact mantissa reciprocal 256/1.5 = 170.67 -> 171");
    recip_fixed(48, 4, 8, 0, &r, &k);          /* 48 / 16 = 3: same value, other format */
    CHECK(k == 1 && r == 171, "result independent of the input format");
    recip_fixed(16, 4, 8, 0, &r, &k);          /* 1.0: 1/m = 1 saturates */
    CHECK(k == 0 && r == 255, "1/1 saturates to 255/256");
    recip_fixed(3, 0, 8, 2, &r, &k);           /* bin [1.5, 2), centre 1.75 */
    CHECK(k == 1 && r == 146, "LUT size 2: 256/1.75 = 146.3 -> 146");
}

static void test_layernorm_properties(void)
{
    const double x[6] = {0.3, -1.2, 2.5, 0.0, 4.1, -0.7};
    double y[6];
    CHECK(layernorm_approx_batch(x, y, 1, 6, NULL, NULL, 0.0, 30, 0) == DLHA_OK, "batch OK");
    double sum = 0.0, sq = 0.0;
    for (int j = 0; j < 6; j++) {
        sum += y[j];
        sq += y[j] * y[j];
    }
    CHECK(fabs(sum) < 1e-12, "converged NR + exact reciprocal: zero mean");
    CHECK(fabs(sq / 6 - 1.0) < 1e-12, "converged NR + exact reciprocal: unit variance");

    const double g[2] = {2.0, 2.0}, b[2] = {1.0, 1.0}, two[2] = {-1.0, 1.0};
    double y2[2];
    layernorm_approx_batch(two, y2, 1, 2, g, b, 0.0, 30, 0);
    CHECK(fabs(y2[0] + 1.0) < 1e-12 && fabs(y2[1] - 3.0) < 1e-12, "gamma and beta applied");

    const double flat[3] = {5.0, 5.0, 5.0};
    double y3[3];
    CHECK(layernorm_approx_batch(flat, y3, 1, 3, NULL, NULL, 0.0, 3, 0) == DLHA_ERR_NUMERIC,
          "constant row with eps = 0 is reported");
    CHECK(layernorm_approx_batch(flat, y3, 1, 3, NULL, NULL, 1e-5, 3, 0) == DLHA_OK,
          "constant row with eps > 0 is fine");
}

int main(void)
{
    test_nr_sqrt();
    test_recip_lut();
    test_layernorm_properties();

    if (failures == 0)
        printf("All tests passed.\n");
    return failures == 0 ? 0 : 1;
}
