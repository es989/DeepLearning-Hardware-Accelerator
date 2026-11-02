/*
 * Structural sanity tests for the fixed-point stage.
 * Bit-exactness against an independent model and accuracy are tested in Python.
 */
#include "fixed_approx.h"

#include <stdio.h>
#include <stdlib.h>

static int failures = 0;

#define CHECK(cond, msg)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            printf("FAIL: %s (line %d)\n", msg, __LINE__);  \
            failures++;                                     \
        }                                                   \
    } while (0)

static void test_softmax_table(void)
{
    int64_t Y[1025];
    int32_t w[1024];
    int n_seg;
    CHECK(softmax_fixed_table(8, 3, 1.0, Y, w, &n_seg) == DLHA_OK, "table builds");
    CHECK(n_seg == 16, "[-16, 0] with h=1 has 16 segments");
    CHECK(Y[16] == 65536, "e^0 = 1 exactly in Q0.16");
    CHECK(w[15] == 162, "slope of the last segment: (1 - e^-1) * 256 = 161.8 -> 162");
    CHECK(softmax_fixed_table(8, 3, 3.0, Y, w, &n_seg) == DLHA_ERR_ARG, "h=3 is not a power of two");
    CHECK(softmax_fixed_table(8, 1, 0.25, Y, w, &n_seg) == DLHA_ERR_ARG, "h * 2^in_frac must be an integer");
    CHECK(softmax_fixed_table(8, 7, 4.0, Y, w, &n_seg) == DLHA_ERR_ARG, "offset must fit in 8 bits");
}

static void test_softmax_fixed(void)
{
    const int32_t x[4] = {16, 8, 0, -100};             /* 2, 1, 0, -12.5 with in_frac 3 */
    int32_t y[4];
    CHECK(softmax_fixed_batch(x, y, 1, 4, 8, 3, 1.0, 0) == DLHA_OK, "batch OK");
    CHECK(y[0] > y[1] && y[1] > y[2] && y[2] > y[3], "monotonic");
    int sum = y[0] + y[1] + y[2] + y[3];
    CHECK(abs(sum - 256) <= 4, "probabilities sum to about 1 in Q0.8");

    const int32_t same[4] = {5, 5, 5, 5};
    softmax_fixed_batch(same, y, 1, 4, 8, 3, 1.0, 0);
    for (int j = 0; j < 4; j++)
        CHECK(y[j] == 64, "identical inputs give 1/4 = 64/256");

    int32_t one = 7, y1;
    softmax_fixed_batch(&one, &y1, 1, 1, 8, 3, 1.0, 0);
    /* e = 1 and 1/S = 1 both saturate to 255/256, so 255 * 255 / 256 rounds to 254. */
    CHECK(y1 == 254, "n=1: 1.0 comes out as 254/256");

    const int32_t bad[2] = {128, 0};
    CHECK(softmax_fixed_batch(bad, y, 1, 2, 8, 3, 1.0, 0) == DLHA_ERR_ARG, "input outside int8 rejected");
}

static void test_layernorm_fixed(void)
{
    /* x = {-1, 1, -1, 1} (in_frac 4): mean 0, var 1, normalized exactly +-1. */
    const int32_t x[4] = {-16, 16, -16, 16};
    const int32_t g[4] = {64, 64, 64, 64};             /* gamma = 1.0, gamma_frac 6 */
    const int32_t b[4] = {0, 0, 0, 0};
    int32_t y[4];
    CHECK(layernorm_fixed_batch(x, y, 1, 4, g, b, 8, 4, 6, 5, 5, 0.0, 6, 0) == DLHA_OK, "batch OK");
    CHECK(y[0] == -32 && y[1] == 32, "+-1 in Q.5 (sigma = 1 is exact, 1/1 saturates to 255/256)");

    const int32_t beta[4] = {64, 64, 64, 64};          /* frac norm 5 + gamma 6 = 11: 64 / 2^11 */
    layernorm_fixed_batch(x, y, 1, 4, g, beta, 8, 4, 6, 5, 5, 0.0, 6, 0);
    CHECK(y[1] - 32 == 1, "beta of 64 / 2^11 adds 1 LSB at out_frac 5");

    const int32_t flat[4] = {3, 3, 3, 3};
    CHECK(layernorm_fixed_batch(flat, y, 1, 4, g, b, 8, 4, 6, 5, 5, 0.0, 3, 0) == DLHA_ERR_NUMERIC,
          "constant row with eps = 0 is reported");
    CHECK(layernorm_fixed_batch(flat, y, 1, 4, g, b, 8, 4, 6, 5, 5, 1e-5, 3, 0) == DLHA_OK,
          "constant row with eps > 0 is fine");
    CHECK(y[0] == 0, "constant row normalizes to 0");
}

int main(void)
{
    test_softmax_table();
    test_softmax_fixed();
    test_layernorm_fixed();

    if (failures == 0)
        printf("All tests passed.\n");
    return failures == 0 ? 0 : 1;
}
