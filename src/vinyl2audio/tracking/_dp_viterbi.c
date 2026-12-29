#include <stdint.h>
#include <stdlib.h>

/*
 * Exact float32 Viterbi DP solver matching dp_refine's pure-NumPy loop:
 *   - Strict `<` tie-breaking (matching np.argmin)
 *   - Out-of-bounds previous state sentinel = 1e9f
 *   - Per-row minimum subtraction on acc to prevent float32 overflow
 *   - groove-major outer loop so each groove's DP stays in L1 cache
 */
int dp_viterbi_f32(
    const float *cost,      /* (h, n, ns) C-contiguous */
    const float *table,     /* (7, width_s) C-contiguous */
    const int32_t *dg,      /* (h, n) C-contiguous, values in 0..6 */
    int32_t *state_out,     /* (h, n) C-contiguous output */
    int32_t h,
    int32_t n,
    int32_t ns,
    int32_t reach
) {
    if (h <= 0 || n <= 0 || ns <= 0 || reach < 0) {
        return -1;
    }
    const int32_t width_s = 2 * reach + 1;
    const size_t back_stride_y = (size_t)ns;
    int8_t *back = (int8_t *)malloc((size_t)h * back_stride_y * sizeof(int8_t));
    float *acc_prev = (float *)malloc((size_t)ns * sizeof(float));
    float *acc_cur = (float *)malloc((size_t)ns * sizeof(float));
    if (!back || !acc_prev || !acc_cur) {
        free(back);
        free(acc_prev);
        free(acc_cur);
        return -2;
    }

    const size_t row_n = (size_t)n;
    const size_t row_cost_stride = (size_t)n * (size_t)ns;

    for (int32_t k = 0; k < n; ++k) {
        const size_t k_off = (size_t)k * (size_t)ns;
        for (int32_t s = 0; s < ns; ++s) {
            acc_prev[s] = cost[k_off + (size_t)s];
        }

        for (int32_t y = 1; y < h; ++y) {
            const float *t_row = table + (size_t)dg[(size_t)y * row_n + (size_t)k] * (size_t)width_s;
            const float *c_row = cost + (size_t)y * row_cost_stride + k_off;
            int8_t *b_row = back + (size_t)y * back_stride_y;

            float rmin = 0.0f;
            for (int32_t s = 0; s < ns; ++s) {
                float best_val = 0.0f;
                int32_t best_j = 0;
                for (int32_t j = 0; j < width_s; ++j) {
                    int32_t sp = s + j - reach;
                    float prev = (sp >= 0 && sp < ns) ? acc_prev[sp] : 1e9f;
                    float val = prev + t_row[j];
                    if (j == 0 || val < best_val) {
                        best_val = val;
                        best_j = j;
                    }
                }
                b_row[s] = (int8_t)(best_j - reach);
                float av = best_val + c_row[s];
                acc_cur[s] = av;
                if (s == 0 || av < rmin) {
                    rmin = av;
                }
            }
            for (int32_t s = 0; s < ns; ++s) {
                acc_prev[s] = acc_cur[s] - rmin;
            }
        }

        int32_t best_s = 0;
        float best_a = acc_prev[0];
        for (int32_t s = 1; s < ns; ++s) {
            if (acc_prev[s] < best_a) {
                best_a = acc_prev[s];
                best_s = s;
            }
        }
        state_out[(size_t)(h - 1) * row_n + (size_t)k] = best_s;
        for (int32_t y = h - 1; y > 0; --y) {
            int32_t cur = state_out[(size_t)y * row_n + (size_t)k];
            int32_t nxt = cur + (int32_t)back[(size_t)y * back_stride_y + (size_t)cur];
            if (nxt < 0) {
                nxt = 0;
            } else if (nxt >= ns) {
                nxt = ns - 1;
            }
            state_out[(size_t)(y - 1) * row_n + (size_t)k] = nxt;
        }
    }

    free(back);
    free(acc_prev);
    free(acc_cur);
    return 0;
}
