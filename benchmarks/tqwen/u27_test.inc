// Run on the hosted worker only. Never time test fixtures on the laptop.
int bs_u27_test(void) {
    enum { N = 32, W = N * QK_U27_1 };
    block_u27_1 x[N];
    block_q8_0 y[4*N];
    float input[W], unpacked[W];
    uint32_t state = 165;
    for (int i = 0; i < W; ++i) {
        state = state * 1664525u + 1013904223u;
        input[i] = (float)((int)((state >> 16) % 27) - 13);
    }
    quantize_row_u27_1_ref(input, x, W);
    for (int i = 0; i < N; ++i) x[i].d = GGML_CPU_FP32_TO_FP16(1.0f);
    dequantize_row_u27_1(x, unpacked, W);
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < 4*N; ++i) {
            y[i].d = GGML_CPU_FP32_TO_FP16(pass ? (float)(i % 13 + 1) / 101.0f : 1.0f);
            for (int j = 0; j < 32; ++j)
                y[i].qs[j] = (int8_t)((i * 37 + 11 * j) % 255 - 127);
        }
        if (pass) {
            for (int i = 0; i < N; ++i)
                x[i].d = GGML_CPU_FP32_TO_FP16((float)(i + 1) / 37.0f);
        }
        bs_u27_mode(1);
        bs_u27_bind(x, sizeof(x));
        if (!selected || !allocated) return 1;
        if (!pass) {
            const int8_t *q = (const int8_t *)selected->codes;
            for (int i = 0; i < W; ++i) if (q[i] != unpacked[i]) return 2;
        }
        for (int row = 0; row < N; ++row) {
            for (int cnt = 1; cnt <= N-row; ++cnt) {
                float baseline, candidate;
                bs_u27_stock(cnt * QK_U27_1, &baseline, 0, x+row, 0, y, 0, 1);
                ggml_vec_dot_u27_1_q8_0(cnt * QK_U27_1, &candidate, 0, x+row, 0, y, 0, 1);
                if (memcmp(&baseline, &candidate, sizeof(float))) return 3;
                if (!pass) {
                    int sum = 0;
                    for (int i = 0; i < cnt * QK_U27_1; ++i)
                        sum += (int)unpacked[row*QK_U27_1+i] * y[i/32].qs[i%32];
                    if (candidate != (float)sum) return 4;
                }
            }
        }
        bs_u27_bind(x, sizeof(x));
        if (matrix_count != 1 || cached_rows != N*(N+1)/2 || stock_rows) return 5;
        bs_u27_bind(x, sizeof(x)-1);
        if (selected) return 6;
        bs_u27_release();
        if (allocated || selected || matrix_count) return 7;
    }
    return 0;
}
