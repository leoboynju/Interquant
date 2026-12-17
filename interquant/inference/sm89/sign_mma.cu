// Each warp decodes its own K64 sign words directly into four K16 MMA fragments.
using U = unsigned;

template<int N, int S>
__device__ __forceinline__ void project(const U* x, const U* bits, float* out,
                                        int warp, int split, const float* scale) {
    constexpr int C = COLS / 16;
    const int tid = threadIdx.x % 32, group = tid / 4, lane = tid % 4;
    const int m = blockIdx.y * 8, n = warp * COLS;
    float acc[C][4] = {};
    // Keep the original interleaved K128 splits and order of the eight-term reductions.
    #pragma unroll UNROLL
    for (int it = 0; it < ((K + S * 128 - 1) / (S * 128)) * 2; ++it) {
        int k = (it / 2 * S + split) * 2 + it % 2;
        if (k >= K / 64) break;
        U word[C];
        #pragma unroll
        for (int c = 0; c < C; ++c) word[c] = bits[(k * N + n + c * 16) * 2 + tid];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int off = (m + group) * (K / 2) + k * 32 + (s / 2) * 16 + 2 * lane + s % 2;
            U a = 0, b = 0;
            if (M % 8 == 0 || m + group < M) {
                a = x[off];
                b = x[off + 8];
            }
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                U w[4];
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    w[h] = 0x3c003c00u | ((word[c] << (15 - 4 * s - h)) & 0x80008000u);
                }
                auto* d = acc[c];
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                             "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                             : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                             : "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(a), "r"(b));
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            int col = n + c * 16 + group + (h / 2) * 8, row = m + 2 * lane + h % 2;
            if (M % 8 != 0 && row >= M) continue;
            if (S == 1) {
                unsigned short y;
                asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(y) : "f"(acc[c][h] * (scale[col] * 0.5f)));
                reinterpret_cast<unsigned short*>(out)[row * N + col] = y;
            } else {
                out[(split * M + row) * N + col] = acc[c][h];
            }
        }
    }
}

extern "C" __global__ void sign_mm(const U* x, const U* w0, float* p0, const U* w1, float* p1,
                                  const U* w2, float* p2, const float* scale) {
    const int warp = blockIdx.x * WARPS + threadIdx.x / 32, s = blockIdx.z;
    constexpr int stride = M * (K / 2);
#if GROUPS == 3
    // Q uses eight splits. The remaining warps cover two banks of eight splits for each K/V.
    if (warp < 2048 / COLS) {
        project<2048, 8>(x, w0, p0, warp, s, scale);
    } else {
        int tile = warp - 2048 / COLS, bank = tile / (256 / COLS);
        bool v = bank >= 2;
        project<256, 16>(x + (v ? 2 : 1) * stride, v ? w2 : w1, v ? p2 : p1,
                         tile % (256 / COLS), s + (bank % 2) * 8, scale);
    }
#elif GROUPS == 2
    bool up = warp >= N0 / COLS;
    project<N0, S0>(x + (up ? stride : 0), up ? w1 : w0, up ? p1 : p0, warp % (N0 / COLS), s, scale);
#else
    project<N0, S0>(x, w0, p0, warp, s, scale);
#endif
}
