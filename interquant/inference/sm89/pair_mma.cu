// One word per lane covers two K32 steps: metadata uses lanes 0/1 then 2/3.
using U = unsigned;
constexpr int Tokens = ROWS / 8, Channels = COLS / 16;
using Acc = U[Channels][Tokens][2];

template<int Step>
__device__ __forceinline__ void multiply(const uint4* x, int m, int k, const U (&word)[Channels], Acc& acc) {
    const int group = (threadIdx.x % 32) / 4, lane = threadIdx.x % 4;
    uint4 b[Tokens];
    #pragma unroll
    for (int j = 0; j < Tokens; ++j) {
        int row = m + group + 8 * j;
        // Group the K32 tile index before adding the row stride (SM89 register allocation).
        b[j] = x[((row < M ? row : 0) * (K / 32) + (k * 2 + Step)) * 4 + lane];
    }
    #pragma unroll
    for (int i = 0; i < Channels; ++i) {
        U w = word[i], meta = (w & 0x55555555u) | 0x88888888u;
        U a[4];
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            a[h] = 0x3c003c00u | ((w << (14 - 8 * Step - 2 * h)) & 0x80008000u);
        }
        #pragma unroll
        for (int j = 0; j < Tokens; ++j) {
            auto* c = acc[i][j];
            asm volatile("mma.sp.sync.aligned.m16n8k32.row.col.f16.f16.f16.f16 "
                         "{%0,%1},{%2,%3,%4,%5},{%6,%7,%8,%9},{%0,%1},%10,%11;"
                         : "+r"(c[0]), "+r"(c[1])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                           "r"(b[j].x), "r"(b[j].y), "r"(b[j].z), "r"(b[j].w), "r"(meta), "n"(Step));
        }
    }
}

extern "C" __global__ __launch_bounds__(32 * WARPS)
void spmm(const uint4* x, const U* bits, const float* scale, unsigned short* out,
          const unsigned short* aux) {
    const int tid = threadIdx.x % 32, group = tid / 4, lane = tid % 4;
    const int m = blockIdx.y * ROWS;
    const int n = ((blockIdx.x + blockIdx.z * gridDim.x) * WARPS + threadIdx.x / 32) * COLS;
    constexpr int stride = ((N + 127) & ~127) * 2;
    float acc[Channels][Tokens][4] = {};
    // Interleave independent 512-wide sums, then merge in the original FP32 order.
    constexpr int chains = CHAINS;
    constexpr int pairs = 512 / 64;
    #pragma unroll 1
    for (int start = 0; start < K / 64; start += chains * pairs) {
        Acc local[chains] = {};
        #pragma unroll UNROLL
        for (int offset = 0; offset < pairs; ++offset) {
            #pragma unroll
            for (int t = 0; t < chains; ++t) {
                int k = start + offset + t * pairs;
                if (K % (chains * pairs * 64) && k >= K / 64) continue;
                U word[Channels];
                #pragma unroll
                for (int i = 0; i < Channels; ++i) word[i] = bits[k * stride + n * 2 + 32 * i + tid];
                multiply<0>(x, m, k, word, local[t]);
                multiply<1>(x, m, k, word, local[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < chains; ++t) {
            #pragma unroll
            for (int i = 0; i < Channels; ++i) {
                #pragma unroll
                for (int j = 0; j < Tokens; ++j) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float a, b;
                        asm("{.reg .b16 lo,hi; mov.b32 {lo,hi},%2; cvt.f32.f16 %0,lo; cvt.f32.f16 %1,hi;}"
                            : "=f"(a), "=f"(b) : "r"(local[t][i][j][h]));
                        acc[i][j][2*h] += a;
                        acc[i][j][2*h+1] += b;
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < Channels; ++i) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            int col = n + 16 * i + group + (h >> 1) * 8;
            if (col >= N) continue;
            float sc = 0.5f * scale[col];
            float shift = HAS_BIAS ? __uint_as_float(U(aux[col]) << 16) : 0.0f;
            #pragma unroll
            for (int j = 0; j < Tokens; ++j) {
                int row = m + 8 * j + 2 * lane + (h & 1);
                unsigned short y;
                asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(y) : "f"(acc[i][j][h] * sc + shift));
                if (row < M) {
#if FUSE_GATE
                    // Bias-free Gemma: the last pointer supplies Up. Match Inductor's BF16 boundary.
                    float gate = __uint_as_float(U(y) << 16);
                    float up = __uint_as_float(U(aux[row * N + col]) << 16);
                    float z = 0.7978845608028654f * (gate + gate * gate * gate * 0.044715f);
                    float value = (0.5f * gate) * (1.f + tanhf(z)) * up;
                    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(y) : "f"(value));
#endif
                    out[row * N + col] = y;
                }
            }
        }
    }
}
