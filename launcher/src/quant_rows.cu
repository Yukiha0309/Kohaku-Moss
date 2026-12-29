// Single read BF16 -> INT8 row quantizer for the unrotated MOSS projections.
// One block per row. Keep 4 BF16 lanes per vector in registers across the max
// reduction. Backward folds the per-output-channel weight scale into that read.
__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    return v;
}

template<int K, int THREADS, bool SCALED>
__device__ __forceinline__ void pack_row(const uint2* __restrict__ x,
                                        const float4* __restrict__ scales,
                                        unsigned* __restrict__ codes,
                                        float* __restrict__ step) {
    constexpr int V = K / (4 * THREADS);
    static_assert(K % (4 * THREADS) == 0 && THREADS % 32 == 0, "incomplete vector");
    __shared__ float peaks[32];
    const unsigned t = threadIdx.x;
    const unsigned long long base = (unsigned long long)blockIdx.x * (K / 4);
    float a[V][4], peak = 0.f;
    #pragma unroll
    for (int i = 0; i < V; ++i) {
        const unsigned j = i * THREADS + t;
        const uint2 b = x[base + j];
        a[i][0] = __uint_as_float(b.x << 16);
        a[i][1] = __uint_as_float(b.x & 0xffff0000u);
        a[i][2] = __uint_as_float(b.y << 16);
        a[i][3] = __uint_as_float(b.y & 0xffff0000u);
        if (SCALED) {
            const float4 s = scales[j];
            a[i][0] *= s.x; a[i][1] *= s.y;
            a[i][2] *= s.z; a[i][3] *= s.w;
        }
        #pragma unroll
        for (int l = 0; l < 4; ++l) peak = fmaxf(peak, fabsf(a[i][l]));
    }
    peak = warp_max(peak);
    if ((t & 31) == 0) peaks[t / 32] = peak;
    __syncthreads();
    if (t < 32) {
        float mx = warp_max(t < THREADS / 32 ? peaks[t] : 0.f);
        if (!t) {
            float s = __fdiv_rn(fmaxf(mx, 1.e-12f), 127.f);
            step[blockIdx.x] = s;
            peaks[0] = s;
        }
    }
    __syncthreads();
    const float s = peaks[0];
    #pragma unroll
    for (int i = 0; i < V; ++i) {
        unsigned word = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int q = __float2int_rn(__fdiv_rn(a[i][l], s));
            word |= ((unsigned)max(-127, min(q, 127)) & 255u) << (8 * l);
        }
        codes[base + i * THREADS + t] = word;
    }
}

extern "C" __global__ void kohaku_rows(const uint2* x, const float4* scales,
                                       unsigned* codes, float* step, int k, int scaled) {
    // Only these exact widths and block sizes are dispatched by cuda_rows.py.
    #define ROW(K,T) if (k == K) { \
        if (scaled) pack_row<K,T,true>(x, scales, codes, step); \
        else pack_row<K,T,false>(x, scales, codes, step); \
        return; }
    ROW(3072,256)
    ROW(4096,256)
    ROW(8192,512)
    ROW(16384,512)
    #undef ROW
}
