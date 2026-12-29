#include <mma.h>
#include <cuda_fp16.h>
// One warp owns a tile. Keep four independent accumulators in registers.
// This measures the throughput of this kernel, not full GEMM or model FLOPs.
using namespace nvcuda;
extern "C" __global__ void tiles(float *out, int n, float scale) {
    using namespace wmma;
    fragment<matrix_a,16,16,16,half,row_major> a;
    fragment<matrix_b,16,16,16,half,col_major> b[4];
    fragment<accumulator,16,16,16,float> c[4];
    fill_fragment(a,__float2half(0.25f));
    for(int j=0;j<4;j++) {
        fill_fragment(b[j],__float2half(scale*(j+1)));
        fill_fragment(c[j],0.f);
    }
    for(int i=0;i<n;++i) {
        #pragma unroll
        for(int j=0;j<4;++j) mma_sync(c[j],a,b[j],c[j]);
    }
    const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    out[tid]=c[0].x[0]+c[1].x[0]+c[2].x[0]+c[3].x[0];
}
extern "C" __global__ void stream(const float4 *in, float4 *out) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    float4 x=in[i];
    out[i]=make_float4(x.x+1,x.y+1,x.z+1,x.w+1);
}

#include "formats.cuh"
