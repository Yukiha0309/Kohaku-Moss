// Fixed per-warp scalar tile. A, B have identical values across each matrix.
// These are tensor-core instruction benchmarks, not full GEMM or training rates.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
extern "C" __global__ void formats(float *out, int mode,int count) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x, warp=i/32;
    float a=((int)(warp*37%251)-125)/127.f;
    float b=((int)(warp*97%241)-120)/127.f;
    float x=0,y=0,z=0,w=0;
    if(mode==1){
#if __CUDA_ARCH__ >= 800
        unsigned A=__bfloat16_as_ushort(__float2bfloat16(a))*65537u;
        unsigned B=__bfloat16_as_ushort(__float2bfloat16(b))*65537u;
        for(int k=0;k<count*2;k++)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%4,%4,%4},{%5,%5},{%0,%1,%2,%3};"
              : "+f"(x),"+f"(y),"+f"(z),"+f"(w): "r"(A),"r"(B));
#endif
    }else if(mode==2){
#if __CUDA_ARCH__ >= 800
        unsigned A=(unsigned char)__float2int_rn(a*119)*0x01010101u;
        unsigned B=(unsigned char)__float2int_rn(b*119)*0x01010101u;
        int p=0,q=0,r=0,s=0;
        for(int k=0;k<count;k++)
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%4,%4,%4},{%5,%5},{%0,%1,%2,%3};"
              : "+r"(p),"+r"(q),"+r"(r),"+r"(s): "r"(A),"r"(B));
        x=p/(119.f*119.f);
#endif
    }else if(mode==3){
#if __CUDA_ARCH__ >= 890
        unsigned A=__nv_cvt_float_to_fp8(a,__NV_SATFINITE,__NV_E4M3)*0x01010101u;
        unsigned B=__nv_cvt_float_to_fp8(b,__NV_SATFINITE,__NV_E4M3)*0x01010101u;
        for(int k=0;k<count;k++)
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%4,%4,%4},{%5,%5},{%0,%1,%2,%3};"
              : "+f"(x),"+f"(y),"+f"(z),"+f"(w): "r"(A),"r"(B));
#endif
    }
    out[i]=x;
}
