#include <cuda.h>
#include <algorithm>
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <cstring>
#define OK(expr) do {CUresult code=(expr); if (code!=CUDA_SUCCESS) {const char* name=nullptr; cuGetErrorName(code,&name); std::fprintf(stderr,"%s (%d)\n",name?name:"CUDA error",int(code)); return 1;} }while(0)
#include "formats.h"
int main(int argc, char**argv){
    OK(cuInit(0));
    int count=0;
    OK(cuDeviceGetCount(&count));
    if (argc==1) {
        for(int i=0;i<count;i++){
            CUdevice d; char name[256]; size_t bytes;
            OK(cuDeviceGet(&d,i)); OK(cuDeviceGetName(name,sizeof name,d)); OK(cuDeviceTotalMem(&bytes,d));
            std::printf("%d|%s|%zu\n",i,name,bytes>>20);
        }
        return count>0?0:1;
    }
    const int idx=std::atoi(argv[1]);
    CUdevice d; CUcontext ctx; CUmodule mod; CUfunction tiles,stream;
    OK(cuDeviceGet(&d,idx));
    OK(cuDevicePrimaryCtxRetain(&ctx,d)); OK(cuCtxSetCurrent(ctx));
    OK(cuModuleLoad(&mod,"bench.fatbin"));
    if(argc==3 && std::strcmp(argv[2],"formats")==0)return compareFormats(d,mod);
    OK(cuModuleGetFunction(&tiles,mod,"tiles")); OK(cuModuleGetFunction(&stream,mod,"stream"));
    constexpr int threads=256, blocks=2048;
    constexpr size_t bytes=128ull<<20;
    CUdeviceptr a,b;
    OK(cuMemAlloc(&a,bytes)); OK(cuMemAlloc(&b,bytes));
    OK(cuMemsetD32(a,0x3f800000u,bytes/4));
    int iterations=512;
    float scale=0.125f;
    void *mma[]={&b,&iterations,&scale},*mem[]={&a,&b};
    CUevent begin,end;
    OK(cuEventCreate(&begin,0)); OK(cuEventCreate(&end,0));
    for (int mode=0;mode<2;mode++){
        std::vector<double> samples;
        for(int r=-2;r<7;r++){
            OK(cuEventRecord(begin,0));
            const int calls=mode?36:12;
            for(int i=0;i<calls;i++){
                OK(cuLaunchKernel(mode?stream:tiles,mode?unsigned(bytes/16/threads):blocks,1,1,threads,1,1,0,0,mode?mem:mma,nullptr));
            }
            OK(cuEventRecord(end,0)); OK(cuEventSynchronize(end));
            float ms=0; OK(cuEventElapsedTime(&ms,begin,end));
            if(ms<=0) return 2;
            const double total=mode ? 2.*bytes/1e9 : double(blocks)*threads/32*4*iterations*2*16*16*16/1e12;
            if(r>=0) samples.push_back(total*calls*1000./ms);
        }
        std::vector<float> values(mode?bytes/4:blocks*threads);
        OK(cuMemcpyDtoH(values.data(),b,values.size()*4));
        for(auto value:values) if(value!=(mode?2.f:5.f*iterations)){std::fprintf(stderr,"Result mismatch\n");return 3;}
        std::sort(samples.begin(),samples.end());
        std::printf("%.3f|%.3f|%.3f\n",samples[3],samples[0],samples[6]); std::fflush(stdout);
    }
    OK(cuMemFree(a)); OK(cuMemFree(b)); OK(cuModuleUnload(mod)); OK(cuDevicePrimaryCtxRelease(d));
    return 0;
}
