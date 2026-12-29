#include <cmath>
static int compareFormats(CUdevice d,CUmodule mod){
    int major,minor;
    OK(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,d));
    OK(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,d));
    if(major<8){std::fprintf(stderr,"SM 80+ required");return 2;}
    CUfunction kernel;
    OK(cuModuleGetFunction(&kernel,mod,"formats"));
    const int blocks=2048, threads=128, calls=48;
    int count=32;
    CUdeviceptr output;
    OK(cuMemAlloc(&output,blocks*threads*4));
    CUevent a,b;
    OK(cuEventCreate(&a,0));OK(cuEventCreate(&b,0));
    for(int mode=1;mode<=(major*10+minor>=89?3:2);mode++){
        void *args[]={&output,&mode,&count};
        std::vector<double> rates;
        for(int round=-2;round<7;round++){
            OK(cuEventRecord(a,0));
            for(int i=0;i<calls;i++)OK(cuLaunchKernel(kernel,blocks,1,1,threads,1,1,0,0,args,nullptr));
            OK(cuEventRecord(b,0));OK(cuEventSynchronize(b));
            float ms=0;OK(cuEventElapsedTime(&ms,a,b));
            if(ms<=0)return 3;
            if(round>=0)rates.push_back((double)blocks*threads/32*16*8*32*count*2*calls/1e9/ms);
        }
        std::sort(rates.begin(),rates.end());
        std::vector<float> v(blocks*threads);
        OK(cuMemcpyDtoH(v.data(),output,v.size()*4));
        double ss=0,rr=0;
        for(size_t j=0;j<v.size();j++){
            int i=(int)j/32;
            double ref=((i*37%251)-125)/127.*((i*97%241)-120)/127.*count*32;
            ss+=(v[j]-ref)*(v[j]-ref);rr+=ref*ref;
        }
        double e=100*std::sqrt(ss/rr);
        if(!std::isfinite(e)||e>10){std::fprintf(stderr,"MMA result mismatch %d %f [%g %g %g] ", mode,e,v[0],v[32],v[64]);return 4;}
        std::printf("%d|%.4f|%.5f\n",mode,rates[3],e);
    }
    OK(cuMemFree(output));return 0;
}
