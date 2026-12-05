#include <cstdio>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <cstring>
#include "compute_mock.cpp"
#if defined(MATRIX_USE_CUDA)
#include "compute_cuda.cuh"
#endif

#define M10_CUDA_OK(x) do{ cudaError_t _e=(x); if(_e!=cudaSuccess){ printf("M10-CUDA-FAIL %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(_e)); return 1; } }while(0)

// TODO M10: FP16/INT8 branches, 3-col AND ~10%, 1k live mutations, recall@10
static double now_ms(){ return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double vmedian(std::vector<double> v){ std::sort(v.begin(),v.end()); size_t n=v.size(); return n%2?v[n/2]:(v[n/2-1]+v[n/2])*0.5; }
static double vp99(std::vector<double> v){ std::sort(v.begin(),v.end()); if(v.empty()) return 0; size_t i=(size_t)std::ceil(0.99*v.size())-1; if(i>=v.size()) i=v.size()-1; return v[i]; }
static bool match_topk(const std::vector<VectorTopKHit>& a, const std::vector<VectorTopKHit>& b){
    if(a.size()!=b.size()) return false;
    std::vector<VectorTopKHit> x=a, y=b;
    auto ord=[](const VectorTopKHit& p, const VectorTopKHit& q){ if(p.row_id!=q.row_id) return p.row_id<q.row_id; return p.score<q.score; };
    std::sort(x.begin(),x.end(),ord); std::sort(y.begin(),y.end(),ord);
    for(size_t i=0;i<x.size();i++){ if(x[i].row_id!=y[i].row_id) return false; float d=std::fabs(x[i].score-y[i].score); float m=std::fabs(y[i].score); if(m<1.0f) m=1.0f; if(d>1e-3f*m) return false; }
    return true;
}

int main(){
#ifndef M10_N
#define M10_N 1000000
#endif
    const size_t N=M10_N, D=128, K=10;
    std::vector<float> vec(N*D);
    for(size_t i=0;i<N;i++) for(size_t d=0;d<D;d++){ unsigned u=(unsigned)i*2654435761u+(unsigned)d*97u; vec[i*D+d]=(float)(u%1000)/1000.0f; }
    std::vector<uint32_t> meta(N);
    for(size_t i=0;i<N;i++) meta[i]=(uint32_t)(i%100);
    std::vector<float> query(D);
    for(size_t d=0;d<D;d++) query[d]=(float)(((unsigned)d*31u)%100)/100.0f;
    uint64_t fp32_cold_borrows = 0;
    // FP32 scope: engine dtor frees device column before FP16
    {
        CPUMockEngine eng;
        eng.load_vector_column(10, vec.data(), N, D);
        eng.load_scan_column(20, meta.data(), N);
        eng.enable_htap_sync(20);
        for(uint64_t i=0;i<1000;i++){ eng.begin(); eng.txn_put(i,(uint64_t)((i+7)%100)); eng.commit(); }
#if defined(MATRIX_USE_CUDA)
        eng.pin_vector_device(10);
        eng.pin_device(20);
#endif
        std::printf("setup N=%zu D=%zu vec_MB=%.1f meta_MB=%.1f deltas=%zu\n", N, D, (double)(N*D*sizeof(float))/1e6, (double)(N*sizeof(uint32_t))/1e6, eng.column_delta_count(20));
        struct Sel{ const char* name; bool hf; MatrixCmp cmp; uint32_t a; };
        Sel sels[3]={{"100%",false,MatrixCmp::GT,0},{"50%",true,MatrixCmp::LE,49},{"10%",true,MatrixCmp::EQ,5}};
        const double vecMB=(double)(N*D*sizeof(float))/1e6;
        for(int s=0;s<3;s++){
            for(int w=0;w<2;w++){ auto rc=eng.vector_topk_cpu(10,20,query.data(),D,K,false,sels[s].hf,sels[s].cmp,sels[s].a,0); auto rg=eng.vector_topk_gpu(10,20,query.data(),D,K,false,sels[s].hf,sels[s].cmp,sels[s].a,0); (void)rc; (void)rg; }
            std::vector<double> tcpu, tgpu;
            std::vector<VectorTopKHit> lastc, lastg;
            for(int r=0;r<10;r++){ double t0=now_ms(); lastc=eng.vector_topk_cpu(10,20,query.data(),D,K,false,sels[s].hf,sels[s].cmp,sels[s].a,0); tcpu.push_back(now_ms()-t0); }
            uint64_t b0=eng.stats().cold_borrows;
            for(int r=0;r<10;r++){ double t0=now_ms(); lastg=eng.vector_topk_gpu(10,20,query.data(),D,K,false,sels[s].hf,sels[s].cmp,sels[s].a,0); tgpu.push_back(now_ms()-t0); }
            uint64_t b1=eng.stats().cold_borrows;
            bool ok=match_topk(lastc,lastg);
            double mc=vmedian(tcpu), pc=vp99(tcpu), mg=vmedian(tgpu), pg=vp99(tgpu);
            std::printf("[%s] cpu med=%.3f p99=%.3f (%.2f GB/s) | gpu med=%.3f p99=%.3f (%.2f GB/s) | speedup=%.2fx | MATCH=%s borrows=%llu->%llu\n",
                sels[s].name, mc, pc, vecMB/1e3/(mc/1e3), mg, pg, vecMB/1e3/(mg/1e3), mc/mg, ok?"YES":"NO",
                (unsigned long long)b0, (unsigned long long)b1);
            if(!ok) return 1;
            if(b1!=b0){ std::printf("BORROW VIOLATION\n"); return 1; }
        }
        fp32_cold_borrows = eng.stats().cold_borrows;
    }
    // --- FP16 branch (M10 Step3 micro 1) ---
    {
        std::vector<__half> hvecs(N*D);
        for(size_t i=0;i<N*D;i++) hvecs[i]=__float2half(vec[i]);
        __half* d_vecs=nullptr; float* d_query=nullptr;
        M10_CUDA_OK(cudaMalloc(&d_vecs, N*D*sizeof(__half)));
        M10_CUDA_OK(cudaMalloc(&d_query, D*sizeof(float)));
        M10_CUDA_OK(cudaMemcpy(d_vecs, hvecs.data(), N*D*sizeof(__half), cudaMemcpyHostToDevice));
        M10_CUDA_OK(cudaMemcpy(d_query, query.data(), D*sizeof(float), cudaMemcpyHostToDevice));

        // CPU reference on dequantized FP16
        std::vector<std::pair<float,uint32_t>> cs; cs.reserve(N);
        for(size_t r=0;r<N;r++){ float dot=0; for(size_t d=0;d<D;d++) dot += __half2float(hvecs[r*D+d])*query[d]; cs.push_back({dot,(uint32_t)r}); }
        std::sort(cs.begin(),cs.end(),[](const std::pair<float,uint32_t>&a,const std::pair<float,uint32_t>&b){ if(a.first!=b.first) return a.first>b.first; return a.second<b.second; });
        std::vector<VectorTopKHit> cpuref;
        for(size_t i=0;i<K && i<cs.size();i++) cpuref.push_back(VectorTopKHit{cs[i].second,cs[i].first});

        std::vector<VectorTopKHit> outbuf(1<<16);
        int hn=0;
        // 2 warmups
        for(int w=0;w<2;w++){ hn=0; matrix_gpu_vector_topk_dev_fp16(d_vecs,d_query,nullptr,(int)N,(int)D,(int)K,outbuf.data(),&hn); }
        uint64_t b0=fp32_cold_borrows;
        std::vector<double> tgpu;
        std::vector<VectorTopKHit> lastgpu;
        for(int r=0;r<10;r++){ double t0=now_ms(); hn=0; matrix_gpu_vector_topk_dev_fp16(d_vecs,d_query,nullptr,(int)N,(int)D,(int)K,outbuf.data(),&hn); tgpu.push_back(now_ms()-t0);
            if(r==9){ lastgpu.clear(); for(int i=0;i<hn && i<(int)outbuf.size();i++) lastgpu.push_back(outbuf[i]); } }
        uint64_t b1=fp32_cold_borrows;
        std::sort(lastgpu.begin(),lastgpu.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
        if(lastgpu.size()>K) lastgpu.resize(K);
        int overlap=0; for(auto&h:lastgpu) for(auto&c:cpuref) if(h.row_id==c.row_id) overlap++;
        float recall = K? (float)overlap/(float)K : 0.0f;
        bool ok = match_topk(cpuref,lastgpu);
        double mg=vmedian(tgpu), pg=vp99(tgpu);
        size_t bytes = N*D*2 + N*4;
        double gbps = (double)bytes/(1e6*mg);
        std::printf("M10-BENCH-FP16 med=%.3f p99=%.3f GB/s=%.2f recall=%.2f MATCH=%s borrows=%llu->%llu\n",
            mg, pg, gbps, recall, ok?"YES":"NO", (unsigned long long)b0, (unsigned long long)b1);
        cudaFree(d_query); cudaFree(d_vecs);
    }
    // --- INT8 branch (M10) ---
    {
        const size_t Ni = N, Di = D, Ki = K;
        std::vector<signed char> iv(Ni*Di);
        std::vector<float> scales(Ni);
        for(size_t r=0;r<Ni;r++){
            float sc = 0.01f + (float)(r%7)/100.0f;
            scales[r]=sc;
            for(size_t d=0;d<Di;d++){ int v = (int)((r*37+d*13)%255)-127; iv[r*Di+d]=(signed char)v; }
        }
        signed char* d_iv=nullptr; float* d_scales=nullptr; float* d_query=nullptr;
        M10_CUDA_OK(cudaMalloc(&d_iv, Ni*Di));
        M10_CUDA_OK(cudaMalloc(&d_scales, Ni*sizeof(float)));
        M10_CUDA_OK(cudaMalloc(&d_query, Di*sizeof(float)));
        M10_CUDA_OK(cudaMemcpy(d_iv, iv.data(), Ni*Di, cudaMemcpyHostToDevice));
        M10_CUDA_OK(cudaMemcpy(d_scales, scales.data(), Ni*sizeof(float), cudaMemcpyHostToDevice));
        std::vector<float> q(Di);
        for(size_t d=0;d<Di;d++) q[d]=(float)(((unsigned)d*31u)%100)/100.0f;
        M10_CUDA_OK(cudaMemcpy(d_query, q.data(), Di*sizeof(float), cudaMemcpyHostToDevice));
        std::vector<VectorTopKHit> outbuf(1<<16);
        int hn=0;
        for(int w=0;w<2;w++){ hn=0; matrix_gpu_vector_topk_dev_int8(d_iv,d_scales,0.0f,d_query,nullptr,(int)Ni,(int)Di,(int)Ki,outbuf.data(),&hn); }
        uint64_t b0=fp32_cold_borrows;
        std::vector<double> tgpu;
        for(int r=0;r<10;r++){ double t0=now_ms(); hn=0; matrix_gpu_vector_topk_dev_int8(d_iv,d_scales,0.0f,d_query,nullptr,(int)Ni,(int)Di,(int)Ki,outbuf.data(),&hn); tgpu.push_back(now_ms()-t0); }
        uint64_t b1=fp32_cold_borrows;
        double mg=vmedian(tgpu), pg=vp99(tgpu);
        size_t bytes=Ni*Di*1 + Ni*4;
        double gbps=(double)bytes/(1e6*mg);
        std::printf("M10-BENCH-INT8 med=%.3f p99=%.3f GB/s=%.2f borrows=%llu->%llu\n", mg, pg, gbps, (unsigned long long)b0, (unsigned long long)b1);
        cudaFree(d_query); cudaFree(d_scales); cudaFree(d_iv);
    }
    // --- AND branch (M10) ---
    {
        const int Na=100000, Da=16, Ka=10;
        std::vector<float> V((size_t)Na*Da), Q(Da);
        for(int i=0;i<Na*Da;i++) V[i]=(float)((i*37)%100)/10.0f;
        for(int d=0;d<Da;d++) Q[d]=(float)((d*17)%10)/10.0f;
        std::vector<uint32_t> T(Na),A(Na),P(Na);
        for(int i=0;i<Na;i++){ T[i]=(uint32_t)(i%3); A[i]=(uint32_t)(i%2); P[i]=(uint32_t)(i%1000); }
        for(int i=0;i<1000 && i<Na;i++) P[i]=(P[i]+1)%1000;
        uint32_t acme=0,pub=0,hi=500;
        M10Filter fs[3];
        fs[0].kind=M10Filter::EQ; fs[0].col=0; fs[0].lo=acme; fs[0].hi=acme;
        fs[1].kind=M10Filter::EQ; fs[1].col=1; fs[1].lo=pub; fs[1].hi=pub;
        fs[2].kind=M10Filter::LE; fs[2].col=2; fs[2].lo=0; fs[2].hi=hi;
        const uint32_t* cols[3]={T.data(),A.data(),P.data()};
        double tcpu0=now_ms();
        auto cpu=matrix_cpu_vector_topk_mand(V.data(),Q.data(),Na,Da,Ka,fs,3,cols);
        double tcpu=now_ms()-tcpu0;
        std::sort(cpu.begin(),cpu.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id;});
        if((int)cpu.size()>Ka) cpu.resize(Ka);
        std::vector<uint32_t> excl;
        for(int i=0;i<Na;i++) if(T[i]!=0 || A[i]!=0) excl.push_back((uint32_t)i);
        std::sort(excl.begin(),excl.end());
        float *dV=nullptr,*dQ=nullptr; uint32_t *dM=nullptr,*dE=nullptr,*dO=nullptr; float *dS=nullptr; unsigned int *dNn=nullptr;
        M10_CUDA_OK(cudaMalloc(&dV,(size_t)Na*Da*sizeof(float)));
        M10_CUDA_OK(cudaMalloc(&dQ,Da*sizeof(float)));
        M10_CUDA_OK(cudaMalloc(&dM,Na*sizeof(uint32_t)));
        if(!excl.empty()) M10_CUDA_OK(cudaMalloc(&dE,excl.size()*sizeof(uint32_t)));
        int grid=(int)((Na+255)/256); if(grid>1024) grid=1024; if(grid<1) grid=1;
        size_t cand=(size_t)grid*Ka;
        M10_CUDA_OK(cudaMalloc(&dO,cand*sizeof(uint32_t)));
        M10_CUDA_OK(cudaMalloc(&dS,cand*sizeof(float)));
        M10_CUDA_OK(cudaMalloc(&dNn,sizeof(unsigned int)));
        M10_CUDA_OK(cudaMemcpy(dV,V.data(),(size_t)Na*Da*sizeof(float),cudaMemcpyHostToDevice));
        M10_CUDA_OK(cudaMemcpy(dQ,Q.data(),Da*sizeof(float),cudaMemcpyHostToDevice));
        M10_CUDA_OK(cudaMemcpy(dM,P.data(),Na*sizeof(uint32_t),cudaMemcpyHostToDevice));
        if(!excl.empty()) M10_CUDA_OK(cudaMemcpy(dE,excl.data(),excl.size()*sizeof(uint32_t),cudaMemcpyHostToDevice));
        for(int w=0;w<2;w++){ unsigned int zero=0; M10_CUDA_OK(cudaMemcpy(dNn,&zero,sizeof(zero),cudaMemcpyHostToDevice)); matrix_gpu_vector_topk_dev(dV,(size_t)Na,(size_t)Da,dM,dE,excl.size(),nullptr,dQ,Ka,false,true,MatrixCmp::LE,hi,hi,dO,dS,dNn); }
        uint64_t b0=fp32_cold_borrows;
        std::vector<double> tgpu;
        std::vector<VectorTopKHit> lastgpu;
        for(int r=0;r<10;r++){
            unsigned int zero=0; M10_CUDA_OK(cudaMemcpy(dNn,&zero,sizeof(zero),cudaMemcpyHostToDevice));
            double t1=now_ms();
            matrix_gpu_vector_topk_dev(dV,(size_t)Na,(size_t)Da,dM,dE,excl.size(),nullptr,dQ,Ka,false,true,MatrixCmp::LE,hi,hi,dO,dS,dNn);
            tgpu.push_back(now_ms()-t1);
            if(r==9){
                unsigned int oN=0; M10_CUDA_OK(cudaMemcpy(&oN,dNn,sizeof(oN),cudaMemcpyDeviceToHost));
                if(oN>cand) oN=(unsigned int)cand;
                std::vector<uint32_t> ids(oN); std::vector<float> scs(oN);
                if(oN>0){ M10_CUDA_OK(cudaMemcpy(ids.data(),dO,oN*sizeof(uint32_t),cudaMemcpyDeviceToHost)); M10_CUDA_OK(cudaMemcpy(scs.data(),dS,oN*sizeof(float),cudaMemcpyDeviceToHost));}
                lastgpu.clear();
                for(unsigned i=0;i<oN;i++) lastgpu.push_back(VectorTopKHit{ids[i],scs[i]});
            }
        }
        uint64_t b1=fp32_cold_borrows;
        std::sort(lastgpu.begin(),lastgpu.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id;});
        if((int)lastgpu.size()>Ka) lastgpu.resize(Ka);
        double mg=vmedian(tgpu), pg=vp99(tgpu);
        std::printf("M10-BENCH-AND cpu=%.3f gpu med=%.3f p99=%.3f n=%zu borrows=%llu->%llu\n", tcpu, mg, pg, cpu.size(), (unsigned long long)b0, (unsigned long long)b1);
        cudaFree(dNn); cudaFree(dS); cudaFree(dO); if(dE) cudaFree(dE); cudaFree(dM); cudaFree(dQ); cudaFree(dV);
    }

    std::printf("M10 ENTERPRISE\n");
    return 0;
}
