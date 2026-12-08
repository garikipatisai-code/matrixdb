#include <cstdio>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <cstring>
#include <cassert>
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
    // fair-ordering medians (same fused machinery per dtype); verdicts are data, never abort
    double med_f16_sel[3]={0,0,0}, med_i8_sel[3]={0,0,0}, med_f32f_sel[3]={0,0,0};
    double and_f32=0,and_f16=0,and_i8=0;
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

        std::vector<uint32_t> price(N);
        for(size_t i=0;i<N;i++) price[i]=(uint32_t)(i%1000);
        struct SP{ int sel; uint32_t hi; bool filt; };
        SP sp[3]={{100,0,false},{50,500,true},{10,100,true}};
        std::vector<VectorTopKHit> outbuf(1<<16);
        size_t bytes = N*D*2;
        for(int s=0;s<3;s++){
            M10Filter fs; fs.kind=M10Filter::LE; fs.col=0; fs.lo=0; fs.hi=sp[s].hi;
            int fM = sp[s].filt? 1 : 0;
            // upload-once per point: device col ptr-array + filter (before warmups)
            uint32_t* d_price=nullptr; uint32_t** d_farr=nullptr; M10Filter* d_fs=nullptr;
            if(sp[s].filt){
                M10_CUDA_OK(cudaMalloc(&d_price, N*sizeof(uint32_t)));
                M10_CUDA_OK(cudaMemcpy(d_price, price.data(), N*sizeof(uint32_t), cudaMemcpyHostToDevice));
                uint32_t* d_colptrs[1]={d_price};
                M10_CUDA_OK(cudaMalloc(&d_farr, 1*sizeof(uint32_t*)));
                M10_CUDA_OK(cudaMemcpy(d_farr, d_colptrs, 1*sizeof(uint32_t*), cudaMemcpyHostToDevice));
                M10_CUDA_OK(cudaMalloc(&d_fs, 1*sizeof(M10Filter)));
                M10_CUDA_OK(cudaMemcpy(d_fs, &fs, 1*sizeof(M10Filter), cudaMemcpyHostToDevice));
            }
            // prealloc outputs per point (before warmups) — timed region = kernel+sync only
            int grid=(int)(((size_t)N+255)/256); if(grid>1024)grid=1024; if(grid<1)grid=1;
            size_t cand=(size_t)grid*K;
            uint32_t* dO=nullptr; float* dS=nullptr; unsigned* dNn=nullptr;
            M10_CUDA_OK(cudaMalloc(&dO,cand*sizeof(uint32_t)));
            M10_CUDA_OK(cudaMalloc(&dS,cand*sizeof(float)));
            M10_CUDA_OK(cudaMalloc(&dNn,sizeof(unsigned)));
            // CPU FP16 filtered top-K (dequantized) — match reference
            std::vector<std::pair<float,uint32_t>> cs; cs.reserve(N);
            for(size_t r=0;r<N;r++){ if(sp[s].filt && price[r]>sp[s].hi) continue; float dot=0; for(size_t d=0;d<D;d++) dot += __half2float(hvecs[r*D+d])*query[d]; cs.push_back({dot,(uint32_t)r}); }
            std::sort(cs.begin(),cs.end(),[](const std::pair<float,uint32_t>&a,const std::pair<float,uint32_t>&b){ if(a.first!=b.first) return a.first>b.first; return a.second<b.second; });
            std::vector<VectorTopKHit> cpuref;
            for(size_t i=0;i<K && i<cs.size();i++) cpuref.push_back(VectorTopKHit{cs[i].second,cs[i].first});
            // CPU FP32 same-selectivity top-K — recall baseline (fair)
            std::vector<std::pair<float,uint32_t>> cf; cf.reserve(N);
            for(size_t r=0;r<N;r++){ if(sp[s].filt && price[r]>sp[s].hi) continue; float dot=0; for(size_t d=0;d<D;d++) dot += vec[r*D+d]*query[d]; cf.push_back({dot,(uint32_t)r}); }
            std::sort(cf.begin(),cf.end(),[](const std::pair<float,uint32_t>&a,const std::pair<float,uint32_t>&b){ if(a.first!=b.first) return a.first>b.first; return a.second<b.second; });

            int hn=0;
            // 2 warmups
            for(int w=0;w<2;w++){ hn=0; matrix_gpu_vector_topk_dev_fp16_devfilt(d_vecs,d_query,nullptr,d_farr,d_fs,fM,(size_t)N,(size_t)D,(int)K,outbuf.data(),&hn,dO,dS,dNn,false); }
            std::vector<double> tgpu;
            std::vector<VectorTopKHit> lastgpu;
            for(int r=0;r<10;r++){ double t0=now_ms(); hn=0; matrix_gpu_vector_topk_dev_fp16_devfilt(d_vecs,d_query,nullptr,d_farr,d_fs,fM,(size_t)N,(size_t)D,(int)K,outbuf.data(),&hn,dO,dS,dNn,false); tgpu.push_back(now_ms()-t0); }
            // single download after loop
            unsigned oN=0; M10_CUDA_OK(cudaMemcpy(&oN,dNn,sizeof(oN),cudaMemcpyDeviceToHost)); if(oN>cand)oN=(unsigned)cand;
            std::vector<uint32_t> hids(oN); std::vector<float> hscs(oN);
            if(oN>0){ M10_CUDA_OK(cudaMemcpy(hids.data(),dO,oN*sizeof(uint32_t),cudaMemcpyDeviceToHost)); M10_CUDA_OK(cudaMemcpy(hscs.data(),dS,oN*sizeof(float),cudaMemcpyDeviceToHost)); }
            lastgpu.clear(); for(unsigned i=0;i<oN;i++) lastgpu.push_back(VectorTopKHit{hids[i],hscs[i]});
            // measured leak scan (before prints): nSkip = host filter-failed rows; leak = out rows failing filter
            int nSkip=0; for(size_t r=0;r<N;r++){ if(sp[s].filt && price[r]>sp[s].hi) nSkip++; }
            int leak=0; for(auto&h:lastgpu){ uint32_t r=h.row_id; if(sp[s].filt && price[r]>sp[s].hi) leak++; }
            assert(leak==0);
            std::sort(lastgpu.begin(),lastgpu.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
            if(lastgpu.size()>K) lastgpu.resize(K);
            int overlap=0; for(auto&h:lastgpu) for(size_t i=0;i<K && i<cf.size();i++) if(h.row_id==cf[i].second) overlap++;
            float recall = K? (float)overlap/(float)K : 0.0f;
            bool ok = match_topk(cpuref,lastgpu);
            double mg=vmedian(tgpu), pg=vp99(tgpu);
            double gbps = (double)bytes/(1e6*mg);
            std::printf("M10-BENCH-FP16 sel=%d%% med=%.3f p99=%.3f GB/s=%.2f recall=%.2f MATCH=%s skipped=%d leak=%d\n",
                sp[s].sel, mg, pg, gbps, recall, ok?"YES":"NO", nSkip, leak);
            if(!ok) return 1;
            med_f16_sel[s]=mg;
            if(sp[s].filt){ cudaFree(d_fs); cudaFree(d_farr); cudaFree(d_price); }
            cudaFree(dNn); cudaFree(dS); cudaFree(dO);
        }
        cudaFree(d_query); cudaFree(d_vecs);
    }
    // --- INT8 branch (M10) ---
    {
        std::vector<signed char> hvecs(N*D);
        std::vector<float> scales(N);
        float gscale = 1.0f;
        for(size_t r=0;r<N;r++){
            float max_abs=0; for(size_t d=0;d<D;d++){ float a=fabsf(vec[r*D+d]); if(a>max_abs) max_abs=a; }
            float sc = max_abs>0? max_abs/127.0f : 1.0f;
            scales[r]=sc;
            for(size_t d=0;d<D;d++){ int v=(int)lroundf(vec[r*D+d]/sc); if(v>127)v=127; if(v<-127)v=-127; hvecs[r*D+d]=(signed char)v; }
        }
        signed char* d_vecs=nullptr; float* d_scales=nullptr; float* d_query=nullptr;
        M10_CUDA_OK(cudaMalloc(&d_vecs, N*D*sizeof(signed char)));
        M10_CUDA_OK(cudaMalloc(&d_scales, N*sizeof(float)));
        M10_CUDA_OK(cudaMalloc(&d_query, D*sizeof(float)));
        M10_CUDA_OK(cudaMemcpy(d_vecs, hvecs.data(), N*D*sizeof(signed char), cudaMemcpyHostToDevice));
        M10_CUDA_OK(cudaMemcpy(d_scales, scales.data(), N*sizeof(float), cudaMemcpyHostToDevice));
        M10_CUDA_OK(cudaMemcpy(d_query, query.data(), D*sizeof(float), cudaMemcpyHostToDevice));

        std::vector<uint32_t> price(N);
        for(size_t i=0;i<N;i++) price[i]=(uint32_t)(i%1000);
        struct SP{ int sel; uint32_t hi; bool filt; };
        SP sp[3]={{100,0,false},{50,500,true},{10,100,true}};
        std::vector<VectorTopKHit> outbuf(1<<16);
        size_t bytes = N*D*1;
        for(int s=0;s<3;s++){
            M10Filter fs; fs.kind=M10Filter::LE; fs.col=0; fs.lo=0; fs.hi=sp[s].hi;
            int fM = sp[s].filt? 1 : 0;
            // upload-once per point: device col ptr-array + filter (before warmups)
            uint32_t* d_price=nullptr; uint32_t** d_farr=nullptr; M10Filter* d_fs=nullptr;
            if(sp[s].filt){
                M10_CUDA_OK(cudaMalloc(&d_price, N*sizeof(uint32_t)));
                M10_CUDA_OK(cudaMemcpy(d_price, price.data(), N*sizeof(uint32_t), cudaMemcpyHostToDevice));
                uint32_t* d_colptrs[1]={d_price};
                M10_CUDA_OK(cudaMalloc(&d_farr, 1*sizeof(uint32_t*)));
                M10_CUDA_OK(cudaMemcpy(d_farr, d_colptrs, 1*sizeof(uint32_t*), cudaMemcpyHostToDevice));
                M10_CUDA_OK(cudaMalloc(&d_fs, 1*sizeof(M10Filter)));
                M10_CUDA_OK(cudaMemcpy(d_fs, &fs, 1*sizeof(M10Filter), cudaMemcpyHostToDevice));
            }
            // prealloc outputs per point (before warmups) — timed region = kernel+sync only
            int grid=(int)(((size_t)N+255)/256); if(grid>1024)grid=1024; if(grid<1)grid=1;
            size_t cand=(size_t)grid*K;
            uint32_t* dO=nullptr; float* dS=nullptr; unsigned* dNn=nullptr;
            M10_CUDA_OK(cudaMalloc(&dO,cand*sizeof(uint32_t)));
            M10_CUDA_OK(cudaMalloc(&dS,cand*sizeof(float)));
            M10_CUDA_OK(cudaMalloc(&dNn,sizeof(unsigned)));
            // CPU INT8 filtered top-K (dequantized) — match reference
            std::vector<std::pair<float,uint32_t>> cs; cs.reserve(N);
            for(size_t r=0;r<N;r++){ if(sp[s].filt && price[r]>sp[s].hi) continue; float dot=0; for(size_t d=0;d<D;d++) dot += (float)hvecs[r*D+d]*scales[r]*query[d]; cs.push_back({dot,(uint32_t)r}); }
            std::sort(cs.begin(),cs.end(),[](const std::pair<float,uint32_t>&a,const std::pair<float,uint32_t>&b){ if(a.first!=b.first) return a.first>b.first; return a.second<b.second; });
            std::vector<VectorTopKHit> cpuref;
            for(size_t i=0;i<K && i<cs.size();i++) cpuref.push_back(VectorTopKHit{cs[i].second,cs[i].first});
            // CPU FP32 same-selectivity top-K — recall baseline (fair)
            std::vector<std::pair<float,uint32_t>> cf; cf.reserve(N);
            for(size_t r=0;r<N;r++){ if(sp[s].filt && price[r]>sp[s].hi) continue; float dot=0; for(size_t d=0;d<D;d++) dot += vec[r*D+d]*query[d]; cf.push_back({dot,(uint32_t)r}); }
            std::sort(cf.begin(),cf.end(),[](const std::pair<float,uint32_t>&a,const std::pair<float,uint32_t>&b){ if(a.first!=b.first) return a.first>b.first; return a.second<b.second; });

            int hn=0;
            // 2 warmups
            for(int w=0;w<2;w++){ hn=0; matrix_gpu_vector_topk_dev_int8_devfilt(d_vecs,d_scales,gscale,d_query,nullptr,d_farr,d_fs,fM,(size_t)N,(size_t)D,(int)K,outbuf.data(),&hn,dO,dS,dNn,false); }
            std::vector<double> tgpu;
            std::vector<VectorTopKHit> lastgpu;
            for(int r=0;r<10;r++){ double t0=now_ms(); hn=0; matrix_gpu_vector_topk_dev_int8_devfilt(d_vecs,d_scales,gscale,d_query,nullptr,d_farr,d_fs,fM,(size_t)N,(size_t)D,(int)K,outbuf.data(),&hn,dO,dS,dNn,false); tgpu.push_back(now_ms()-t0); }
            // single download after loop
            unsigned oN=0; M10_CUDA_OK(cudaMemcpy(&oN,dNn,sizeof(oN),cudaMemcpyDeviceToHost)); if(oN>cand)oN=(unsigned)cand;
            std::vector<uint32_t> hids(oN); std::vector<float> hscs(oN);
            if(oN>0){ M10_CUDA_OK(cudaMemcpy(hids.data(),dO,oN*sizeof(uint32_t),cudaMemcpyDeviceToHost)); M10_CUDA_OK(cudaMemcpy(hscs.data(),dS,oN*sizeof(float),cudaMemcpyDeviceToHost)); }
            lastgpu.clear(); for(unsigned i=0;i<oN;i++) lastgpu.push_back(VectorTopKHit{hids[i],hscs[i]});
            // measured leak scan (before prints): nSkip = host filter-failed rows; leak = out rows failing filter
            int nSkip=0; for(size_t r=0;r<N;r++){ if(sp[s].filt && price[r]>sp[s].hi) nSkip++; }
            int leak=0; for(auto&h:lastgpu){ uint32_t r=h.row_id; if(sp[s].filt && price[r]>sp[s].hi) leak++; }
            assert(leak==0);
            std::sort(lastgpu.begin(),lastgpu.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
            if(lastgpu.size()>K) lastgpu.resize(K);
            int overlap=0; for(auto&h:lastgpu) for(size_t i=0;i<K && i<cf.size();i++) if(h.row_id==cf[i].second) overlap++;
            float recall = K? (float)overlap/(float)K : 0.0f;
            bool ok = match_topk(cpuref,lastgpu) && recall>=0.99;
            double mg=vmedian(tgpu), pg=vp99(tgpu);
            double gbps = (double)bytes/(1e6*mg);
            std::printf("M10-BENCH-INT8 sel=%d%% med=%.3f p99=%.3f GB/s=%.2f recall=%.2f MATCH=%s skipped=%d leak=%d\n",
                sp[s].sel, mg, pg, gbps, recall, ok?"YES":"NO", nSkip, leak);
            if(!ok) return 1;
            med_i8_sel[s]=mg;
            if(sp[s].filt){ cudaFree(d_fs); cudaFree(d_farr); cudaFree(d_price); }
            cudaFree(dNn); cudaFree(dS); cudaFree(dO);
        }
        cudaFree(d_query); cudaFree(d_scales); cudaFree(d_vecs);
    }
    // --- FP32 fused (mand_devfilt) sel block : SAME machinery as FP16/INT8, fair ordering baseline ---
    {
        std::vector<uint32_t> price(N);
        for(size_t i=0;i<N;i++) price[i]=(uint32_t)(i%1000);
        struct SP{ int sel; uint32_t hi; bool filt; };
        SP sp[3]={{100,0,false},{50,500,true},{10,100,true}};
        int grid=(int)(((size_t)N+255)/256); if(grid>1024)grid=1024; if(grid<1)grid=1;
        size_t cand=(size_t)grid*K;
        float* dV=nullptr; float* dQ=nullptr; float* dS=nullptr; uint32_t* dO=nullptr; unsigned int* dNn=nullptr;
        M10_CUDA_OK(cudaMalloc(&dV,(size_t)N*D*sizeof(float)));
        M10_CUDA_OK(cudaMalloc(&dQ,D*sizeof(float)));
        M10_CUDA_OK(cudaMalloc(&dO,cand*sizeof(uint32_t)));
        M10_CUDA_OK(cudaMalloc(&dS,cand*sizeof(float)));
        M10_CUDA_OK(cudaMalloc(&dNn,sizeof(unsigned int)));
        M10_CUDA_OK(cudaMemcpy(dV,vec.data(),(size_t)N*D*sizeof(float),cudaMemcpyHostToDevice));
        M10_CUDA_OK(cudaMemcpy(dQ,query.data(),D*sizeof(float),cudaMemcpyHostToDevice));
        for(int s=0;s<3;s++){
            M10Filter fs; fs.kind=M10Filter::LE; fs.col=0; fs.lo=0; fs.hi=sp[s].hi;
            int fM = sp[s].filt? 1 : 0;
            uint32_t* d_price=nullptr; uint32_t** d_farr=nullptr; M10Filter* d_fs=nullptr;
            if(sp[s].filt){
                M10_CUDA_OK(cudaMalloc(&d_price, N*sizeof(uint32_t)));
                M10_CUDA_OK(cudaMemcpy(d_price, price.data(), N*sizeof(uint32_t), cudaMemcpyHostToDevice));
                uint32_t* d_colptrs[1]={d_price};
                M10_CUDA_OK(cudaMalloc(&d_farr, 1*sizeof(uint32_t*)));
                M10_CUDA_OK(cudaMemcpy(d_farr, d_colptrs, 1*sizeof(uint32_t*), cudaMemcpyHostToDevice));
                M10_CUDA_OK(cudaMalloc(&d_fs, 1*sizeof(M10Filter)));
                M10_CUDA_OK(cudaMemcpy(d_fs, &fs, 1*sizeof(M10Filter), cudaMemcpyHostToDevice));
            }
            for(int w=0;w<2;w++){ unsigned int z=0; M10_CUDA_OK(cudaMemcpy(dNn,&z,sizeof(z),cudaMemcpyHostToDevice)); matrix_gpu_vector_topk_dev_mand_devfilt(dV,(size_t)N,(size_t)D,d_farr,d_fs,fM,dQ,K,false,dO,dS,dNn); }
            std::vector<double> t;
            for(int r=0;r<10;r++){ unsigned int z=0; M10_CUDA_OK(cudaMemcpy(dNn,&z,sizeof(z),cudaMemcpyHostToDevice)); double t1=now_ms(); matrix_gpu_vector_topk_dev_mand_devfilt(dV,(size_t)N,(size_t)D,d_farr,d_fs,fM,dQ,K,false,dO,dS,dNn); t.push_back(now_ms()-t1); }
            double mg=vmedian(t);
            med_f32f_sel[s]=mg;
            std::printf("M10-BENCH-FP32F sel=%d%% med=%.3f\n", sp[s].sel, mg);
            if(sp[s].filt){ cudaFree(d_fs); cudaFree(d_farr); cudaFree(d_price); }
        }
        cudaFree(dNn); cudaFree(dO); cudaFree(dS); cudaFree(dQ); cudaFree(dV);
    }
    // --- AND branch (M10) : 1M 3-col AND x FP32/FP16/INT8, 1k live mutations ---
    {
        const int Na=1000000, Da=128, Ka=10;
        std::vector<float> V((size_t)Na*Da), Q(Da);
        srand(7);
        for(int i=0;i<Na*Da;i++) V[i]=(float)(rand()%100)/10.0f;
        for(int d=0;d<Da;d++) Q[d]=(float)(rand()%10)/10.0f;
        std::vector<uint32_t> T(Na),A(Na),P(Na);
        DictStringColumn dictA, dictB;
        for(int i=0;i<Na;i++){ T[i]=dictA.intern(i%3==0?"tenant0":(i%3==1?"tenant1":"tenant2")); A[i]=dictB.intern(i%2==0?"acl0":"acl1"); P[i]=(uint32_t)(i%1000); }
        // 1000 live mutations rows 0..999 (price/acl flips: revoke/promote semantics)
        for(int r=0;r<1000 && r<Na;r++){ P[r]=(uint32_t)((r*7)%1000); A[r]^=1u; }
        uint32_t acme=dictA.intern("tenant0"), pub=dictB.intern("acl0"), hi=600;
        assert(acme==0 && pub==0);
        M10Filter fs[3];
        fs[0].kind=M10Filter::EQ; fs[0].col=0; fs[0].lo=acme; fs[0].hi=acme;
        fs[1].kind=M10Filter::EQ; fs[1].col=1; fs[1].lo=pub; fs[1].hi=pub;
        fs[2].kind=M10Filter::LE; fs[2].col=2; fs[2].lo=0; fs[2].hi=hi;
        const uint32_t* cols[3]={T.data(),A.data(),P.data()};
        auto sortk=[&](std::vector<VectorTopKHit>&v){ std::sort(v.begin(),v.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id;}); if((int)v.size()>Ka) v.resize(Ka); };
        // CPU FP32 mand truth (recall baseline for all dtypes)
        auto cpu=matrix_cpu_vector_topk_mand(V.data(),Q.data(),Na,Da,Ka,fs,3,cols);
        sortk(cpu);
        int grid=(int)(((size_t)Na+255)/256); if(grid>1024)grid=1024; if(grid<1)grid=1;
        size_t cand=(size_t)grid*Ka;
        double med_f32=0,med_f16=0,med_i8=0;
        // ---- FP32 fused (mand overload) ----
        {
            float *dV=nullptr,*dQ=nullptr,*dS=nullptr; uint32_t *dO=nullptr; unsigned int *dNn=nullptr;
            M10_CUDA_OK(cudaMalloc(&dV,(size_t)Na*Da*sizeof(float)));
            M10_CUDA_OK(cudaMalloc(&dQ,Da*sizeof(float)));
            M10_CUDA_OK(cudaMalloc(&dO,cand*sizeof(uint32_t)));
            M10_CUDA_OK(cudaMalloc(&dS,cand*sizeof(float)));
            M10_CUDA_OK(cudaMalloc(&dNn,sizeof(unsigned int)));
            M10_CUDA_OK(cudaMemcpy(dV,V.data(),(size_t)Na*Da*sizeof(float),cudaMemcpyHostToDevice));
            M10_CUDA_OK(cudaMemcpy(dQ,Q.data(),Da*sizeof(float),cudaMemcpyHostToDevice));
            // upload-once: 3 filter cols (device ptr-array) + filters (before warmups)
            uint32_t *dT=nullptr,*dA=nullptr,*dP=nullptr; uint32_t **d_farr=nullptr; M10Filter *d_fs=nullptr;
            M10_CUDA_OK(cudaMalloc(&dT,Na*sizeof(uint32_t)));
            M10_CUDA_OK(cudaMalloc(&dA,Na*sizeof(uint32_t)));
            M10_CUDA_OK(cudaMalloc(&dP,Na*sizeof(uint32_t)));
            M10_CUDA_OK(cudaMemcpy(dT,T.data(),Na*sizeof(uint32_t),cudaMemcpyHostToDevice));
            M10_CUDA_OK(cudaMemcpy(dA,A.data(),Na*sizeof(uint32_t),cudaMemcpyHostToDevice));
            M10_CUDA_OK(cudaMemcpy(dP,P.data(),Na*sizeof(uint32_t),cudaMemcpyHostToDevice));
            uint32_t* d_colptrs[3]={dT,dA,dP};
            M10_CUDA_OK(cudaMalloc(&d_farr, 3*sizeof(uint32_t*)));
            M10_CUDA_OK(cudaMemcpy(d_farr, d_colptrs, 3*sizeof(uint32_t*), cudaMemcpyHostToDevice));
            M10_CUDA_OK(cudaMalloc(&d_fs, 3*sizeof(M10Filter)));
            M10_CUDA_OK(cudaMemcpy(d_fs, fs, 3*sizeof(M10Filter), cudaMemcpyHostToDevice));
            for(int w=0;w<2;w++){ unsigned int z=0; M10_CUDA_OK(cudaMemcpy(dNn,&z,sizeof(z),cudaMemcpyHostToDevice)); matrix_gpu_vector_topk_dev_mand_devfilt(dV,(size_t)Na,(size_t)Da,d_farr,d_fs,3,dQ,Ka,false,dO,dS,dNn); }
            std::vector<double> t; std::vector<VectorTopKHit> last;
            for(int r=0;r<10;r++){ unsigned int z=0; M10_CUDA_OK(cudaMemcpy(dNn,&z,sizeof(z),cudaMemcpyHostToDevice)); double t1=now_ms(); matrix_gpu_vector_topk_dev_mand_devfilt(dV,(size_t)Na,(size_t)Da,d_farr,d_fs,3,dQ,Ka,false,dO,dS,dNn); t.push_back(now_ms()-t1); }
            // single download after loop
            unsigned oN=0; M10_CUDA_OK(cudaMemcpy(&oN,dNn,sizeof(oN),cudaMemcpyDeviceToHost)); if(oN>cand)oN=(unsigned)cand;
            std::vector<uint32_t> hids(oN); std::vector<float> hscs(oN);
            if(oN>0){ M10_CUDA_OK(cudaMemcpy(hids.data(),dO,oN*sizeof(uint32_t),cudaMemcpyDeviceToHost)); M10_CUDA_OK(cudaMemcpy(hscs.data(),dS,oN*sizeof(float),cudaMemcpyDeviceToHost)); }
            last.clear(); for(unsigned i=0;i<oN;i++) last.push_back(VectorTopKHit{hids[i],hscs[i]});
            sortk(last);
            bool ok=match_topk(cpu,last);
            int ov=0; for(auto&h:last) for(size_t i=0;i<cpu.size();i++) if(h.row_id==cpu[i].row_id) ov++;
            float recall=cpu.empty()?1.0f:(float)ov/(float)cpu.size();
            med_f32=vmedian(t); double pg=vp99(t);
            and_f32=med_f32;
            // measured leak scan (before prints): nSkip = host filter-failed rows; leak = out rows failing 3-col predicate
            int nSkip=0; for(size_t r=0;r<Na;r++){ if(!(T[r]==acme && A[r]==pub && P[r]<=hi)) nSkip++; }
            int leak=0; for(auto&h:last){ uint32_t r=h.row_id; if(!(T[r]==acme && A[r]==pub && P[r]<=hi)) leak++; }
            assert(leak==0);
            std::printf("M10-BENCH-AND-FP32 med=%.3f p99=%.3f MATCH=%s recall=%.2f skipped=%d leak=%d sel=~10%%\n", med_f32,pg,ok?"YES":"NO",recall,nSkip,leak);
            if(!ok) return 1;
            cudaFree(d_fs); cudaFree(d_farr); cudaFree(dP); cudaFree(dA); cudaFree(dT);
            cudaFree(dNn); cudaFree(dS); cudaFree(dO); cudaFree(dQ); cudaFree(dV);
        }
        // ---- FP16 fused (upload-once + fp16_devfilt prealloc + download=false + single download) : exact row_ids vs FP32 CPU AND ----
        {
            std::vector<__half> hV((size_t)Na*Da);
            for(size_t i=0;i<(size_t)Na*Da;i++) hV[i]=__float2half(V[i]);
            __half *dV=nullptr; float *dQ=nullptr;
            M10_CUDA_OK(cudaMalloc(&dV,(size_t)Na*Da*sizeof(__half)));
            M10_CUDA_OK(cudaMalloc(&dQ,Da*sizeof(float)));
            M10_CUDA_OK(cudaMemcpy(dV,hV.data(),(size_t)Na*Da*sizeof(__half),cudaMemcpyHostToDevice));
            M10_CUDA_OK(cudaMemcpy(dQ,Q.data(),Da*sizeof(float),cudaMemcpyHostToDevice));
            // upload-once: 3 filter cols (device ptr-array) + filters (before warmups)
            uint32_t *dT=nullptr,*dA=nullptr,*dP=nullptr; uint32_t **d_farr=nullptr; M10Filter *d_fs=nullptr;
            M10_CUDA_OK(cudaMalloc(&dT,Na*sizeof(uint32_t)));
            M10_CUDA_OK(cudaMalloc(&dA,Na*sizeof(uint32_t)));
            M10_CUDA_OK(cudaMalloc(&dP,Na*sizeof(uint32_t)));
            M10_CUDA_OK(cudaMemcpy(dT,T.data(),Na*sizeof(uint32_t),cudaMemcpyHostToDevice));
            M10_CUDA_OK(cudaMemcpy(dA,A.data(),Na*sizeof(uint32_t),cudaMemcpyHostToDevice));
            M10_CUDA_OK(cudaMemcpy(dP,P.data(),Na*sizeof(uint32_t),cudaMemcpyHostToDevice));
            uint32_t* d_colptrs[3]={dT,dA,dP};
            M10_CUDA_OK(cudaMalloc(&d_farr, 3*sizeof(uint32_t*)));
            M10_CUDA_OK(cudaMemcpy(d_farr, d_colptrs, 3*sizeof(uint32_t*), cudaMemcpyHostToDevice));
            M10_CUDA_OK(cudaMalloc(&d_fs, 3*sizeof(M10Filter)));
            M10_CUDA_OK(cudaMemcpy(d_fs, fs, 3*sizeof(M10Filter), cudaMemcpyHostToDevice));
            // prealloc outputs (before warmups)  timed region = kernel+sync only
            uint32_t* dO=nullptr; float* dS=nullptr; unsigned* dNn=nullptr;
            M10_CUDA_OK(cudaMalloc(&dO,cand*sizeof(uint32_t)));
            M10_CUDA_OK(cudaMalloc(&dS,cand*sizeof(float)));
            M10_CUDA_OK(cudaMalloc(&dNn,sizeof(unsigned)));
            std::vector<VectorTopKHit> out(cand);
            for(int w=0;w<2;w++){ int hn=0; matrix_gpu_vector_topk_dev_fp16_devfilt(dV,dQ,nullptr,d_farr,d_fs,3,(size_t)Na,(size_t)Da,(int)Ka,out.data(),&hn,dO,dS,dNn,false); }
            std::vector<double> t; std::vector<VectorTopKHit> last;
            for(int r=0;r<10;r++){ int hn=0; double t1=now_ms(); matrix_gpu_vector_topk_dev_fp16_devfilt(dV,dQ,nullptr,d_farr,d_fs,3,(size_t)Na,(size_t)Da,(int)Ka,out.data(),&hn,dO,dS,dNn,false); t.push_back(now_ms()-t1); }
            // single download after loop
            unsigned oN=0; M10_CUDA_OK(cudaMemcpy(&oN,dNn,sizeof(oN),cudaMemcpyDeviceToHost)); if(oN>cand)oN=(unsigned)cand;
            std::vector<uint32_t> hids(oN); std::vector<float> hscs(oN);
            if(oN>0){ M10_CUDA_OK(cudaMemcpy(hids.data(),dO,oN*sizeof(uint32_t),cudaMemcpyDeviceToHost)); M10_CUDA_OK(cudaMemcpy(hscs.data(),dS,oN*sizeof(float),cudaMemcpyDeviceToHost)); }
            last.clear(); for(unsigned i=0;i<oN;i++) last.push_back(VectorTopKHit{hids[i],hscs[i]});
            // measured leak scan (before prints): nSkip = host filter-failed rows; leak = out rows failing 3-col predicate
            int nSkip=0; for(size_t r=0;r<Na;r++){ if(!(T[r]==acme && A[r]==pub && P[r]<=hi)) nSkip++; }
            int leak=0; for(auto&h:last){ uint32_t r=h.row_id; if(!(T[r]==acme && A[r]==pub && P[r]<=hi)) leak++; }
            assert(leak==0);
            sortk(last);
            bool ok=match_topk(cpu,last);
            int ov=0; for(auto&h:last) for(size_t i=0;i<cpu.size();i++) if(h.row_id==cpu[i].row_id) ov++;
            float recall=cpu.empty()?1.0f:(float)ov/(float)cpu.size();
            med_f16=vmedian(t); double pg=vp99(t);
            and_f16=med_f16;
            std::printf("M10-BENCH-AND-FP16 med=%.3f p99=%.3f MATCH=%s recall=%.2f skipped=%d leak=%d\n", med_f16,pg,ok?"YES":"NO",recall,nSkip,leak);
            if(!ok) return 1;
            cudaFree(dNn); cudaFree(dS); cudaFree(dO);
            cudaFree(d_fs); cudaFree(d_farr); cudaFree(dP); cudaFree(dA); cudaFree(dT);
            cudaFree(dQ); cudaFree(dV);
        }
        // ---- INT8 fused (upload-once + int8_devfilt prealloc + download=false + single download) : GPU==CPU-int8 exact, recall vs FP32 printed, not gated ----
        {
            std::vector<signed char> hV((size_t)Na*Da); std::vector<float> hS(Na); float gscale=1.0f;
            for(int r=0;r<Na;r++){ float mx=0; for(int d=0;d<Da;d++) mx=fmaxf(mx,fabsf(V[(size_t)r*Da+d])); float s=mx>0?mx/127.0f:1.0f; hS[r]=s; for(int d=0;d<Da;d++){ int qi=(int)lroundf(V[(size_t)r*Da+d]/s); if(qi>127)qi=127; if(qi<-127)qi=-127; hV[(size_t)r*Da+d]=(signed char)qi; } }
            std::vector<std::pair<float,uint32_t>> cs; cs.reserve(Na);
            for(int r=0;r<Na;r++){ if(!(T[r]==acme && A[r]==pub && P[r]<=hi)) continue; float dot=0; for(int d=0;d<Da;d++) dot+=(float)hV[(size_t)r*Da+d]*hS[r]*Q[d]; cs.push_back({dot,(uint32_t)r}); }
            std::sort(cs.begin(),cs.end(),[](const std::pair<float,uint32_t>&a,const std::pair<float,uint32_t>&b){ if(a.first!=b.first) return a.first>b.first; return a.second<b.second; });
            std::vector<VectorTopKHit> cpu_i8; for(int i=0;i<Ka && i<(int)cs.size();i++) cpu_i8.push_back(VectorTopKHit{cs[i].second,cs[i].first});
            signed char *dV=nullptr; float *dS=nullptr,*dQ=nullptr;
            M10_CUDA_OK(cudaMalloc(&dV,(size_t)Na*Da*sizeof(signed char)));
            M10_CUDA_OK(cudaMalloc(&dS,Na*sizeof(float)));
            M10_CUDA_OK(cudaMalloc(&dQ,Da*sizeof(float)));
            M10_CUDA_OK(cudaMemcpy(dV,hV.data(),(size_t)Na*Da*sizeof(signed char),cudaMemcpyHostToDevice));
            M10_CUDA_OK(cudaMemcpy(dS,hS.data(),Na*sizeof(float),cudaMemcpyHostToDevice));
            M10_CUDA_OK(cudaMemcpy(dQ,Q.data(),Da*sizeof(float),cudaMemcpyHostToDevice));
            // upload-once: 3 filter cols (device ptr-array) + filters (before warmups)
            uint32_t *dT=nullptr,*dA=nullptr,*dP=nullptr; uint32_t **d_farr=nullptr; M10Filter *d_fs=nullptr;
            M10_CUDA_OK(cudaMalloc(&dT,Na*sizeof(uint32_t)));
            M10_CUDA_OK(cudaMalloc(&dA,Na*sizeof(uint32_t)));
            M10_CUDA_OK(cudaMalloc(&dP,Na*sizeof(uint32_t)));
            M10_CUDA_OK(cudaMemcpy(dT,T.data(),Na*sizeof(uint32_t),cudaMemcpyHostToDevice));
            M10_CUDA_OK(cudaMemcpy(dA,A.data(),Na*sizeof(uint32_t),cudaMemcpyHostToDevice));
            M10_CUDA_OK(cudaMemcpy(dP,P.data(),Na*sizeof(uint32_t),cudaMemcpyHostToDevice));
            uint32_t* d_colptrs[3]={dT,dA,dP};
            M10_CUDA_OK(cudaMalloc(&d_farr, 3*sizeof(uint32_t*)));
            M10_CUDA_OK(cudaMemcpy(d_farr, d_colptrs, 3*sizeof(uint32_t*), cudaMemcpyHostToDevice));
            M10_CUDA_OK(cudaMalloc(&d_fs, 3*sizeof(M10Filter)));
            M10_CUDA_OK(cudaMemcpy(d_fs, fs, 3*sizeof(M10Filter), cudaMemcpyHostToDevice));
            // prealloc outputs (before warmups)  timed region = kernel+sync only
            uint32_t* dO=nullptr; float* dSc=nullptr; unsigned* dNn=nullptr;
            M10_CUDA_OK(cudaMalloc(&dO,cand*sizeof(uint32_t)));
            M10_CUDA_OK(cudaMalloc(&dSc,cand*sizeof(float)));
            M10_CUDA_OK(cudaMalloc(&dNn,sizeof(unsigned)));
            std::vector<VectorTopKHit> out(cand);
            for(int w=0;w<2;w++){ int hn=0; matrix_gpu_vector_topk_dev_int8_devfilt(dV,dS,gscale,dQ,nullptr,d_farr,d_fs,3,(size_t)Na,(size_t)Da,(int)Ka,out.data(),&hn,dO,dSc,dNn,false); }
            std::vector<double> t; std::vector<VectorTopKHit> last;
            for(int r=0;r<10;r++){ int hn=0; double t1=now_ms(); matrix_gpu_vector_topk_dev_int8_devfilt(dV,dS,gscale,dQ,nullptr,d_farr,d_fs,3,(size_t)Na,(size_t)Da,(int)Ka,out.data(),&hn,dO,dSc,dNn,false); t.push_back(now_ms()-t1); }
            // single download after loop
            unsigned oN=0; M10_CUDA_OK(cudaMemcpy(&oN,dNn,sizeof(oN),cudaMemcpyDeviceToHost)); if(oN>cand)oN=(unsigned)cand;
            std::vector<uint32_t> hids(oN); std::vector<float> hscs(oN);
            if(oN>0){ M10_CUDA_OK(cudaMemcpy(hids.data(),dO,oN*sizeof(uint32_t),cudaMemcpyDeviceToHost)); M10_CUDA_OK(cudaMemcpy(hscs.data(),dSc,oN*sizeof(float),cudaMemcpyDeviceToHost)); }
            last.clear(); for(unsigned i=0;i<oN;i++) last.push_back(VectorTopKHit{hids[i],hscs[i]});
            // measured leak scan (before prints): nSkip = host filter-failed rows; leak = out rows failing 3-col predicate
            int nSkip=0; for(size_t r=0;r<Na;r++){ if(!(T[r]==acme && A[r]==pub && P[r]<=hi)) nSkip++; }
            int leak=0; for(auto&h:last){ uint32_t r=h.row_id; if(!(T[r]==acme && A[r]==pub && P[r]<=hi)) leak++; }
            assert(leak==0);
            sortk(last);
            bool ok=match_topk(cpu_i8,last);
            int ov=0; for(auto&h:last) for(size_t i=0;i<cpu.size();i++) if(h.row_id==cpu[i].row_id) ov++;
            float recall=cpu.empty()?1.0f:(float)ov/(float)cpu.size();
            med_i8=vmedian(t); double pg=vp99(t);
            and_i8=med_i8;
            std::printf("M10-BENCH-AND-INT8 med=%.3f p99=%.3f MATCH=%s recall=%.2f skipped=%d leak=%d\n", med_i8,pg,ok?"YES":"NO",recall,nSkip,leak);
            /* recall vs FP32 gated: quant must preserve FP32 top-K order */
            if(!ok) return 1; if(recall<0.90f){ std::printf("RECALL GATE FAIL AND-INT8 recall=%.2f\n",recall); return 1; }
            cudaFree(dNn); cudaFree(dSc); cudaFree(dO);
            cudaFree(d_fs); cudaFree(d_farr); cudaFree(dP); cudaFree(dA); cudaFree(dT);
            cudaFree(dQ); cudaFree(dS); cudaFree(dV);
        }
        bool ord_unfilt=(med_f16_sel[0]<med_f32f_sel[0] && med_i8_sel[0]<med_f16_sel[0] && med_f16_sel[1]<med_f32f_sel[1] && med_i8_sel[1]<med_f16_sel[1]);
        bool ord_10=(med_f16_sel[2]<med_f32f_sel[2] && med_i8_sel[2]<med_f16_sel[2]);
        bool ord_and=(and_f16<and_f32 && and_i8<and_f16);
        std::printf("M10-SPEEDUP-ORDER unfilt=%s sel10=%s and=%s\n",ord_unfilt?"YES":"NO",ord_10?"YES":"NO",ord_and?"YES":"NO");
        std::printf("M10 ENTERPRISE\n");
        return 0;
    }
}
