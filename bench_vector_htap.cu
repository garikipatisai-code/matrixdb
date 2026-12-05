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
    const size_t N=1000000, D=128, K=10;
    std::vector<float> vec(N*D);
    for(size_t i=0;i<N;i++) for(size_t d=0;d<D;d++){ unsigned u=(unsigned)i*2654435761u+(unsigned)d*97u; vec[i*D+d]=(float)(u%1000)/1000.0f; }
    std::vector<uint32_t> meta(N);
    for(size_t i=0;i<N;i++) meta[i]=(uint32_t)(i%100);
    std::vector<float> query(D);
    for(size_t d=0;d<D;d++) query[d]=(float)(((unsigned)d*31u)%100)/100.0f;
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
    std::printf("ALL VECTOR HTAP BENCH SELECTIVITIES MATCH\n");
    return 0;
}
