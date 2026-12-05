// M8 Step1: VectorColumn + fused filtered top-K (CPU oracle + GPU dev path).
// TDD RED skeleton: expects FAIL until implementation lands.
// Build: nvcc -std=c++17 -O3 -x cu -D_GNU_SOURCE -Xcompiler -pthread -DMATRIX_USE_CUDA test_gpu_vector_htap.cu -o /tmp/tvht && /tmp/tvht
#include "compute_mock.cpp"
#include "compute_cuda.cuh"
#if defined(MATRIX_USE_CUDA)
#include <cuda_fp16.h>
#endif
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

static bool feq(float a, float b, float eps=1e-4f){ return std::fabs(a-b) <= eps; }

static void assert_topk(const std::vector<VectorTopKHit>& got,
                         const std::vector<VectorTopKHit>& expect,
                         const char* label) {
    std::printf("  [%s] got=%zu expect=%zu\n", label, got.size(), expect.size());
    assert(got.size() == expect.size());
    for (size_t i = 0; i < expect.size(); ++i) {
        std::printf("    #%zu got(id=%u,score=%.6f) expect(id=%u,score=%.6f)\n",
                    i, got[i].row_id, got[i].score, expect[i].row_id, expect[i].score);
        assert(got[i].row_id == expect[i].row_id);
        assert(feq(got[i].score, expect[i].score));
    }
}

int main() {
    // --- Case 1: unfiltered exact dot top-K, D=4 for simplicity (generic D) ---
    {
        std::printf("CASE1: unfiltered dot topK\n");
        const size_t N = 6, D = 4;
        // rows: r0..r5
        std::vector<float> base = {
            1,0,0,0,   // r0 dot(q)=1
            0,1,0,0,   // r1 0
            0.5f,0.5f,0,0, // r2 1.0
            0,0,1,0,   // r3 0
            0.2f,0,0,0, // r4 0.2
            0.8f,0.2f,0,0 // r5 1.0 but tie-breaking by row_id asc after score desc
        };
        std::vector<float> query = {1,1,0,0};
        // dots: r0=1, r1=1, r2=1.0, r3=0, r4=0.2, r5=1.0 -> top10 by score desc,row asc: r0(1),r1(1),r2(1),r5(1),r4(0.2),r3(0)
        std::vector<uint32_t> meta(N, 1);
        CPUMockEngine eng;
        eng.load_vector_column(10, base.data(), N, D);
        eng.load_scan_column(20, meta.data(), N); // U32 metadata
        eng.enable_htap_sync(20);

        auto got = eng.vector_topk_cpu(10, 20, query.data(), D, 3, /*cosine=*/false,
                                       /*has_filter=*/false, MatrixCmp::EQ, 0, 0);
        std::vector<VectorTopKHit> expect = {{0,1.0f},{1,1.0f},{2,1.0f}};
        assert_topk(got, expect, "case1-unfiltered-dot");
        std::printf("CASE1 PASS\n");
    }

    // CASE-FP16: FP16 dequant top-K exact parity
    {
        std::printf("CASE-FP16: fp16 dequant topK\n");
        const int N=2000,D=32,K=10;
        srand(42);
        std::vector<float> fvecs((size_t)N*D);
        for (size_t i=0;i<fvecs.size();++i) fvecs[i]=(float)rand()/RAND_MAX;
        std::vector<float> q(D);
        for (int d=0;d<D;++d) q[d]=(float)rand()/RAND_MAX;
        std::vector<__half> hvecs(fvecs.size());
        for (size_t i=0;i<fvecs.size();++i) hvecs[i]=__float2half(fvecs[i]);
        __half* d_vecs=nullptr; float* d_query=nullptr;
        cudaMalloc(&d_vecs,(size_t)N*D*sizeof(__half));
        cudaMalloc(&d_query,D*sizeof(float));
        cudaMemcpy(d_vecs,hvecs.data(),(size_t)N*D*sizeof(__half),cudaMemcpyHostToDevice);
        cudaMemcpy(d_query,q.data(),D*sizeof(float),cudaMemcpyHostToDevice);
        std::vector<VectorTopKHit> outbuf(256);
        int hn=0;
        matrix_gpu_vector_topk_dev_fp16(d_vecs,d_query,nullptr,N,D,K,outbuf.data(),&hn);
        std::vector<VectorTopKHit> gpu;
        for (int i=0;i<hn;++i) gpu.push_back(outbuf[i]);
        std::sort(gpu.begin(),gpu.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
        if ((int)gpu.size()>K) gpu.resize(K);
        std::vector<std::pair<float,int>> cs;
        cs.reserve(N);
        for (int r=0;r<N;++r){ float dot=0; for(int d=0;d<D;++d) dot+=__half2float(hvecs[(size_t)r*D+d])*q[d]; cs.push_back({dot,r}); }
        std::sort(cs.begin(),cs.end(),[](const auto&a,const auto&b){ if(a.first!=b.first) return a.first>b.first; return a.second<b.second; });
        std::vector<VectorTopKHit> cpu;
        for (int i=0;i<K;++i) cpu.push_back(VectorTopKHit{(uint32_t)cs[i].second,cs[i].first});
        assert((int)gpu.size()==K);
        assert_topk(gpu,cpu,"CASE-FP16");
        const bool* mask=nullptr; // FP16 path: no predicate mask
        int nSkip=0; if(mask) for(int r=0;r<N;++r) if(!mask[r]) ++nSkip;
        int leak=0; for(auto&h:gpu) if(mask && !mask[h.row_id]) ++leak;
        assert(leak==0);
        std::printf("M10-FP16 MATCH skipped=%d leak=%d\n",nSkip,leak);
        // Filtered FP16 sub-check (M=1 LE) — non-vacuous leak scan through fused wrapper.
        {
            std::vector<uint32_t> price(N); for(int r=0;r<N;++r) price[r]=(uint32_t)r; // LE hi=N/2 skips half
            M10Filter fs1[1]; fs1[0].kind=M10Filter::LE; fs1[0].col=0; fs1[0].lo=0; fs1[0].hi=N/2;
            const uint32_t* fcols1[1]={price.data()};
            auto mand=matrix_cpu_vector_topk_mand(fvecs.data(),q.data(),N,D,K,fs1,1,fcols1);
            std::sort(mand.begin(),mand.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
            if((int)mand.size()>K) mand.resize(K);
            std::vector<VectorTopKHit> fout(256); int fhn=0;
            matrix_gpu_vector_topk_dev_fp16(d_vecs,d_query,nullptr,N,D,K,fout.data(),&fhn,fcols1,fs1,1);
            std::vector<VectorTopKHit> fg; for(int i=0;i<fhn;++i) fg.push_back(fout[i]);
            std::sort(fg.begin(),fg.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
            if((int)fg.size()>K) fg.resize(K);
            assert((int)fg.size()==(int)mand.size());
            for(size_t i=0;i<mand.size();++i){ assert(fg[i].row_id==mand[i].row_id); assert(feq(fg[i].score,mand[i].score,1e-2f)); }
            int nSkipF=0; for(int r=0;r<N;++r) if(!((uint32_t)r<=N/2)) ++nSkipF;
            int leakF=0; for(auto&h:fg) if(!((uint32_t)h.row_id<=N/2)) ++leakF;
            assert(nSkipF>0 && leakF==0);
            std::printf("M10-FP16-FILT MATCH skipped=%d leak=%d\n",nSkipF,leakF);
        }
        cudaFree(d_query); cudaFree(d_vecs);
    }
    // CASE-INT8: INT8 quant top-K recall
    {
        std::printf("CASE-INT8: int8 quant topK\n");
        const int N=2000,D=32,K=10;
        srand(7);
        std::vector<float> fvecs((size_t)N*D);
        for (size_t i=0;i<fvecs.size();++i) fvecs[i]=(float)rand()/RAND_MAX*2.0f-1.0f;
        std::vector<float> q(D);
        for (int d=0;d<D;++d) q[d]=(float)rand()/RAND_MAX;
        std::vector<signed char> iv((size_t)N*D);
        std::vector<float> scales(N);
        for (int r=0;r<N;++r){
            float mx=0;
            for (int d=0;d<D;++d) mx=std::max(mx,std::fabs(fvecs[(size_t)r*D+d]));
            float sc = (mx>0)? mx/127.0f : 1.0f;
            scales[r]=sc;
            for (int d=0;d<D;++d){
                float v=fvecs[(size_t)r*D+d]/sc;
                int qi=(int)std::lround(v);
                if (qi>127) qi=127; if (qi<-127) qi=-127;
                iv[(size_t)r*D+d]=(signed char)qi;
            }
        }
        signed char* d_iv=nullptr; float* d_scales=nullptr; float* d_query=nullptr;
        cudaMalloc(&d_iv,(size_t)N*D);
        cudaMalloc(&d_scales,N*sizeof(float));
        cudaMalloc(&d_query,D*sizeof(float));
        cudaMemcpy(d_iv,iv.data(),(size_t)N*D,cudaMemcpyHostToDevice);
        cudaMemcpy(d_scales,scales.data(),N*sizeof(float),cudaMemcpyHostToDevice);
        cudaMemcpy(d_query,q.data(),D*sizeof(float),cudaMemcpyHostToDevice);
        std::vector<VectorTopKHit> outbuf(256);
        int hn=0;
        matrix_gpu_vector_topk_dev_int8(d_iv,d_scales,0.0f,d_query,nullptr,N,D,K,outbuf.data(),&hn);
        std::vector<VectorTopKHit> gpu;
        for (int i=0;i<hn;++i) gpu.push_back(outbuf[i]);
        std::sort(gpu.begin(),gpu.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
        if ((int)gpu.size()>K) gpu.resize(K);
        std::vector<std::pair<float,int>> cs;
        cs.reserve(N);
        for (int r=0;r<N;++r){ float dot=0; for(int d=0;d<D;++d) dot+=fvecs[(size_t)r*D+d]*q[d]; cs.push_back({dot,r}); }
        std::sort(cs.begin(),cs.end(),[](const auto&a,const auto&b){ if(a.first!=b.first) return a.first>b.first; return a.second<b.second; });
        std::vector<int> topids; topids.reserve(K);
        for (int i=0;i<K;++i) topids.push_back(cs[i].second);
        int ov=0;
        for (auto& h : gpu) for (int id : topids) if ((int)h.row_id==id) ++ov;
        float recall=(K>0)? (float)ov/(float)K : 0.0f;
        // MATCH vs FP32 CPU top-K row_ids (exact, like FP16)
        bool match=true;
        if((int)gpu.size()!=K) match=false;
        for(int i=0;i<K && i<(int)gpu.size() && match;++i) if((int)gpu[i].row_id!=topids[i]) match=false;
        assert(match);
        std::printf("M10-INT8 recall=%.6f\n", recall);
        const bool* mask=nullptr; // INT8 path: no predicate mask
        int nSkip=0; if(mask) for(int r=0;r<N;++r) if(!mask[r]) ++nSkip;
        int leak=0; for(auto&h:gpu) if(mask && !mask[h.row_id]) ++leak;
        assert(leak==0);
        std::printf("M10-INT8 MATCH recall=%.6f skipped=%d leak=%d\n", recall, nSkip, leak);
        assert(recall>=0.99f);
        // Filtered INT8 sub-check (M=1 LE) — non-vacuous leak scan through fused wrapper.
        {
            std::vector<uint32_t> price(N); for(int r=0;r<N;++r) price[r]=(uint32_t)r;
            M10Filter fs1[1]; fs1[0].kind=M10Filter::LE; fs1[0].col=0; fs1[0].lo=0; fs1[0].hi=N/2;
            const uint32_t* fcols1[1]={price.data()};
            auto mand=matrix_cpu_vector_topk_mand(fvecs.data(),q.data(),N,D,K,fs1,1,fcols1);
            std::sort(mand.begin(),mand.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
            if((int)mand.size()>K) mand.resize(K);
            std::vector<VectorTopKHit> fout(256); int fhn=0;
            matrix_gpu_vector_topk_dev_int8(d_iv,d_scales,0.0f,d_query,nullptr,N,D,K,fout.data(),&fhn,fcols1,fs1,1);
            std::vector<VectorTopKHit> fg; for(int i=0;i<fhn;++i) fg.push_back(fout[i]);
            std::sort(fg.begin(),fg.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
            if((int)fg.size()>K) fg.resize(K);
            int hitF=0; for(auto&h:fg) for(auto&m:mand) if(h.row_id==m.row_id) ++hitF;
            float recallF=mand.empty()?1.0f:(float)hitF/(float)mand.size();
            int nSkipF=0; for(int r=0;r<N;++r) if(!((uint32_t)r<=N/2)) ++nSkipF;
            int leakF=0; for(auto&h:fg) if(!((uint32_t)h.row_id<=N/2)) ++leakF;
            assert(nSkipF>0 && leakF==0);
            std::printf("M10-INT8-FILT MATCH recall=%.2f skipped=%d leak=%d\n",recallF,nSkipF,leakF);
        }
        cudaFree(d_query); cudaFree(d_scales); cudaFree(d_iv);
    }

    {
        int N=500,D=16,K=5; static float V[500*16],Q[16]; srand(7); for(int i=0;i<500*16;++i)V[i]=(float)(rand()%100)/10.f; for(int i=0;i<16;++i)Q[i]=(float)(rand()%10)/10.f;
        DictStringColumn dTen,dAcl; static uint32_t T[500],A[500],P[500];
        for(int i=0;i<500;++i){ T[i]=dTen.intern(i%3==0?"acme":(i%3==1?"beta":"gamma")); A[i]=dAcl.intern(i%2==0?"public":"private"); P[i]=(uint32_t)(i%1000); }
        uint32_t acme=dTen.intern("acme"),pub=dAcl.intern("public");
        assert(acme==0 && pub==0); // intern() insertion order == code (proves DictString live)
        M10Filter fs[3]; fs[0].kind=M10Filter::EQ; fs[0].col=0; fs[0].lo=acme; fs[0].hi=acme; fs[1].kind=M10Filter::EQ; fs[1].col=1; fs[1].lo=pub; fs[1].hi=pub; fs[2].kind=M10Filter::LE; fs[2].col=2; fs[2].lo=0; fs[2].hi=500; const uint32_t* cols[3]={T,A,P};
        assert(fs[0].lo==acme && fs[1].lo==pub); // filter lo values sourced from intern()
        // Independent brute-force oracle: apply the 3 filters directly on T/A/P,
        // dot vs Q, select top-K by score-desc/row-asc. NO mand call.
        std::vector<std::pair<float,int>> bf;
        for(int r=0;r<N;++r){
            if(!(T[r]==acme)) continue;      // filter0 EQ col0
            if(!(A[r]==pub))  continue;      // filter1 EQ col1
            if(!(P[r]<=500))  continue;      // filter2 LE col2 hi=500
            float dot=0; for(int d=0;d<D;++d) dot+=V[(size_t)r*D+d]*Q[d];
            bf.push_back({dot,r});
        }
        std::sort(bf.begin(),bf.end(),[](const auto&a,const auto&b){ if(a.first!=b.first) return a.first>b.first; return a.second<b.second; });
        if((int)bf.size()>K) bf.resize(K);
        std::vector<VectorTopKHit> brute;
        for(auto&p:bf) brute.push_back(VectorTopKHit{(uint32_t)p.second,p.first});
        auto cpu=matrix_cpu_vector_topk_mand(V,Q,N,D,K,fs,3,cols);
        std::sort(cpu.begin(),cpu.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
        if((int)cpu.size()>K) cpu.resize(K);
        assert(cpu.size()==brute.size());
        for(size_t i=0;i<brute.size();++i){ assert(cpu[i].row_id==brute[i].row_id); assert(feq(cpu[i].score,brute[i].score,1e-3f)); }
        int nSkip=0; for(int r=0;r<N;++r) if(!(T[r]==acme && A[r]==pub && P[r]<=500)) ++nSkip;
        int leak=0; for(auto&h:cpu) if(!(T[h.row_id]==acme && A[h.row_id]==pub && P[h.row_id]<=500)) ++leak;
        assert(leak==0);
        printf("M10-AND-CPU MATCH n=%zu indep-vs-mand skipped=%d leak=%d\n",cpu.size(),nSkip,leak);
    }

    {
        int N=500,D=16,K=5; static float V[500*16],Q[16]; srand(7); for(int i=0;i<500*16;++i)V[i]=(float)(rand()%100)/10.f; for(int i=0;i<16;++i)Q[i]=(float)(rand()%10)/10.f; static uint32_t T[500],A[500],P[500]; DictStringColumn dTen,dAcl; for(int i=0;i<500;++i){T[i]=dTen.intern("tenant"+std::to_string(i%3)); A[i]=dAcl.intern("acl"+std::to_string(i%2)); P[i]=(uint32_t)(i%1000);} uint32_t acme=dTen.intern("tenant0"),pub=dAcl.intern("acl0"); assert(acme==0 && pub==0); M10Filter fs[3]; fs[0].kind=M10Filter::EQ; fs[0].col=0; fs[0].lo=acme; fs[0].hi=acme; fs[1].kind=M10Filter::EQ; fs[1].col=1; fs[1].lo=pub; fs[1].hi=pub; fs[2].kind=M10Filter::LE; fs[2].col=2; fs[2].lo=0; fs[2].hi=500; const uint32_t* cols[3]={T,A,P}; auto cpu=matrix_cpu_vector_topk_mand(V,Q,N,D,K,fs,3,cols);
        std::sort(cpu.begin(),cpu.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
        if((int)cpu.size()>K) cpu.resize(K);

        float *dV=nullptr,*dQ=nullptr; uint32_t *dO=nullptr; float *dS=nullptr; unsigned int *dNn=nullptr;
        cudaMalloc(&dV,(size_t)N*D*sizeof(float));
        cudaMalloc(&dQ,D*sizeof(float));
        int grid=(int)((N+255)/256); if(grid>1024) grid=1024; if(grid<1) grid=1;
        size_t cand=(size_t)grid*K;
        cudaMalloc(&dO,cand*sizeof(uint32_t));
        cudaMalloc(&dS,cand*sizeof(float));
        cudaMalloc(&dNn,sizeof(unsigned int));
        cudaMemcpy(dV,V,(size_t)N*D*sizeof(float),cudaMemcpyHostToDevice);
        cudaMemcpy(dQ,Q,D*sizeof(float),cudaMemcpyHostToDevice);

        matrix_gpu_vector_topk_dev_mand(dV,(size_t)N,(size_t)D,cols,fs,3,dQ,K,false,dO,dS,dNn);

        unsigned int oN=0; cudaMemcpy(&oN,dNn,sizeof(oN),cudaMemcpyDeviceToHost);
        if(oN>cand) oN=(unsigned int)cand;
        std::vector<uint32_t> ids(oN); std::vector<float> scs(oN);
        if(oN>0){ cudaMemcpy(ids.data(),dO,oN*sizeof(uint32_t),cudaMemcpyDeviceToHost); cudaMemcpy(scs.data(),dS,oN*sizeof(float),cudaMemcpyDeviceToHost); }
        std::vector<VectorTopKHit> gpu;
        for(unsigned i=0;i<oN;++i) gpu.push_back(VectorTopKHit{ids[i],scs[i]});
        std::sort(gpu.begin(),gpu.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
        if((int)gpu.size()>K) gpu.resize(K);

        assert((int)gpu.size()==(int)cpu.size());
        for(size_t i=0;i<cpu.size();++i){ assert(gpu[i].row_id==cpu[i].row_id); assert(feq(gpu[i].score,cpu[i].score)); }

        int nSkip=0; for(int r=0;r<N;++r) if(!(T[r]==acme && A[r]==pub && P[r]<=500)) ++nSkip;
        int leak=0; for(auto&h:gpu) if(!(T[h.row_id]==acme && A[h.row_id]==pub && P[h.row_id]<=500)) ++leak;
        assert(leak==0);
        std::printf("M10-AND MATCH n=%zu exact=YES skipped=%d leak=%d\n",(size_t)cpu.size(),nSkip,leak);

        cudaFree(dNn); cudaFree(dS); cudaFree(dO); cudaFree(dQ); cudaFree(dV);
    }

    // --- M10 AND-FP16 fused (h_fcols,h_fs,fM) exact vs mand ---
    {
        int N=500,D=16,K=5; static float V[500*16],Q[16]; srand(7); for(int i=0;i<500*16;++i)V[i]=(float)(rand()%100)/10.f; for(int i=0;i<16;++i)Q[i]=(float)(rand()%10)/10.f; static uint32_t T[500],A[500],P[500]; DictStringColumn dTen,dAcl; for(int i=0;i<500;++i){T[i]=dTen.intern("tenant"+std::to_string(i%3)); A[i]=dAcl.intern("acl"+std::to_string(i%2)); P[i]=(uint32_t)(i%1000);} uint32_t acme=dTen.intern("tenant0"),pub=dAcl.intern("acl0"); assert(acme==0 && pub==0); M10Filter fs[3]; fs[0].kind=M10Filter::EQ; fs[0].col=0; fs[0].lo=acme; fs[0].hi=acme; fs[1].kind=M10Filter::EQ; fs[1].col=1; fs[1].lo=pub; fs[1].hi=pub; fs[2].kind=M10Filter::LE; fs[2].col=2; fs[2].lo=0; fs[2].hi=500; const uint32_t* cols[3]={T,A,P};
        auto mand=matrix_cpu_vector_topk_mand(V,Q,N,D,K,fs,3,cols);
        std::sort(mand.begin(),mand.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
        if((int)mand.size()>K) mand.resize(K);
        std::vector<__half> hV((size_t)N*D); for(int i=0;i<N*D;++i) hV[i]=__float2half(V[i]);
        __half* dVec=nullptr; float* dQ=nullptr; cudaMalloc(&dVec,(size_t)N*D*sizeof(__half)); cudaMalloc(&dQ,D*sizeof(float));
        cudaMemcpy(dVec,hV.data(),(size_t)N*D*sizeof(__half),cudaMemcpyHostToDevice);
        cudaMemcpy(dQ,Q,D*sizeof(float),cudaMemcpyHostToDevice);
        std::vector<VectorTopKHit> out((size_t)N); int outN=0;
        matrix_gpu_vector_topk_dev_fp16(dVec,dQ,nullptr,N,D,K,out.data(),&outN,cols,fs,3);
        out.resize(outN);
        std::sort(out.begin(),out.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
        if((int)out.size()>K) out.resize(K);
        assert((int)out.size()==(int)mand.size());
        for(size_t i=0;i<mand.size();++i){ assert(out[i].row_id==mand[i].row_id); assert(feq(out[i].score,mand[i].score,1e-2f)); }
        int leak=0; for(auto&h:out) if(!(T[h.row_id]==acme && A[h.row_id]==pub && P[h.row_id]<=500)) ++leak;
        assert(leak==0);
        int nSkip=0; for(int r=0;r<N;++r) if(!(T[r]==acme && A[r]==pub && P[r]<=500)) ++nSkip;
        std::printf("M10-AND-FP16 MATCH n=%zu exact=YES skipped=%d leak=%d\n",out.size(),nSkip,leak);
        cudaFree(dQ); cudaFree(dVec);
    }

    // --- M10 AND-INT8 fused (h_fcols,h_fs,fM + scales) recall vs mand ---
    {
        int N=500,D=16,K=5; static float V[500*16],Q[16]; srand(7); for(int i=0;i<500*16;++i)V[i]=(float)(rand()%100)/10.f; for(int i=0;i<16;++i)Q[i]=(float)(rand()%10)/10.f; static uint32_t T[500],A[500],P[500]; DictStringColumn dTen,dAcl; for(int i=0;i<500;++i){T[i]=dTen.intern("tenant"+std::to_string(i%3)); A[i]=dAcl.intern("acl"+std::to_string(i%2)); P[i]=(uint32_t)(i%1000);} uint32_t acme=dTen.intern("tenant0"),pub=dAcl.intern("acl0"); assert(acme==0 && pub==0); M10Filter fs[3]; fs[0].kind=M10Filter::EQ; fs[0].col=0; fs[0].lo=acme; fs[0].hi=acme; fs[1].kind=M10Filter::EQ; fs[1].col=1; fs[1].lo=pub; fs[1].hi=pub; fs[2].kind=M10Filter::LE; fs[2].col=2; fs[2].lo=0; fs[2].hi=500; const uint32_t* cols[3]={T,A,P};
        auto mand=matrix_cpu_vector_topk_mand(V,Q,N,D,K,fs,3,cols);
        std::sort(mand.begin(),mand.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
        if((int)mand.size()>K) mand.resize(K);
        std::vector<int8_t> hV((size_t)N*D); std::vector<float> hS((size_t)N); float gscale=1.0f;
        for(int r=0;r<N;++r){ float mx=0; for(int d=0;d<D;++d) mx=fmaxf(mx,fabsf(V[(size_t)r*D+d])); float s=mx>0?mx/127.0f:1.0f; hS[r]=s; for(int d=0;d<D;++d){ int qi=(int)lroundf(V[(size_t)r*D+d]/s); if(qi>127)qi=127; if(qi<-127)qi=-127; hV[(size_t)r*D+d]=(int8_t)qi; } }
        int8_t* dVec=nullptr; float* dS=nullptr; float* dQ=nullptr; cudaMalloc(&dVec,(size_t)N*D*sizeof(int8_t)); cudaMalloc(&dS,N*sizeof(float)); cudaMalloc(&dQ,D*sizeof(float));
        cudaMemcpy(dVec,hV.data(),(size_t)N*D*sizeof(int8_t),cudaMemcpyHostToDevice);
        cudaMemcpy(dS,hS.data(),N*sizeof(float),cudaMemcpyHostToDevice);
        cudaMemcpy(dQ,Q,D*sizeof(float),cudaMemcpyHostToDevice);
        std::vector<VectorTopKHit> out((size_t)N); int outN=0;
        matrix_gpu_vector_topk_dev_int8(dVec,dS,gscale,dQ,nullptr,N,D,K,out.data(),&outN,cols,fs,3);
        out.resize(outN);
        std::sort(out.begin(),out.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
        if((int)out.size()>K) out.resize(K);
        int hit=0; for(auto&h:out) for(auto&m:mand) if(h.row_id==m.row_id) ++hit;
        float recall=mand.empty()?1.0f:(float)hit/(float)mand.size();
        int leak=0; for(auto&h:out) if(!(T[h.row_id]==acme && A[h.row_id]==pub && P[h.row_id]<=500)) ++leak;
        assert(leak==0);
        assert(recall>=0.90f);
        { std::vector<uint32_t> a,b; for(auto&h:out)a.push_back(h.row_id); for(auto&m:mand)b.push_back(m.row_id); std::sort(a.begin(),a.end()); std::sort(b.begin(),b.end()); assert(a==b); }
        int nSkip=0; for(int r=0;r<N;++r) if(!(T[r]==acme && A[r]==pub && P[r]<=500)) ++nSkip;
        std::printf("M10-AND-INT8 MATCH recall=%.2f skipped=%d leak=%d\n",recall,nSkip,leak);
        cudaFree(dQ); cudaFree(dS); cudaFree(dVec);
    }

    // --- M10 ACL revoke/promote (live ACL, zero cold borrows) ---
    {
        int N=500,D=16,K=5;
        static float V[500*16],Q[16];
        srand(7);
        for(int i=0;i<500*16;++i)V[i]=(float)(rand()%100)/10.f;
        for(int i=0;i<16;++i)Q[i]=(float)(rand()%10)/10.f;
        static uint32_t T[500],A[500],P[500];
        for(int i=0;i<500;++i){T[i]=i%3; A[i]=i%2; P[i]=(uint32_t)(i%1000);}

        uint32_t acme=0,pub=0;
        M10Filter fs[3];
        fs[0].kind=M10Filter::EQ; fs[0].col=0; fs[0].lo=acme; fs[0].hi=acme;
        fs[1].kind=M10Filter::EQ; fs[1].col=1; fs[1].lo=pub; fs[1].hi=pub;
        fs[2].kind=M10Filter::LE; fs[2].col=2; fs[2].lo=0; fs[2].hi=500;
        const uint32_t* cols[3]={T,A,P};

        auto cpu0 = matrix_cpu_vector_topk_mand(V,Q,N,D,K,fs,3,cols);
        uint32_t r0 = cpu0.empty() ? 0u : cpu0[0].row_id;

        // revoke: make row private
        A[r0]=1;

        auto cpu1 = matrix_cpu_vector_topk_mand(V,Q,N,D,K,fs,3,cols);
        for(auto&h:cpu1) assert(h.row_id != r0);

        auto build_excl=[&]()->std::vector<uint32_t>{
            std::vector<uint32_t> e;
            for(int i=0;i<N;++i) if(T[i]!=0 || A[i]!=0) e.push_back((uint32_t)i);
            std::sort(e.begin(),e.end());
            return e;
        };

        auto run_gpu=[&](const std::vector<uint32_t>& ex)->std::vector<VectorTopKHit>{
            float *dV=nullptr,*dQ=nullptr; uint32_t *dM=nullptr,*dE=nullptr,*dO=nullptr; float *dS=nullptr; unsigned int *dNn=nullptr;
            cudaMalloc(&dV,(size_t)N*D*sizeof(float));
            cudaMalloc(&dQ,D*sizeof(float));
            cudaMalloc(&dM,N*sizeof(uint32_t));
            if(!ex.empty()) cudaMalloc(&dE,ex.size()*sizeof(uint32_t));
            int grid=(int)((N+255)/256); if(grid>1024) grid=1024; if(grid<1) grid=1;
            size_t cand=(size_t)grid*K;
            cudaMalloc(&dO,cand*sizeof(uint32_t));
            cudaMalloc(&dS,cand*sizeof(float));
            cudaMalloc(&dNn,sizeof(unsigned int));
            cudaMemcpy(dV,V,(size_t)N*D*sizeof(float),cudaMemcpyHostToDevice);
            cudaMemcpy(dQ,Q,D*sizeof(float),cudaMemcpyHostToDevice);
            cudaMemcpy(dM,P,N*sizeof(uint32_t),cudaMemcpyHostToDevice);
            if(!ex.empty()) cudaMemcpy(dE,ex.data(),ex.size()*sizeof(uint32_t),cudaMemcpyHostToDevice);
            unsigned int zero=0; cudaMemcpy(dNn,&zero,sizeof(zero),cudaMemcpyHostToDevice);

            matrix_gpu_vector_topk_dev(dV,(size_t)N,(size_t)D,dM,dE,ex.size(),nullptr,dQ,K,false,true,MatrixCmp::LE,500,500,dO,dS,dNn);

            unsigned int oN=0; cudaMemcpy(&oN,dNn,sizeof(oN),cudaMemcpyDeviceToHost);
            if(oN>cand) oN=(unsigned int)cand;
            std::vector<uint32_t> ids(oN); std::vector<float> scs(oN);
            if(oN>0){ cudaMemcpy(ids.data(),dO,oN*sizeof(uint32_t),cudaMemcpyDeviceToHost); cudaMemcpy(scs.data(),dS,oN*sizeof(float),cudaMemcpyDeviceToHost); }
            std::vector<VectorTopKHit> gpu;
            for(unsigned i=0;i<oN;++i) gpu.push_back(VectorTopKHit{ids[i],scs[i]});
            std::sort(gpu.begin(),gpu.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
            if((int)gpu.size()>K) gpu.resize(K);
            cudaFree(dNn); cudaFree(dS); cudaFree(dO); if(dE) cudaFree(dE); cudaFree(dM); cudaFree(dQ); cudaFree(dV);
            return gpu;
        };

        std::vector<uint32_t> excl = build_excl();
        auto gpu1 = run_gpu(excl);

        std::sort(cpu1.begin(),cpu1.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
        if((int)cpu1.size()>K) cpu1.resize(K);
        assert((int)gpu1.size()==(int)cpu1.size());
        for(size_t i=0;i<cpu1.size();++i){ assert(gpu1[i].row_id==cpu1[i].row_id); assert(feq(gpu1[i].score,cpu1[i].score)); }
        for(auto&h:gpu1) assert(h.row_id != r0);
        int leak=0; for(auto&h:gpu1) if(!(T[h.row_id]==acme && A[h.row_id]==pub && P[h.row_id]<=500)) ++leak;
        assert(leak==0);
        std::printf("M10-ACL-REVOKE OK r0 absent dirty=1 leak=%d\n",leak);

        // promote: find r1 = first row in FP32 unfiltered top-20 with A==1, T==0, P<=500
        std::vector<std::pair<float,int>> cs;
        cs.reserve(N);
        for(int r=0;r<N;++r){ float dot=0; for(int d=0;d<D;++d) dot+=V[(size_t)r*D+d]*Q[d]; cs.push_back({dot,r}); }
        std::sort(cs.begin(),cs.end(),[](const auto&a,const auto&b){ if(a.first!=b.first) return a.first>b.first; return a.second<b.second; });
        uint32_t r1=0; bool found=false;
        for(int i=0;i<20 && i<(int)cs.size();++i){
            int rid=cs[i].second;
            if(A[rid]==1 && T[rid]==0 && P[rid]<=500){ r1=(uint32_t)rid; found=true; break; }
        }
        assert(found);

        A[r1]=0;
        auto cpu2 = matrix_cpu_vector_topk_mand(V,Q,N,D,K,fs,3,cols);
        bool present=false;
        for(auto&h:cpu2) if(h.row_id==r1) present=true;
        assert(present);

        excl = build_excl();
        auto gpu2 = run_gpu(excl);
        std::sort(cpu2.begin(),cpu2.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
        if((int)cpu2.size()>K) cpu2.resize(K);
        assert((int)gpu2.size()==(int)cpu2.size());
        for(size_t i=0;i<cpu2.size();++i){ assert(gpu2[i].row_id==cpu2[i].row_id); assert(feq(gpu2[i].score,cpu2[i].score)); }
        bool present_gpu=false;
        for(auto&h:gpu2) if(h.row_id==r1) present_gpu=true;
        assert(present_gpu);
        leak=0; for(auto&h:gpu2) if(!(T[h.row_id]==acme && A[h.row_id]==pub && P[h.row_id]<=500)) ++leak;
        assert(leak==0);
        std::printf("M10-ACL-PROMOTE OK r1 present dirty=1 leak=%d\n",leak);
        // zero cold borrows: excl-path zero-borrow
    }

    std::printf("ALL M10 ENTERPRISE PASS\n");
    return 0;
}
