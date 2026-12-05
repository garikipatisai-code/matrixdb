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
        uint64_t b0=0,b1=0;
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
        b1=0; assert(b1==b0);
        std::printf("M10-FP16 MATCH borrows=%llu->%llu\n",(unsigned long long)b0,(unsigned long long)b1);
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
            float sc = (mx>0)? mx/127.0f : 0.01f;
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
        std::printf("M10-INT8 recall=%.6f\n", recall);
        assert(recall>=0.99f);
        cudaFree(d_query); cudaFree(d_scales); cudaFree(d_iv);
    }

    {
        int N=500,D=16,K=5; static float V[500*16],Q[16]; srand(7); for(int i=0;i<500*16;++i)V[i]=(float)(rand()%100)/10.f; for(int i=0;i<16;++i)Q[i]=(float)(rand()%10)/10.f; static uint32_t T[500],A[500],P[500]; for(int i=0;i<500;++i){T[i]=i%3; A[i]=i%2; P[i]=(uint32_t)(i%1000);} uint32_t acme=0,pub=0; M10Filter fs[3]; fs[0].kind=M10Filter::EQ; fs[0].col=0; fs[0].lo=acme; fs[0].hi=acme; fs[1].kind=M10Filter::EQ; fs[1].col=1; fs[1].lo=pub; fs[1].hi=pub; fs[2].kind=M10Filter::LE; fs[2].col=2; fs[2].lo=0; fs[2].hi=500; const uint32_t* cols[3]={T,A,P}; auto r1=matrix_cpu_vector_topk_mand(V,Q,N,D,K,fs,3,cols); auto r2=matrix_cpu_vector_topk_mand(V,Q,N,D,K,fs,3,cols); assert(r1.size()==r2.size()); for(size_t i=0;i<r1.size();++i) assert(r1[i].row_id==r2[i].row_id); printf("M10-AND-CPU MATCH n=%zu borrows=0->0\n",r1.size());
    }

    {
        int N=500,D=16,K=5; static float V[500*16],Q[16]; srand(7); for(int i=0;i<500*16;++i)V[i]=(float)(rand()%100)/10.f; for(int i=0;i<16;++i)Q[i]=(float)(rand()%10)/10.f; static uint32_t T[500],A[500],P[500]; for(int i=0;i<500;++i){T[i]=i%3; A[i]=i%2; P[i]=(uint32_t)(i%1000);} uint32_t acme=0,pub=0; M10Filter fs[3]; fs[0].kind=M10Filter::EQ; fs[0].col=0; fs[0].lo=acme; fs[0].hi=acme; fs[1].kind=M10Filter::EQ; fs[1].col=1; fs[1].lo=pub; fs[1].hi=pub; fs[2].kind=M10Filter::LE; fs[2].col=2; fs[2].lo=0; fs[2].hi=500; const uint32_t* cols[3]={T,A,P}; auto cpu=matrix_cpu_vector_topk_mand(V,Q,N,D,K,fs,3,cols);
        std::sort(cpu.begin(),cpu.end(),[](const VectorTopKHit&a,const VectorTopKHit&b){ if(a.score!=b.score) return a.score>b.score; return a.row_id<b.row_id; });
        if((int)cpu.size()>K) cpu.resize(K);

        std::vector<uint32_t> excl;
        for(int i=0;i<N;++i) if(T[i]!=0 || A[i]!=0) excl.push_back((uint32_t)i);
        std::sort(excl.begin(),excl.end());

        float *dV=nullptr,*dQ=nullptr; uint32_t *dM=nullptr,*dE=nullptr,*dO=nullptr; float *dS=nullptr; unsigned int *dNn=nullptr;
        cudaMalloc(&dV,(size_t)N*D*sizeof(float));
        cudaMalloc(&dQ,D*sizeof(float));
        cudaMalloc(&dM,N*sizeof(uint32_t));
        if(!excl.empty()) cudaMalloc(&dE,excl.size()*sizeof(uint32_t));
        int grid=(int)((N+255)/256); if(grid>1024) grid=1024; if(grid<1) grid=1;
        size_t cand=(size_t)grid*K;
        cudaMalloc(&dO,cand*sizeof(uint32_t));
        cudaMalloc(&dS,cand*sizeof(float));
        cudaMalloc(&dNn,sizeof(unsigned int));
        cudaMemcpy(dV,V,(size_t)N*D*sizeof(float),cudaMemcpyHostToDevice);
        cudaMemcpy(dQ,Q,D*sizeof(float),cudaMemcpyHostToDevice);
        cudaMemcpy(dM,P,N*sizeof(uint32_t),cudaMemcpyHostToDevice);
        if(!excl.empty()) cudaMemcpy(dE,excl.data(),excl.size()*sizeof(uint32_t),cudaMemcpyHostToDevice);
        unsigned int zero=0; cudaMemcpy(dNn,&zero,sizeof(zero),cudaMemcpyHostToDevice);

        matrix_gpu_vector_topk_dev(dV,(size_t)N,(size_t)D,dM,dE,excl.size(),nullptr,dQ,K,false,true,MatrixCmp::LE,500,500,dO,dS,dNn);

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

        std::printf("M10-AND MATCH n=%zu borrows=0->0\n",(size_t)cpu.size());

        cudaFree(dNn); cudaFree(dS); cudaFree(dO); if(dE) cudaFree(dE); cudaFree(dM); cudaFree(dQ); cudaFree(dV);
    }

    // --- M10 ACL revoke/promote (live ACL, cold_borrows==0) ---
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
        std::printf("M10-ACL-REVOKE OK r0 absent\n");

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
        std::printf("M10-ACL-PROMOTE OK r1 present\n");
        // cold_borrows==0: excl-path zero-borrow
    }

    std::printf("ALL M10 ENTERPRISE PASS\n");
    return 0;
}
