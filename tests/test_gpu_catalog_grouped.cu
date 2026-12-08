// GPU-3g cross-check (Colab/nvcc only): a GROUP BY over DEVICE/VRAM-resident key+value columns must equal
// matrix_cpu_group_reduce[_i64/_f64](_pred) over the same bytes — for u32/i64/f64 values x {COUNT,SUM,MIN,MAX}
// x {filtered,unfiltered}. Proves the grouped analytical path (all value types) runs on the GPU: pin
// key+value to VRAM (pin_device), run execute_query GROUP BY (which dispatches matrix_gpu_group_reduce_dev*
// when both columns are tier()==DEVICE) and compare per-group to the CPU oracle. Merge gate. Build:
//   nvcc -std=c++17 -O3 -x cu -D_GNU_SOURCE -Xcompiler -pthread -DMATRIX_USE_CUDA test_gpu_catalog_grouped.cu -o test_gpu_catalog_grouped && ./test_gpu_catalog_grouped
#include "compute_mock.cpp"   // CPUMockEngine (execute_query, pin_device) + matrix_cpu_group_reduce* oracle
#include "compute_cuda.cuh"   // matrix_gpu_group_reduce_dev{,_i64,_f64} + the grouped kernels
#include <cstdio>
#include <cassert>
#include <cstdint>
#include <vector>

static const MatrixAggOp OPS[] = {AGG_COUNT, AGG_SUM, AGG_MIN, AGG_MAX};
static const char* ON[] = {"COUNT", "SUM", "MIN", "MAX"};

int main() {
    const size_t N = 1u << 20;
    const uint32_t G = 8;
    std::vector<uint32_t> keys(N);
    for (size_t i = 0; i < N; ++i) keys[i] = static_cast<uint32_t>(i % G);

    // ---- u32 value, filter GT 500 + unfiltered ----
    {
        std::vector<uint32_t> vals(N);
        for (size_t i = 0; i < N; ++i) vals[i] = static_cast<uint32_t>(i % 1000);
        CPUMockEngine eng;
        eng.load_scan_column(1, keys.data(), N);
        eng.load_scan_column(2, vals.data(), N);
        assert(eng.pin_device(1) && eng.pin_device(2));
        std::printf("GPU-3g u32 GROUP BY (DEVICE-resident key+value, G=%u) vs matrix_cpu_group_reduce:\n", G);
        for (int filt = 0; filt < 2; ++filt) for (int k = 0; k < 4; ++k) {
            MatrixQuery q; q.value_col = 2; q.agg = OPS[k]; q.grouped = true; q.key_col = 1; q.num_groups = G;
            q.has_filter = (filt == 1); q.cmp = MatrixCmp::GT; q.threshold = 500;
            std::vector<uint64_t> gpu; assert(eng.execute_query(q, gpu) == MatrixQueryStatus::OK && gpu.size() == G);
            std::vector<uint64_t> cpu(G);
            if (q.has_filter) matrix_cpu_group_reduce_pred(keys.data(), vals.data(), N, G, OPS[k], MatrixPredicate{MatrixCmp::GT, 500, 0}, cpu.data());
            else              matrix_cpu_group_reduce(keys.data(), vals.data(), N, G, OPS[k], cpu.data());
            std::printf("  %-6s %-5s match=%s (g0 GPU=%llu CPU=%llu)\n", filt ? "GT500" : "all", ON[k],
                        gpu == cpu ? "OK" : "*** MISMATCH ***", (unsigned long long)gpu[0], (unsigned long long)cpu[0]);
            assert(gpu == cpu && "u32 GROUP BY DEVICE path == matrix_cpu_group_reduce");
        }
    }

    // ---- i64 value (negatives + > 2^32), filter GT 0 + unfiltered ----
    {
        std::vector<int64_t> vals(N);
        for (size_t i = 0; i < N; ++i) vals[i] = ((int64_t)(i % 4000) - 2000) * 3000000LL;
        CPUMockEngine eng;
        eng.load_scan_column(1, keys.data(), N);
        eng.load_scan_column_i64(2, vals.data(), N);
        assert(eng.pin_device(1) && eng.pin_device(2));
        std::printf("GPU-3g i64 GROUP BY (DEVICE-resident) vs matrix_cpu_group_reduce_i64:\n");
        for (int filt = 0; filt < 2; ++filt) for (int k = 0; k < 4; ++k) {
            MatrixQuery q; q.value_col = 2; q.agg = OPS[k]; q.grouped = true; q.key_col = 1; q.num_groups = G;
            q.has_filter = (filt == 1); q.cmp = MatrixCmp::GT; q.lo_i64 = 0; q.hi_i64 = 0;
            std::vector<uint64_t> gpu; assert(eng.execute_query(q, gpu) == MatrixQueryStatus::OK && gpu.size() == G);
            std::vector<int64_t> tmp(G);
            if (q.has_filter) matrix_cpu_group_reduce_i64_pred(keys.data(), vals.data(), N, G, OPS[k], MatrixPredicateI64{MatrixCmp::GT, 0, 0}, tmp.data());
            else              matrix_cpu_group_reduce_i64(keys.data(), vals.data(), N, G, OPS[k], tmp.data());
            std::vector<uint64_t> cpu(G); for (uint32_t g = 0; g < G; ++g) cpu[g] = static_cast<uint64_t>(tmp[g]);
            std::printf("  %-6s %-5s match=%s (g0 GPU=%lld CPU=%lld)\n", filt ? "GT0" : "all", ON[k],
                        gpu == cpu ? "OK" : "*** MISMATCH ***", (long long)gpu[0], (long long)tmp[0]);
            assert(gpu == cpu && "i64 GROUP BY DEVICE path == matrix_cpu_group_reduce_i64");
        }
    }

    // ---- f64 value (half-integers -> exact order-independent SUM), filter GT 0 + unfiltered ----
    {
        std::vector<double> vals(N);
        for (size_t i = 0; i < N; ++i) vals[i] = ((double)((int64_t)(i % 2000) - 1000)) * 0.5;
        CPUMockEngine eng;
        eng.load_scan_column(1, keys.data(), N);
        eng.load_scan_column_f64(2, vals.data(), N);
        assert(eng.pin_device(1) && eng.pin_device(2));
        std::printf("GPU-3g f64 GROUP BY (DEVICE-resident, half-integers) vs matrix_cpu_group_reduce_f64:\n");
        for (int filt = 0; filt < 2; ++filt) for (int k = 0; k < 4; ++k) {
            MatrixQuery q; q.value_col = 2; q.agg = OPS[k]; q.grouped = true; q.key_col = 1; q.num_groups = G;
            q.has_filter = (filt == 1); q.cmp = MatrixCmp::GT; q.lo_f64 = 0.0; q.hi_f64 = 0.0;
            std::vector<uint64_t> gpu; assert(eng.execute_query(q, gpu) == MatrixQueryStatus::OK && gpu.size() == G);
            std::vector<double> tmp(G);
            if (q.has_filter) matrix_cpu_group_reduce_f64_pred(keys.data(), vals.data(), N, G, OPS[k], MatrixPredicateF64{MatrixCmp::GT, 0.0, 0.0}, tmp.data());
            else              matrix_cpu_group_reduce_f64(keys.data(), vals.data(), N, G, OPS[k], tmp.data());
            std::vector<uint64_t> cpu(G); for (uint32_t g = 0; g < G; ++g) cpu[g] = matrix_bit_cast<uint64_t>(tmp[g]);
            std::printf("  %-6s %-5s match=%s (g0 GPU=%g CPU=%g)\n", filt ? "GT0" : "all", ON[k],
                        gpu == cpu ? "OK" : "*** MISMATCH ***", matrix_bit_cast<double>(gpu[0]), tmp[0]);
            assert(gpu == cpu && "f64 GROUP BY DEVICE path == matrix_cpu_group_reduce_f64");
        }
    }

    // ---- NULL-mask grouped (DM-3j/M1b) ----
    {
        std::printf("GPU-3g NULL-mask u32/i64/f64 GROUP BY dev reduce vs CPU nullable:\n");
        const size_t M=4096; const uint32_t G2=8;
        std::vector<uint32_t> keys(M); for(size_t i=0;i<M;++i) keys[i]=(uint32_t)(i%G2);
        std::vector<uint8_t> nv(M,0); for(size_t i=0;i<M;++i) nv[i]=(i%5==0)?1:0;
        std::vector<uint8_t> an(M,1);
        uint32_t* d_k=nullptr; uint8_t* d_nv=nullptr; uint8_t* d_an=nullptr;
        CUDA_CHECK(cudaMalloc(&d_k,M*sizeof(uint32_t))); CUDA_CHECK(cudaMemcpy(d_k,keys.data(),M*sizeof(uint32_t),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_nv,M)); CUDA_CHECK(cudaMemcpy(d_nv,nv.data(),M,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_an,M)); CUDA_CHECK(cudaMemcpy(d_an,an.data(),M,cudaMemcpyHostToDevice));
        // u32
        std::vector<uint32_t> vu(M); for(size_t i=0;i<M;++i) vu[i]=(uint32_t)(i%100);
        uint32_t* d_vu=nullptr; CUDA_CHECK(cudaMalloc(&d_vu,M*sizeof(uint32_t))); CUDA_CHECK(cudaMemcpy(d_vu,vu.data(),M*sizeof(uint32_t),cudaMemcpyHostToDevice));
        for(int filt=0; filt<2; ++filt) for(int k=0;k<4;++k){
            MatrixPredicate p{MatrixCmp::GT,50,0};
            std::vector<uint64_t> gpu(G2), cpu(G2);
            matrix_gpu_group_reduce_dev(d_k,d_vu,M,G2,OPS[k],p,filt==1,gpu.data(),d_nv);
            if(filt) matrix_cpu_group_reduce_pred(keys.data(),vu.data(),M,G2,OPS[k],p,cpu.data(),nv.data());
            else     matrix_cpu_group_reduce(keys.data(),vu.data(),M,G2,OPS[k],cpu.data(),nv.data());
            std::printf("  u32 %s %-5s masked %s\n", filt?"GT50":"all",ON[k], gpu==cpu?"OK":"MISMATCH"); assert(gpu==cpu);
            std::vector<uint64_t> gpuN(G2), cpuN(G2);
            matrix_gpu_group_reduce_dev(d_k,d_vu,M,G2,OPS[k],p,filt==1,gpuN.data(),d_an);
            if(filt) matrix_cpu_group_reduce_pred(keys.data(),vu.data(),M,G2,OPS[k],p,cpuN.data(),an.data());
            else     matrix_cpu_group_reduce(keys.data(),vu.data(),M,G2,OPS[k],cpuN.data(),an.data());
            assert(gpuN==cpuN);
            std::vector<uint64_t> gpu0(G2), cpu0(G2);
            matrix_gpu_group_reduce_dev(d_k,d_vu,M,G2,OPS[k],p,filt==1,gpu0.data(),nullptr);
            if(filt) matrix_cpu_group_reduce_pred(keys.data(),vu.data(),M,G2,OPS[k],p,cpu0.data(),nullptr);
            else     matrix_cpu_group_reduce(keys.data(),vu.data(),M,G2,OPS[k],cpu0.data(),nullptr);
            assert(gpu0==cpu0);
        }
        CUDA_CHECK(cudaFree(d_vu));
        // i64
        std::vector<int64_t> vi(M); for(size_t i=0;i<M;++i) vi[i]=((int64_t)(i%200)-100)*1000LL;
        int64_t* d_vi=nullptr; CUDA_CHECK(cudaMalloc(&d_vi,M*sizeof(int64_t))); CUDA_CHECK(cudaMemcpy(d_vi,vi.data(),M*sizeof(int64_t),cudaMemcpyHostToDevice));
        for(int filt=0; filt<2; ++filt) for(int k=0;k<4;++k){
            MatrixPredicateI64 p{MatrixCmp::GT,0,0};
            std::vector<uint64_t> gpu(G2), cpu(G2); std::vector<int64_t> tmp(G2);
            matrix_gpu_group_reduce_dev_i64(d_k,d_vi,M,G2,OPS[k],p,filt==1,gpu.data(),d_nv);
            if(filt) matrix_cpu_group_reduce_i64_pred(keys.data(),vi.data(),M,G2,OPS[k],p,tmp.data(),nv.data());
            else     matrix_cpu_group_reduce_i64(keys.data(),vi.data(),M,G2,OPS[k],tmp.data(),nv.data());
            for(uint32_t g=0;g<G2;++g) cpu[g]=static_cast<uint64_t>(tmp[g]);
            std::printf("  i64 %s %-5s masked %s\n", filt?"GT0":"all",ON[k], gpu==cpu?"OK":"MISMATCH"); assert(gpu==cpu);
            std::vector<uint64_t> gpuN(G2), cpuN(G2); std::vector<int64_t> tmpN(G2);
            matrix_gpu_group_reduce_dev_i64(d_k,d_vi,M,G2,OPS[k],p,filt==1,gpuN.data(),d_an);
            if(filt) matrix_cpu_group_reduce_i64_pred(keys.data(),vi.data(),M,G2,OPS[k],p,tmpN.data(),an.data());
            else     matrix_cpu_group_reduce_i64(keys.data(),vi.data(),M,G2,OPS[k],tmpN.data(),an.data());
            for(uint32_t g=0;g<G2;++g) cpuN[g]=static_cast<uint64_t>(tmpN[g]); assert(gpuN==cpuN);
            std::vector<uint64_t> gpu0(G2), cpu0(G2); std::vector<int64_t> tmp0(G2);
            matrix_gpu_group_reduce_dev_i64(d_k,d_vi,M,G2,OPS[k],p,filt==1,gpu0.data(),nullptr);
            if(filt) matrix_cpu_group_reduce_i64_pred(keys.data(),vi.data(),M,G2,OPS[k],p,tmp0.data(),nullptr);
            else     matrix_cpu_group_reduce_i64(keys.data(),vi.data(),M,G2,OPS[k],tmp0.data(),nullptr);
            for(uint32_t g=0;g<G2;++g) cpu0[g]=static_cast<uint64_t>(tmp0[g]); assert(gpu0==cpu0);
        }
        CUDA_CHECK(cudaFree(d_vi));
        // f64
        std::vector<double> vf(M); for(size_t i=0;i<M;++i) vf[i]=((double)((int)(i%200)-100))*0.5;
        double* d_vf=nullptr; CUDA_CHECK(cudaMalloc(&d_vf,M*sizeof(double))); CUDA_CHECK(cudaMemcpy(d_vf,vf.data(),M*sizeof(double),cudaMemcpyHostToDevice));
        for(int filt=0; filt<2; ++filt) for(int k=0;k<4;++k){
            MatrixPredicateF64 p{MatrixCmp::GT,0.0,0.0};
            std::vector<uint64_t> gpu(G2), cpu(G2); std::vector<double> tmp(G2);
            matrix_gpu_group_reduce_dev_f64(d_k,d_vf,M,G2,OPS[k],p,filt==1,gpu.data(),d_nv);
            if(filt) matrix_cpu_group_reduce_f64_pred(keys.data(),vf.data(),M,G2,OPS[k],p,tmp.data(),nv.data());
            else     matrix_cpu_group_reduce_f64(keys.data(),vf.data(),M,G2,OPS[k],tmp.data(),nv.data());
            for(uint32_t g=0;g<G2;++g) cpu[g]=matrix_bit_cast<uint64_t>(tmp[g]);
            std::printf("  f64 %s %-5s masked %s\n", filt?"GT0":"all",ON[k], gpu==cpu?"OK":"MISMATCH"); assert(gpu==cpu);
            std::vector<uint64_t> gpuN(G2), cpuN(G2); std::vector<double> tmpN(G2);
            matrix_gpu_group_reduce_dev_f64(d_k,d_vf,M,G2,OPS[k],p,filt==1,gpuN.data(),d_an);
            if(filt) matrix_cpu_group_reduce_f64_pred(keys.data(),vf.data(),M,G2,OPS[k],p,tmpN.data(),an.data());
            else     matrix_cpu_group_reduce_f64(keys.data(),vf.data(),M,G2,OPS[k],tmpN.data(),an.data());
            for(uint32_t g=0;g<G2;++g) cpuN[g]=matrix_bit_cast<uint64_t>(tmpN[g]); assert(gpuN==cpuN);
            std::vector<uint64_t> gpu0(G2), cpu0(G2); std::vector<double> tmp0(G2);
            matrix_gpu_group_reduce_dev_f64(d_k,d_vf,M,G2,OPS[k],p,filt==1,gpu0.data(),nullptr);
            if(filt) matrix_cpu_group_reduce_f64_pred(keys.data(),vf.data(),M,G2,OPS[k],p,tmp0.data(),nullptr);
            else     matrix_cpu_group_reduce_f64(keys.data(),vf.data(),M,G2,OPS[k],tmp0.data(),nullptr);
            for(uint32_t g=0;g<G2;++g) cpu0[g]=matrix_bit_cast<uint64_t>(tmp0[g]); assert(gpu0==cpu0);
        }
        CUDA_CHECK(cudaFree(d_vf));
        CUDA_CHECK(cudaFree(d_k)); CUDA_CHECK(cudaFree(d_nv)); CUDA_CHECK(cudaFree(d_an));
    }

    std::printf("ALL GPU-CATALOG-GROUPED TESTS PASSED\n");
    return 0;
}
