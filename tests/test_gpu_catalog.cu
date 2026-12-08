// GPU-3 cross-check (Colab/nvcc only): execute_query over a DEVICE/VRAM-resident catalog column must
// equal the CPU reducer over the same bytes — for u32/i64/f64 x {COUNT,SUM,MIN,MAX} x {filtered,unfiltered}.
// This proves the *analytical* path (not just the legacy scan column) runs on the GPU and matches the
// oracle: pin a column to VRAM (CPUMockEngine::pin_device), run execute_query (which now dispatches the
// verified matrix_gpu_reduce_dev_* kernels when tier()==DEVICE), and compare to matrix_cpu_reduce_*.
// Merge gate for GPU-3. Build (Colab T4):
//   nvcc -std=c++17 -O3 -x cu -D_GNU_SOURCE -Xcompiler -pthread -DMATRIX_USE_CUDA test_gpu_catalog.cu -o test_gpu_catalog && ./test_gpu_catalog
#include "compute_mock.cpp"   // CPUMockEngine (execute_query, pin_device) + matrix_cpu_reduce_* oracle
#include "compute_cuda.cuh"   // defines matrix_gpu_reduce_dev_* (forward-declared in compute_mock.cpp)
#include <cstdio>
#include <cassert>
#include <cstdint>
#include <vector>

static const MatrixAggOp OPS[] = {AGG_COUNT, AGG_SUM, AGG_MIN, AGG_MAX};
static const char* ON[] = {"COUNT", "SUM", "MIN", "MAX"};

int main() {
    const size_t N = 1u << 20;

    // ---- u32: values 0..999, filter GT 500 (a known subset) + unfiltered ----
    {
        std::vector<uint32_t> v(N);
        for (size_t i = 0; i < N; ++i) v[i] = static_cast<uint32_t>(i % 1000);
        CPUMockEngine eng;
        eng.load_scan_column(1, v.data(), N);
        assert(eng.pin_device(1) && "u32 column must pin to VRAM");   // now DEVICE-resident
        std::printf("GPU-3 u32 execute_query (DEVICE-resident) vs matrix_cpu_reduce*:\n");
        for (int filt = 0; filt < 2; ++filt) for (int k = 0; k < 4; ++k) {
            MatrixQuery q; q.value_col = 1; q.agg = OPS[k];
            q.has_filter = (filt == 1); q.cmp = MatrixCmp::GT; q.threshold = 500;
            std::vector<uint64_t> out;
            const MatrixQueryStatus st = eng.execute_query(q, out);
            assert(st == MatrixQueryStatus::OK && out.size() == 1);
            const uint64_t gpu = out[0];
            const uint64_t cpu = q.has_filter
                ? matrix_cpu_reduce_pred(v.data(), N, MatrixPredicate{MatrixCmp::GT, 500, 0}, OPS[k])
                : matrix_cpu_reduce_all(v.data(), N, OPS[k]);
            std::printf("  %-9s %-5s GPU=%llu CPU=%llu  %s\n", filt ? "GT500" : "all", ON[k],
                        (unsigned long long)gpu, (unsigned long long)cpu, gpu == cpu ? "OK" : "*** MISMATCH ***");
            assert(gpu == cpu && "u32 execute_query DEVICE path == matrix_cpu_reduce*");
        }
    }

    // ---- i64: negatives + values > 2^32, filter GT 0 + unfiltered ----
    {
        std::vector<int64_t> v(N);
        for (size_t i = 0; i < N; ++i) v[i] = ((int64_t)(i % 4000) - 2000) * 3000000LL;
        CPUMockEngine eng;
        eng.load_scan_column_i64(1, v.data(), N);
        assert(eng.pin_device(1) && "i64 column must pin to VRAM");
        std::printf("GPU-3 i64 execute_query (DEVICE-resident) vs matrix_cpu_reduce*_i64:\n");
        for (int filt = 0; filt < 2; ++filt) for (int k = 0; k < 4; ++k) {
            MatrixQuery q; q.value_col = 1; q.agg = OPS[k];
            q.has_filter = (filt == 1); q.cmp = MatrixCmp::GT; q.lo_i64 = 0; q.hi_i64 = 0;
            std::vector<uint64_t> out;
            const MatrixQueryStatus st = eng.execute_query(q, out);
            assert(st == MatrixQueryStatus::OK && out.size() == 1);
            const int64_t gpu = static_cast<int64_t>(out[0]);
            const int64_t cpu = q.has_filter
                ? matrix_cpu_reduce_pred_i64(v.data(), N, MatrixPredicateI64{MatrixCmp::GT, 0, 0}, OPS[k])
                : matrix_cpu_reduce_all_i64(v.data(), N, OPS[k]);
            std::printf("  %-9s %-5s GPU=%lld CPU=%lld  %s\n", filt ? "GT0" : "all", ON[k],
                        (long long)gpu, (long long)cpu, gpu == cpu ? "OK" : "*** MISMATCH ***");
            assert(gpu == cpu && "i64 execute_query DEVICE path == matrix_cpu_reduce*_i64");
        }
    }

    // ---- f64: half-integers (exact order-independent SUM), filter GT 0 + unfiltered ----
    {
        std::vector<double> v(N);
        for (size_t i = 0; i < N; ++i) v[i] = ((double)((int64_t)(i % 2000) - 1000)) * 0.5;
        CPUMockEngine eng;
        eng.load_scan_column_f64(1, v.data(), N);
        assert(eng.pin_device(1) && "f64 column must pin to VRAM");
        std::printf("GPU-3 f64 execute_query (DEVICE-resident, half-integers) vs matrix_cpu_reduce*_f64:\n");
        for (int filt = 0; filt < 2; ++filt) for (int k = 0; k < 4; ++k) {
            MatrixQuery q; q.value_col = 1; q.agg = OPS[k];
            q.has_filter = (filt == 1); q.cmp = MatrixCmp::GT; q.lo_f64 = 0.0; q.hi_f64 = 0.0;
            std::vector<uint64_t> out;
            const MatrixQueryStatus st = eng.execute_query(q, out);
            assert(st == MatrixQueryStatus::OK && out.size() == 1);
            const double gpu = matrix_bit_cast<double>(out[0]);
            const double cpu = q.has_filter
                ? matrix_cpu_reduce_pred_f64(v.data(), N, MatrixPredicateF64{MatrixCmp::GT, 0.0, 0.0}, OPS[k])
                : matrix_cpu_reduce_all_f64(v.data(), N, OPS[k]);
            std::printf("  %-9s %-5s GPU=%g CPU=%g  %s\n", filt ? "GT0" : "all", ON[k],
                        gpu, cpu, gpu == cpu ? "OK" : "*** MISMATCH ***");
            assert(gpu == cpu && "f64 execute_query DEVICE path == matrix_cpu_reduce*_f64");
        }
    }

    // ---- NULL-mask (DM-3j/M1b): dev wrappers skip NULL rows to match CPU nullable sentinels ----
    {
        std::printf("GPU-3 NULL-mask u32/i64/f64 scalar dev reduce vs CPU nullable:\n");
        const size_t M = 1024;
        // u32
        std::vector<uint32_t> vu(M); std::vector<uint8_t> nu(M,0);
        for (size_t i=0;i<M;++i){ vu[i]=(uint32_t)(i%100); nu[i]=(i%5==0)?1:0; } // 20% null
        std::vector<uint8_t> an(M,1);
        uint32_t* d_vu=nullptr; uint8_t* d_nu=nullptr; uint8_t* d_an=nullptr;
        CUDA_CHECK(cudaMalloc(&d_vu,M*sizeof(uint32_t))); CUDA_CHECK(cudaMemcpy(d_vu,vu.data(),M*sizeof(uint32_t),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_nu,M)); CUDA_CHECK(cudaMemcpy(d_nu,nu.data(),M,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_an,M)); CUDA_CHECK(cudaMemcpy(d_an,an.data(),M,cudaMemcpyHostToDevice));
        for(int filt=0; filt<2; ++filt) for(int k=0;k<4;++k){
            MatrixPredicate p{MatrixCmp::GT,50,0};
            uint64_t gpu = matrix_gpu_reduce_dev_u32(d_vu,M,p,OPS[k],filt==1,d_nu);
            uint64_t cpu = filt ? matrix_cpu_reduce_pred(vu.data(),M,p,OPS[k],nu.data())
                                : matrix_cpu_reduce_all_nullable(vu.data(),M,OPS[k],nu.data());
            std::printf("  u32 %s %-5s masked GPU=%llu CPU=%llu %s\n", filt?"GT50":"all",ON[k],(unsigned long long)gpu,(unsigned long long)cpu,gpu==cpu?"OK":"MISMATCH");
            assert(gpu==cpu);
            uint64_t gpuN = matrix_gpu_reduce_dev_u32(d_vu,M,p,OPS[k],filt==1,d_an);
            uint64_t cpuN = filt ? matrix_cpu_reduce_pred(vu.data(),M,p,OPS[k],an.data())
                                 : matrix_cpu_reduce_all_nullable(vu.data(),M,OPS[k],an.data());
            std::printf("  u32 %s %-5s allnull GPU=%llu CPU=%llu %s\n", filt?"GT50":"all",ON[k],(unsigned long long)gpuN,(unsigned long long)cpuN,gpuN==cpuN?"OK":"MISMATCH");
            assert(gpuN==cpuN);
            uint64_t gpu0 = matrix_gpu_reduce_dev_u32(d_vu,M,p,OPS[k],filt==1,nullptr);
            uint64_t cpu0 = filt ? matrix_cpu_reduce_pred(vu.data(),M,p,OPS[k],nullptr) : matrix_cpu_reduce_all(vu.data(),M,OPS[k]);
            assert(gpu0==cpu0);
        }
        CUDA_CHECK(cudaFree(d_vu)); CUDA_CHECK(cudaFree(d_nu)); CUDA_CHECK(cudaFree(d_an));
        // i64
        std::vector<int64_t> vi(M); std::vector<uint8_t> ni(M,0);
        for(size_t i=0;i<M;++i){ vi[i]=((int64_t)(i%200)-100)*1000LL; ni[i]=(i%7==0)?1:0; }
        std::vector<uint8_t> ani(M,1);
        int64_t* d_vi=nullptr; uint8_t* d_ni=nullptr; uint8_t* d_ani=nullptr;
        CUDA_CHECK(cudaMalloc(&d_vi,M*sizeof(int64_t))); CUDA_CHECK(cudaMemcpy(d_vi,vi.data(),M*sizeof(int64_t),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_ni,M)); CUDA_CHECK(cudaMemcpy(d_ni,ni.data(),M,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_ani,M)); CUDA_CHECK(cudaMemcpy(d_ani,ani.data(),M,cudaMemcpyHostToDevice));
        for(int filt=0; filt<2; ++filt) for(int k=0;k<4;++k){
            MatrixPredicateI64 p{MatrixCmp::GT,0,0};
            int64_t gpu = matrix_gpu_reduce_dev_i64(d_vi,M,p,OPS[k],filt==1,d_ni);
            int64_t cpu = filt ? matrix_cpu_reduce_pred_i64(vi.data(),M,p,OPS[k],ni.data())
                               : matrix_cpu_reduce_all_i64_nullable(vi.data(),M,OPS[k],ni.data());
            std::printf("  i64 %s %-5s masked GPU=%lld CPU=%lld %s\n", filt?"GT0":"all",ON[k],(long long)gpu,(long long)cpu,gpu==cpu?"OK":"MISMATCH");
            assert(gpu==cpu);
            int64_t gpuN = matrix_gpu_reduce_dev_i64(d_vi,M,p,OPS[k],filt==1,d_ani);
            int64_t cpuN = filt ? matrix_cpu_reduce_pred_i64(vi.data(),M,p,OPS[k],ani.data())
                                : matrix_cpu_reduce_all_i64_nullable(vi.data(),M,OPS[k],ani.data());
            std::printf("  i64 %s %-5s allnull GPU=%lld CPU=%lld %s\n", filt?"GT0":"all",ON[k],(long long)gpuN,(long long)cpuN,gpuN==cpuN?"OK":"MISMATCH");
            assert(gpuN==cpuN);
            int64_t gpu0 = matrix_gpu_reduce_dev_i64(d_vi,M,p,OPS[k],filt==1,nullptr);
            int64_t cpu0 = filt ? matrix_cpu_reduce_pred_i64(vi.data(),M,p,OPS[k],nullptr) : matrix_cpu_reduce_all_i64(vi.data(),M,OPS[k]);
            assert(gpu0==cpu0);
        }
        CUDA_CHECK(cudaFree(d_vi)); CUDA_CHECK(cudaFree(d_ni)); CUDA_CHECK(cudaFree(d_ani));
        // f64
        std::vector<double> vf(M); std::vector<uint8_t> nf(M,0);
        for(size_t i=0;i<M;++i){ vf[i]=((double)((int)(i%200)-100))*0.5; nf[i]=(i%6==0)?1:0; }
        std::vector<uint8_t> anf(M,1);
        double* d_vf=nullptr; uint8_t* d_nf=nullptr; uint8_t* d_anf=nullptr;
        CUDA_CHECK(cudaMalloc(&d_vf,M*sizeof(double))); CUDA_CHECK(cudaMemcpy(d_vf,vf.data(),M*sizeof(double),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_nf,M)); CUDA_CHECK(cudaMemcpy(d_nf,nf.data(),M,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_anf,M)); CUDA_CHECK(cudaMemcpy(d_anf,anf.data(),M,cudaMemcpyHostToDevice));
        for(int filt=0; filt<2; ++filt) for(int k=0;k<4;++k){
            MatrixPredicateF64 p{MatrixCmp::GT,0.0,0.0};
            double gpu = matrix_gpu_reduce_dev_f64(d_vf,M,p,OPS[k],filt==1,d_nf);
            double cpu = filt ? matrix_cpu_reduce_pred_f64(vf.data(),M,p,OPS[k],nf.data())
                              : matrix_cpu_reduce_all_f64_nullable(vf.data(),M,OPS[k],nf.data());
            std::printf("  f64 %s %-5s masked GPU=%g CPU=%g %s\n", filt?"GT0":"all",ON[k],gpu,cpu,gpu==cpu?"OK":"MISMATCH");
            assert(gpu==cpu);
            double gpuN = matrix_gpu_reduce_dev_f64(d_vf,M,p,OPS[k],filt==1,d_anf);
            double cpuN = filt ? matrix_cpu_reduce_pred_f64(vf.data(),M,p,OPS[k],anf.data())
                               : matrix_cpu_reduce_all_f64_nullable(vf.data(),M,OPS[k],anf.data());
            std::printf("  f64 %s %-5s allnull GPU=%g CPU=%g %s\n", filt?"GT0":"all",ON[k],gpuN,cpuN,gpuN==cpuN?"OK":"MISMATCH");
            assert(gpuN==cpuN);
            double gpu0 = matrix_gpu_reduce_dev_f64(d_vf,M,p,OPS[k],filt==1,nullptr);
            double cpu0 = filt ? matrix_cpu_reduce_pred_f64(vf.data(),M,p,OPS[k],nullptr) : matrix_cpu_reduce_all_f64(vf.data(),M,OPS[k]);
            assert(gpu0==cpu0);
        }
        CUDA_CHECK(cudaFree(d_vf)); CUDA_CHECK(cudaFree(d_nf)); CUDA_CHECK(cudaFree(d_anf));
    }

    std::printf("ALL GPU-CATALOG TESTS PASSED\n");
    return 0;
}
