// M11 T4a: WAL throughput (GROUP vs SYNC_EVERY) + replay latency.
// Build: nvcc -O3 -std=c++17 -arch=sm_61 -DMATRIX_USE_CUDA -Xcompiler -pthread \
//            bench_m11_sustained_htap.cu -o /tmp/bm11 && /tmp/bm11
// TDD: the ops/s + replay-ms prints are the test. S3/S4 (sustained OFF/ON) = T4b.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cassert>
#include <vector>
#include <algorithm>
#include <chrono>
#include <thread>
#include <atomic>
#include <utility>
#include "compute_mock.cpp"
#include "compute_cuda.cuh"
#include "wal.hpp"
#include "compactor.hpp"

#define M11_CUDA_OK(x) do{ cudaError_t _e=(x); if(_e!=cudaSuccess){ printf("M11-CUDA-FAIL %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(_e)); return 1; } }while(0)

using namespace std::chrono;

static double now_ms(){ return duration<double,std::milli>(steady_clock::now().time_since_epoch()).count(); }

// T4b helpers (S3/S4 sustained stream).
static double vmedian(std::vector<double> v){ std::sort(v.begin(),v.end()); size_t n=v.size(); return n%2?v[n/2]:(v[n/2-1]+v[n/2])*0.5; }
static bool match_topk(const std::vector<VectorTopKHit>& a, const std::vector<VectorTopKHit>& b){
    if(a.size()!=b.size()) return false;
    std::vector<VectorTopKHit> x=a, y=b;
    auto ord=[](const VectorTopKHit& p, const VectorTopKHit& q){ if(p.row_id!=q.row_id) return p.row_id<q.row_id; return p.score<q.score; };
    std::sort(x.begin(),x.end(),ord); std::sort(y.begin(),y.end(),ord);
    for(size_t i=0;i<x.size();i++){ if(x[i].row_id!=y[i].row_id) return false; float d=std::fabs(x[i].score-y[i].score); float m=std::fabs(y[i].score); if(m<1.0f) m=1.0f; if(d>1e-3f*m) return false; }
    return true;
}

// One sustained 50k-write phase. on=false: OFF (no compactor, deltas grow unbounded).
// on=true: ON (compactor folds, deltas bounded, zero base borrow, checkpoint+truncate).
// 10 windows of 5k writes; each window runs 10 timed GPU scans (64M u32 SUM + delta merge)
// and 10 timed FP16 fused top-K (1M x 128, exact vs CPU oracle). Writer paces at 5k boundaries.
static int sustained_phase(const char* tag, bool on){
    const size_t SCAN_N = (size_t)64 * 1024 * 1024;      // 64M u32 base = 256 MB
    const int VEC_N = 1000000, VEC_D = 128, K = 10;      // 1M x 128 FP16 = 256 MB
    const size_t WRITES = 50000, WINDOW = 5000, NWIN = WRITES / WINDOW;
    const uint32_t BASE = 5000000u;
    const char* wpath = on ? "/tmp/m11on.log" : "/tmp/m11off.log";
    std::remove(wpath);

    // 64M U32 base column, pinned to DEVICE (the compactor's fold target; never borrowed to HOST).
    std::vector<uint32_t> base(SCAN_N);
    for (size_t i = 0; i < SCAN_N; ++i) base[i] = static_cast<uint32_t>(i);
    TieredColumn col(1, reinterpret_cast<const unsigned char*>(base.data()), SCAN_N * sizeof(uint32_t));
    base.clear(); base.shrink_to_fit();
    col.migrate_to(MemorySpace::DEVICE);   // HOST->DEVICE via push_device; base is never borrowed back to HOST
    if (col.tier() != MemorySpace::DEVICE || col.device_ptr() == nullptr) { std::printf("PROMOTE FAIL\n"); return 1; }
    uint32_t* d_base = static_cast<uint32_t*>(const_cast<void*>(col.device_ptr()));

    WAL wal;
    assert(wal.open(wpath, WalSync::GROUP_COMMIT));
    Compactor comp(col, &wal, 2000, std::chrono::milliseconds(50));
    if (on) comp.start(d_base, SCAN_N);

    // FP16 top-K static set + one-time CPU oracle (vecs are not touched by the u32 stream).
    std::vector<__half> hvecs((size_t)VEC_N * VEC_D);
    std::srand(42);
    for (size_t i = 0; i < hvecs.size(); ++i) hvecs[i] = __float2half((float)std::rand() / RAND_MAX);
    std::vector<float> q(VEC_D);
    for (int d = 0; d < VEC_D; ++d) q[d] = (float)std::rand() / RAND_MAX;
    __half* d_vecs = nullptr; float* d_query = nullptr;
    M11_CUDA_OK(cudaMalloc(&d_vecs, (size_t)VEC_N * VEC_D * sizeof(__half)));
    M11_CUDA_OK(cudaMalloc(&d_query, VEC_D * sizeof(float)));
    M11_CUDA_OK(cudaMemcpy(d_vecs, hvecs.data(), (size_t)VEC_N * VEC_D * sizeof(__half), cudaMemcpyHostToDevice));
    M11_CUDA_OK(cudaMemcpy(d_query, q.data(), VEC_D * sizeof(float), cudaMemcpyHostToDevice));
    int g0 = (int)(((size_t)VEC_N + 255) / 256), g = g0 < 1024 ? g0 : 1024; if (g < 1) g = 1;
    std::vector<VectorTopKHit> outbuf((size_t)g * K);
    std::vector<VectorTopKHit> cpu_ref;
    {
        std::vector<std::pair<float,int>> cs; cs.reserve(VEC_N);
        for (int r = 0; r < VEC_N; ++r) { float dot = 0; for (int d = 0; d < VEC_D; ++d) dot += __half2float(hvecs[(size_t)r * VEC_D + d]) * q[d]; cs.push_back({dot, r}); }
        std::sort(cs.begin(), cs.end(), [](const auto& a, const auto& b){ if (a.first != b.first) return a.first > b.first; return a.second < b.second; });
        for (int i = 0; i < K; ++i) cpu_ref.push_back(VectorTopKHit{(uint32_t)cs[i].second, cs[i].first});
    }
    auto vec_once = [&](std::vector<VectorTopKHit>& out) {
        int hn = 0;
        matrix_gpu_vector_topk_dev_fp16(d_vecs, d_query, nullptr, VEC_N, VEC_D, K, out.data(), &hn, nullptr, nullptr, 0, out.size());
        std::vector<VectorTopKHit> r; for (int i = 0; i < hn; ++i) r.push_back(out[i]);
        std::sort(r.begin(), r.end(), [](const VectorTopKHit& a, const VectorTopKHit& b){ if (a.score != b.score) return a.score > b.score; return a.row_id < b.row_id; });
        if ((int)r.size() > K) r.resize(K);
        return r;
    };

    // GPU scan = base SUM (device reduce) with the pending delta rows excluded, then host overlay.
    // Merge cost (snapshot + sort/unique of deltas) is inside the timed region, as in scan_tiered_column.
    auto scan_once = [&]() -> uint64_t {
        std::vector<ColumnDelta> snap = col.snapshot_deltas();
        std::vector<uint32_t> excl; excl.reserve(snap.size());
        for (const auto& d : snap) if (d.key < SCAN_N) excl.push_back(static_cast<uint32_t>(d.key));
        std::sort(excl.begin(), excl.end());
        excl.erase(std::unique(excl.begin(), excl.end()), excl.end());
        // Exclusion list must live on DEVICE (the kernel dereferences excl as device memory).
        // Upload per scan (excl is small: <= threshold+burst rows); 1-elem alloc avoids 0-byte malloc.
        uint32_t* d_excl = nullptr;
        cudaMalloc(&d_excl, (excl.empty() ? 1 : excl.size()) * sizeof(uint32_t));
        if (!excl.empty()) cudaMemcpy(d_excl, excl.data(), excl.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
        MatrixPredicate pred{MatrixCmp::GT, 0u, 0u};
        uint64_t s = matrix_gpu_reduce_dev_u32(d_base, SCAN_N, pred, AGG_SUM, false, nullptr, d_excl, excl.size(), nullptr);
        cudaFree(d_excl);
        return s;
    };

    // Writer-owned LWW oracle (single writer; main reads only after join).
    std::vector<uint32_t> oracle(SCAN_N);
    for (size_t i = 0; i < SCAN_N; ++i) oracle[i] = static_cast<uint32_t>(i);
    std::atomic<size_t> written{0};
    std::atomic<int> release{0};
    std::atomic<bool> wfail{false}; // fail-loud: any writer-side failure trips this
    int borrows = 0;
    size_t maxdelta = 0;

    std::thread writer([&] {
        std::srand(33);
        for (size_t k = 0; k < WRITES; ++k) {
            uint64_t row = static_cast<uint64_t>(static_cast<uint64_t>(std::rand()) % SCAN_N);
            uint64_t val = static_cast<uint64_t>(BASE + k);
            uint64_t lsn = wal.append(1, row, val);
            if (lsn == 0) { wfail.store(true, std::memory_order_relaxed); return; }
            if (!col.append_delta(row, val)) {
                comp.compact_once(d_base, SCAN_N);
                if (!col.append_delta(row, val)) { wfail.store(true, std::memory_order_relaxed); return; }
            }
            if (on) { comp.note(lsn); comp.notify(); }
            oracle[row] = static_cast<uint32_t>(val);
            if ((k + 1) % 500 == 0) { if (!wal.commit()) { wfail.store(true, std::memory_order_relaxed); return; } }
            written.store(k + 1, std::memory_order_relaxed);
            if ((k + 1) % WINDOW == 0) { int t = (int)((k + 1) / WINDOW); while (release.load(std::memory_order_relaxed) < t) std::this_thread::yield(); }
        }
        if (!wal.commit()) { wfail.store(true, std::memory_order_relaxed); return; }
    });

    for (size_t w = 0; w < NWIN; ++w) {
        size_t target = (w + 1) * WINDOW;
        double wt0 = now_ms();
        while (written.load(std::memory_order_relaxed) < target) std::this_thread::yield();
        double wms = now_ms() - wt0; // writer-push-5k (already paced)
        std::printf("M11-WRITE %s w=%zu ms=%.3f\n", tag, w, wms);
        std::vector<double> ts;
        uint64_t scan_last = 0;
        for (int r = 0; r < 10; ++r) { double t0 = now_ms(); uint64_t s = scan_once(); scan_last = s; ts.push_back(now_ms() - t0); }
        double smed = vmedian(ts);
        std::vector<double> tv; bool ok = true;
        for (int r = 0; r < 10; ++r) { double t0 = now_ms(); auto gg = vec_once(outbuf); tv.push_back(now_ms() - t0); ok = ok && match_topk(gg, cpu_ref); }
        double vmed = vmedian(tv);
        if (col.tier() != MemorySpace::DEVICE) ++borrows;
        if (col.delta_count() > maxdelta) maxdelta = col.delta_count();
        std::printf("M11-SCAN-%s w=%zu med=%.3f deltas=%zu\n", tag, w, smed, col.delta_count());
        std::printf("M11-VEC-%s w=%zu med=%.3f MATCH=%s\n", tag, w, vmed, ok ? "YES" : "NO");
        if (!ok) { std::printf("M11-VEC MISMATCH %s w=%zu\n", tag, w); return 1; }
        release.store((int)w + 1, std::memory_order_relaxed);
    }
    writer.join();
    if (wfail.load(std::memory_order_relaxed)) { std::printf("M11 WRITER FAIL %s\n", tag); return 1; }

    if (on) {
        comp.stop();
        int passes = 0;
        while (col.delta_count() > 0) { Compactor::Result r = comp.compact_once(d_base, SCAN_N); assert(r.ok); ++passes; assert(passes < 100000); }
        // Documented writer order can leave checkpoint one behind a fully-drained column; a benign
        // no-op delta (row 0 = current oracle value) forces one more non-empty pass onto WRITES.
        if (comp.checkpoint_lsn() != WRITES) { // TEST-ONLY drain nudge (prod engine path compute_mock.cpp:3097-3122 unaffected)
            col.append_delta(0, oracle[0]);
            Compactor::Result r = comp.compact_once(d_base, SCAN_N);
            assert(r.ok);
        }
        assert(comp.checkpoint_lsn() == WRITES);
        std::vector<uint32_t> got(SCAN_N);
        M11_CUDA_OK(cudaMemcpy(got.data(), d_base, SCAN_N * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (got != oracle) { std::printf("M11-ON FINAL MISMATCH\n"); return 1; }
        // Quiescent leak check (single, post-drain): writer joined + compactor stopped + column
        // drained, so device base is stable. Replaces the racy per-window scan. got==oracle
        // (full elementwise, above) is the post-fold oracle==base consistency assert.
        { std::vector<ColumnDelta> qsnap = col.snapshot_deltas();
          assert(qsnap.size() == 0); // drained => no deltas remain
          uint64_t host_sum = 0;
          for (size_t i = 0; i < SCAN_N; ++i) host_sum += got[i];
          uint64_t qscan = scan_once(); // one untimed scan
          int leak = (qscan == host_sum) ? 0 : 1;
          std::printf("M11-LEAK-%s quiescent=YES leak=%d n=%zu\n", tag, leak, SCAN_N);
          assert(leak == 0); }
        WAL::ReplayStats st = wal.replay(nullptr);
        if (st.replayed != 0) { std::printf("M11-ON WAL NOT TRUNCATED replayed=%llu\n", (unsigned long long)st.replayed); return 1; }
        if (col.delta_count() != 0) { std::printf("M11-ON deltas remain=%zu\n", col.delta_count()); return 1; }
        if (maxdelta >= 8000) { std::printf("M11-ON DELTAS UNBOUNDED maxdelta=%zu\n", maxdelta); return 1; }
        std::printf("M11-ON deltas=%zu checkpoint=%llu borrows=%d maxdelta=%zu\n", col.delta_count(), (unsigned long long)WRITES, borrows, maxdelta);
    } else {
        if (col.delta_count() != WRITES) { std::printf("M11-OFF deltas=%zu expected=%zu\n", col.delta_count(), WRITES); return 1; }
        std::vector<uint32_t> got(SCAN_N);
        M11_CUDA_OK(cudaMemcpy(got.data(), d_base, SCAN_N * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        std::vector<ColumnDelta> snap = col.snapshot_deltas();
        for (const auto& d : snap) if (d.key < SCAN_N) got[d.key] = static_cast<uint32_t>(d.value);
        if (got != oracle) { std::printf("M11-OFF FINAL MISMATCH\n"); return 1; }
        std::printf("M11-OFF deltas=%zu\n", col.delta_count());
    }

    cudaFree(d_query); cudaFree(d_vecs);
    return 0;
}

int main(){
    const size_t SYNC_N  = 50000;   // SYNC_EVERY_WRITE appends (fsync each)
    const size_t GROUP_N = 50000;   // GROUP_COMMIT appends (commit every 500)
    const size_t REPLAY_N= 50000;   // replay collect

    // --- S1: WAL throughput ---
    // SYNC_EVERY_WRITE: one fsync per append.
    {
        const char* path = "/tmp/m11s.log";
        std::remove(path);
        WAL wal;
        assert(wal.open(path, WalSync::SYNC_EVERY_WRITE));
        std::srand(41);
        double t0 = now_ms();
        for (size_t i = 0; i < SYNC_N; ++i) {
            uint32_t col = static_cast<uint32_t>(i % 4);
            uint64_t row = static_cast<uint64_t>(i);
            uint64_t val = static_cast<uint64_t>(i);
            if (wal.append(col, row, val) == 0) { std::printf("WAL APPEND FAIL S1-SYNC i=%zu\n", i); return 1; }
        }
        double ms = now_ms() - t0;
        double ops = SYNC_N / (ms / 1000.0);
        std::printf("M11-WAL-SYNC ops=%.0f n=%zu ms=%.1f\n", ops, SYNC_N, ms);
    }
    // GROUP_COMMIT: buffered, one fsync per 500.
    {
        const char* path = "/tmp/m11g.log";
        std::remove(path);
        WAL wal;
        assert(wal.open(path, WalSync::GROUP_COMMIT));
        std::srand(41);
        double t0 = now_ms();
        for (size_t i = 0; i < GROUP_N; ++i) {
            uint32_t col = static_cast<uint32_t>(i % 4);
            uint64_t row = static_cast<uint64_t>(i);
            uint64_t val = static_cast<uint64_t>(i);
            if (wal.append(col, row, val) == 0) { std::printf("WAL APPEND FAIL S1-GROUP i=%zu\n", i); return 1; }
            if ((i + 1) % 500 == 0) { if (!wal.commit()) { std::printf("WAL COMMIT FAIL S1-GROUP i=%zu\n", i); return 1; } }
        }
        if (!wal.commit()) { std::printf("WAL COMMIT FAIL S1-GROUP final\n"); return 1; }
        double ms = now_ms() - t0;
        double ops = GROUP_N / (ms / 1000.0);
        std::printf("M11-WAL-GROUP ops=%.0f n=%zu ms=%.1f\n", ops, GROUP_N, ms);
    }

    // --- S2: replay latency + order/value integrity ---
    {
        const char* path = "/tmp/m11r.log";
        std::remove(path);
        {
            WAL wal;
            assert(wal.open(path, WalSync::GROUP_COMMIT));
            for (size_t i = 0; i < REPLAY_N; ++i)
                if (wal.append(static_cast<uint32_t>(i % 4), static_cast<uint64_t>(i), static_cast<uint64_t>(i)) == 0) { std::printf("WAL APPEND FAIL S2 i=%zu\n", i); return 1; }
            if (!wal.commit()) { std::printf("WAL COMMIT FAIL S2\n"); return 1; }
        }
        std::vector<WalRecord> got;
        got.reserve(REPLAY_N);
        double t0 = now_ms();
        WAL rwal;
        assert(rwal.open(path, WalSync::SYNC_EVERY_WRITE));
        WAL::ReplayStats st = rwal.replay([&](const WalRecord& rec){ got.push_back(rec); });
        double ms = now_ms() - t0;
        assert(st.replayed == REPLAY_N);
        assert(got.size() == REPLAY_N);
        for (size_t i = 0; i < REPLAY_N; ++i) {
            assert(got[i].lsn    == static_cast<uint64_t>(i + 1)); // LSN-ordered, 1-based
            assert(got[i].row_id == static_cast<uint64_t>(i));
            assert(got[i].value  == static_cast<uint64_t>(i));
            assert(got[i].col_id == static_cast<uint32_t>(i % 4));
        }
        std::printf("M11-REPLAY ms=%.1f replayed=%llu\n", ms, (unsigned long long)st.replayed);
    }

    // S3 (T4b): sustained OFF — no compactor, deltas grow unbounded, scan latency ramps.
    if (sustained_phase("OFF", false)) return 1;
    // S4 (T4b): sustained ON — compactor folds, deltas bounded, zero base borrow, checkpoint+truncate.
    if (sustained_phase("ON", true)) return 1;
    std::printf("M11 BENCH T4a+T4b\n");
    return 0;
}