// M4 HTAP freshness: committed kv_ writes -> ColumnDelta on registered TieredColumn,
// merged on scan (no full re-copy). (a) point writes visible to scans, (b) concurrent
// writes+scans race-free (TSAN), (c) no full re-copy per write.
#include "compute_mock.cpp"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <thread>
#include <vector>

static uint64_t agg(CPUMockEngine& eng, uint64_t id, MatrixAggOp op) {
    MatrixQuery q{}; q.value_col = id; q.agg = op; std::vector<uint64_t> o;
    auto st = eng.execute_query(q, o);
    assert(st == MatrixQueryStatus::OK && o.size() == 1);
    return o[0];
}

// (a) point writes visible to scans: a committed txn put updates the scanned result
// (update existing row + append beyond range) without mutating the base column.
static void test_point_writes_visible() {
    std::vector<uint32_t> v = {10, 20, 30, 40, 50};
    CPUMockEngine eng;
    eng.load_scan_column(1, v.data(), v.size());
    eng.enable_htap_sync(1);

    assert(agg(eng, 1, AGG_SUM) == 150 && "baseline SUM");
    assert(agg(eng, 1, AGG_COUNT) == 5 && "baseline COUNT");

    // update row 1 (value 20 -> 200)
    eng.begin(); eng.txn_put(1, 200); eng.commit();
    assert(agg(eng, 1, AGG_SUM) == 150 - 20 + 200 && "SUM reflects committed update");
    assert(agg(eng, 1, AGG_COUNT) == 5 && "COUNT unchanged on in-range update");
    assert(agg(eng, 1, AGG_MIN) == 10 && agg(eng, 1, AGG_MAX) == 200 && "MIN/MAX reflect update");

    // append beyond range: row 5 (new) = 7
    eng.begin(); eng.txn_put(5, 7); eng.commit();
    assert(agg(eng, 1, AGG_SUM) == 150 - 20 + 200 + 7 && "SUM reflects append-delta");
    assert(agg(eng, 1, AGG_COUNT) == 6 && "COUNT grows on out-of-range append");

    // last write wins for same key
    eng.begin(); eng.txn_put(1, 5); eng.commit();
    assert(agg(eng, 1, AGG_SUM) == 150 - 20 + 5 + 7 && "last write wins");
    assert(agg(eng, 1, AGG_MAX) == 50 && "MAX drops after overwrite");

    std::cout << "[htap] point writes visible: ok\n";
}

// (c) no full re-copy per write: the base column buffer is unchanged while deltas accumulate.
static void test_no_full_recopy() {
    std::vector<uint32_t> v(1024);
    for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<uint32_t>(i);
    CPUMockEngine eng;
    eng.load_scan_column(2, v.data(), v.size());
    eng.enable_htap_sync(2);

    const uint64_t sum_before = agg(eng, 2, AGG_SUM);
    const void* ptr_before = eng.column_host_ptr(2);
    const size_t bytes_before = eng.column_size_bytes(2);
    const uint64_t cksum_before = eng.column_checksum(2);

    // many point writes (updates + appends) — must NOT copy the base column
    for (uint64_t i = 0; i < 256; ++i) {
        eng.begin(); eng.txn_put(i, static_cast<uint64_t>(1000 + i)); eng.commit();          // update
        eng.begin(); eng.txn_put(1024 + i, static_cast<uint64_t>(i)); eng.commit();         // append
    }

    const void* ptr_after = eng.column_host_ptr(2);
    const size_t bytes_after = eng.column_size_bytes(2);
    const uint64_t cksum_after = eng.column_checksum(2);
    assert(ptr_after == ptr_before && "base host_ptr unchanged (no re-copy)");
    assert(bytes_after == bytes_before && "base size unchanged (no re-copy)");
    // the base column bytes are untouched; deltas live in the append-only buffer
    assert(cksum_after == cksum_before && "base column checksum unchanged");

    // but scans DO reflect the writes (merged from delta buffer)
    uint64_t expected = 0;
    for (uint64_t i = 0; i < 1024; ++i) expected += (i < 256) ? (1000 + i) : i; // first 256 updated
    for (uint64_t i = 0; i < 256; ++i) expected += i;                           // 256 appended rows
    assert(agg(eng, 2, AGG_SUM) == expected && "scan merges deltas without re-copy");
    assert(agg(eng, 2, AGG_COUNT) == 1024 + 256 && "count includes appended deltas");

    // delta buffer actually holds the writes (append-only)
    assert(eng.column_delta_count(2) == 512 && "append-only delta buffer grew");

    std::cout << "[htap] no full re-copy: ok\n";
}

// (b) concurrent writes+scans race-free: single writer thread (engine txn model is
// single-threaded) + concurrent reader threads scanning. Run under TSAN. Correctness:
// no crash / data race; scans return a coherent value.
static void test_concurrent_writes_scans() {
    std::vector<uint32_t> v(512, 1);
    CPUMockEngine eng;
    eng.load_scan_column(3, v.data(), v.size());
    eng.enable_htap_sync(3);

    const int READERS = 1; // 1 writer + 1 reader: exercises write/scan delta race under TSan
    const int ITERS = 1000;
    std::vector<std::thread> threads;

    // Single writer: serialized commits (matches engine txn contract).
    threads.emplace_back([&]() {
        for (int i = 0; i < ITERS; ++i) {
            const uint64_t key = static_cast<uint64_t>(i % 512);
            eng.begin(); eng.txn_put(key, 2); eng.commit();
        }
    });
    for (int r = 0; r < READERS; ++r) {
        threads.emplace_back([&]() {
            for (int i = 0; i < ITERS; ++i) {
                MatrixQuery q{}; q.value_col = 3; q.agg = AGG_SUM; std::vector<uint64_t> o;
                auto st = eng.execute_query(q, o);
                assert(st == MatrixQueryStatus::OK && o.size() == 1);
                // value is between all-1s (512) and all-2s (1024)
                assert(o[0] >= 512 && o[0] <= 1024 && "coherent SUM under concurrency");
            }
        });
    }
    for (auto& t : threads) t.join();

    // final state: every row was written to 2 at least once
    assert(agg(eng, 3, AGG_SUM) == 1024 && "all rows updated to 2");
    std::cout << "[htap] concurrent writes+scans (race-free): ok\n";
}

int main() {
    test_point_writes_visible();
    test_no_full_recopy();
    test_concurrent_writes_scans();
    std::cout << "ALL HTAP SYNC TESTS PASS\n";
    return 0;
}
