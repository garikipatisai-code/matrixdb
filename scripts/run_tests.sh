#!/usr/bin/env bash
# CI gate for MatrixDB (CPU): compile + run every CPU test and the pipeline oracle.
# Exit 0 only if ALL pass; non-zero (= number of failures) otherwise. One command to verify the build.
#
#   ./run_tests.sh            # uses clang++ (falls back to g++ if clang++ is absent)
#   CXX=g++ ./run_tests.sh    # force a compiler
#
# Auto-discovers test_*.cpp (so new tests are picked up) and skips test_migration_gpu.cpp (needs nvcc/GPU).
# Portable: plain -O3 (no -mcpu), works on Linux/macOS/Colab.
set -u
cd "$(dirname "$0")/.."

# Pick a compiler: $CXX, else clang++, else g++.
if [ -n "${CXX:-}" ]; then :; elif command -v clang++ >/dev/null 2>&1; then CXX=clang++; else CXX=g++; fi
TMP="${TMPDIR:-/tmp}"
# SAN=1 builds every test under ASan+UBSan (QA-3) to catch UB/OOB; TSAN=1 builds under ThreadSanitizer
# (mutually exclusive with ASan — pick one). Both slower; use for a thorough pass. Neither is the default
# (plain optimized build), so wire at least one into CI explicitly if you want it enforced on every push —
# see .github/workflows/ci.yml's test-linux-asan-ubsan/test-linux-tsan jobs.
if [ "${TSAN:-0}" = "1" ]; then FLAGS="-std=c++20 -O1 -g -pthread -fsanitize=thread"; MODE=" [TSan]";
elif [ "${SAN:-0}" = "1" ]; then FLAGS="-std=c++20 -O1 -g -pthread -fsanitize=address,undefined"; MODE=" [ASan+UBSan]";
else FLAGS="-std=c++20 -O2 -Wall -Wextra -pthread"; MODE=""; fi
pass=0; fail=0; failed=""

echo "== MatrixDB CI (CXX=$CXX)$MODE =="
for src in tests/test_*.cpp; do
    [ "$(basename "$src")" = "test_migration_gpu.cpp" ] && continue        # GPU/Colab only (nvcc)
    name=$(basename "${src%.cpp}")
    if "$CXX" $FLAGS -Isrc -Iinclude "$src" -o "$TMP/mdb_$name" 2>"$TMP/mdb_$name.err" \
       && "$TMP/mdb_$name" >"$TMP/mdb_$name.out" 2>&1; then
        pass=$((pass + 1))
    else
        fail=$((fail + 1)); failed="$failed $name"
        echo "FAIL: $name"; tail -3 "$TMP/mdb_$name.err" "$TMP/mdb_$name.out" 2>/dev/null
    fi
done

# Pipeline oracle: the running binary must report the known scan-sum.
if "$CXX" -std=c++20 -O3 -pthread -Isrc -Iinclude src/main.cpp -o "$TMP/mdb_main" 2>"$TMP/mdb_main.err" \
   && "$TMP/mdb_main" 2>&1 | grep -q "Scan result sum: 83886070 (oracle 83886070)"; then
    oracle="OK"
else
    oracle="FAIL"; fail=$((fail + 1)); failed="$failed ORACLE"
fi

# CLI demo smoke: the shipped example tour must run end-to-end and report the known SUM(amount)=2575.
if "$CXX" -std=c++20 -O2 -pthread -Isrc -Iinclude src/matrixdb_cli.cpp -o "$TMP/mdb_cli" 2>"$TMP/mdb_cli.err" \
   && "$TMP/mdb_cli" -f examples/tour.sql 2>/dev/null | grep -q "2575"; then
    demo="OK"; rm -f examples/tour.db
else
    demo="FAIL"; fail=$((fail + 1)); failed="$failed DEMO"
fi

# matrixdbd (network server) must compile — HOST-ONLY to run (bind is blocked in the sandbox), so this is a
# compile-verify; the per-connection auth+serve path it relies on is runtime-tested in test_server_tcp.cpp.
if "$CXX" -std=c++20 -O2 -pthread -Isrc -Iinclude -c src/matrixdbd.cpp -o "$TMP/mdb_d.o" 2>"$TMP/mdb_d.err"; then
    server="OK"
else
    server="FAIL"; fail=$((fail + 1)); failed="$failed MATRIXDBD"
fi

echo "-----------------------------------------"
echo "tests passed: $pass   oracle: $oracle   demo: $demo   matrixdbd: $server"
if [ "$fail" -eq 0 ]; then
    echo "ALL GREEN ($pass tests + oracle)"
    exit 0
fi
echo "FAILURES ($fail):$failed"
exit "$fail"
