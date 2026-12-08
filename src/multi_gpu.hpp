#pragma once
// M24a Task2: multi-GPU coordinator primitives (CPU-side, CUDA-guarded includes).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace matrixdb {

struct MultiGpuSpec {
  std::vector<int> gpu_ids;
  // Parse comma/space-separated GPU ids, e.g. "0,1,2". Returns empty on error.
  static MultiGpuSpec parse(const std::string& spec, std::string& err) {
    MultiGpuSpec out;
    err.clear();
    if (spec.empty()) { err = "empty gpu spec"; return out; }
    std::string tok;
    auto flush = [&]() -> bool {
      if (tok.empty()) return true;
      char* end = nullptr;
      long v = std::strtol(tok.c_str(), &end, 10);
      if (!end || *end != '\0' || v < 0) {
        err = "invalid gpu id: " + tok;
        out.gpu_ids.clear();
        return false;
      }
      out.gpu_ids.push_back(static_cast<int>(v));
      tok.clear();
      return true;
    };
    for (char c : spec) {
      if (c == ',' || c == ' ' || c == '\t') { if (!flush()) return out; }
      else { tok.push_back(c); }
    }
    if (!flush()) return out;
    if (out.gpu_ids.empty()) err = "no gpu ids parsed";
    return out;
  }
};

inline std::string shard_name(const std::string& name, size_t s) {
  return "__shard_" + std::to_string(s) + "_" + name;
}

inline bool is_shard_name(const std::string& n) {
  return n.rfind("__shard_", 0) == 0;
}

struct ShardPlan {
  int S = 0;
  std::vector<size_t> base;  // starting row (global offset) per shard
  std::vector<size_t> rows;  // row count per shard
  // Range partition: rows_s = total/S, remainder distributed to first shards.
  static ShardPlan even(size_t total, int S) {
    ShardPlan p;
    p.S = S;
    if (S <= 0) return p;
    p.base.assign(static_cast<size_t>(S), 0);
    p.rows.assign(static_cast<size_t>(S), 0);
    const size_t q = total / static_cast<size_t>(S);
    const size_t r = total % static_cast<size_t>(S);
    size_t off = 0;
    for (int i = 0; i < S; ++i) {
      const size_t take = q + (static_cast<size_t>(i) < r ? 1u : 0u);
      p.base[static_cast<size_t>(i)] = off;
      p.rows[static_cast<size_t>(i)] = take;
      off += take;
    }
    return p;
  }
};

struct TopKMerge {
  // Merge per-shard top-K (GLOBAL ids already mapped). Order: score desc, row asc. out <= K.
  static void merge(const std::vector<std::vector<std::pair<float, uint32_t>>>& per_shard,
                    size_t K, std::vector<std::pair<float, uint32_t>>& out) {
    out.clear();
    if (K == 0) return;
    size_t total = 0;
    for (const auto& v : per_shard) total += v.size();
    out.reserve(total);
    for (const auto& v : per_shard) out.insert(out.end(), v.begin(), v.end());
    auto cmp = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
      if (a.first != b.first) return a.first > b.first;
      return a.second < b.second;
    };
    if (out.size() > K) {
      std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(K), out.end(), cmp);
      out.resize(K);
    } else {
      std::sort(out.begin(), out.end(), cmp);
    }
  }
};

struct GroupReduce {
  enum class Op { SUM, COUNT, MIN, MAX, AVG };
  struct Agg {
    double sum = 0.0;
    int64_t count = 0;
    double min_v = std::numeric_limits<double>::infinity();
    double max_v = -std::numeric_limits<double>::infinity();
    bool has_value = false;
  };
  // Reduce per-shard partials to global. AVG = sum/count; MIN/MAX across; SUM/COUNT across.
  static Agg reduce(Op /*op*/, const std::vector<Agg>& partials) {
    Agg g;
    for (const auto& p : partials) {
      if (!p.has_value && p.count == 0 && p.sum == 0.0) continue;
      g.sum += p.sum;
      g.count += p.count;
      if (!g.has_value) { g.min_v = p.min_v; g.max_v = p.max_v; g.has_value = true; }
      else {
        if (p.min_v < g.min_v) g.min_v = p.min_v;
        if (p.max_v > g.max_v) g.max_v = p.max_v;
      }
    }
    return g;
  }
  static double value(Op op, const Agg& g) {
    switch (op) {
      case Op::SUM: return g.sum;
      case Op::COUNT: return static_cast<double>(g.count);
      case Op::MIN: return g.min_v;
      case Op::MAX: return g.max_v;
      case Op::AVG: return g.count > 0 ? (g.sum / static_cast<double>(g.count)) : 0.0;
    }
    return 0.0;
  }
};

}  // namespace matrixdb
