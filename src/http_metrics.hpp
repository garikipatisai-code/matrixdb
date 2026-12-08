#pragma once

#include <atomic>
#include <cstdint>
#include <string>

namespace matrixdb {

struct HttpMetrics {
    std::atomic<uint64_t> requests{0};
    std::atomic<uint64_t> errors{0};
    std::atomic<uint64_t> search_queries{0};
    std::atomic<uint64_t> search_latency_count{0};
    std::atomic<uint64_t> search_latency_sum_ms{0};
    std::atomic<uint64_t> cold_borrows{0};
    std::atomic<uint64_t> tables_loaded{0};

    void on_req(bool err) {
        requests.fetch_add(1, std::memory_order_relaxed);
        if (err) {
            errors.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void on_search(uint64_t ms) {
        search_queries.fetch_add(1, std::memory_order_relaxed);
        search_latency_count.fetch_add(1, std::memory_order_relaxed);
        search_latency_sum_ms.fetch_add(ms, std::memory_order_relaxed);
    }

    std::string render(uint64_t vram_used, uint64_t vram_total) const {
        auto line = [](const char* name, const char* type, const char* help,
                       uint64_t value) -> std::string {
            std::string out;
            out += "# HELP ";
            out += name;
            out += ' ';
            out += help;
            out += '\n';
            out += "# TYPE ";
            out += name;
            out += ' ';
            out += type;
            out += '\n';
            out += name;
            out += ' ';
            out += std::to_string(value);
            out += '\n';
            return out;
        };

        std::string out;
        out.reserve(1024);
        out += line("matrixdb_requests_total", "counter",
                    "Total HTTP requests handled.", requests.load(std::memory_order_relaxed));
        out += line("matrixdb_requests_errors_total", "counter",
                    "Total HTTP requests that resulted in error.", errors.load(std::memory_order_relaxed));
        out += line("matrixdb_search_queries_total", "counter",
                    "Total search queries executed.", search_queries.load(std::memory_order_relaxed));
        out += line("matrixdb_search_latency_ms_sum", "counter",
                    "Total search latency in milliseconds.", search_latency_sum_ms.load(std::memory_order_relaxed));
        out += line("matrixdb_search_latency_ms_count", "counter",
                    "Total search latency observations.", search_latency_count.load(std::memory_order_relaxed));
        out += line("matrixdb_cold_borrows_total", "counter",
                    "Total cold tier borrow operations.", cold_borrows.load(std::memory_order_relaxed));
        out += line("matrixdb_tables_loaded", "gauge",
                    "Number of tables currently loaded.", tables_loaded.load(std::memory_order_relaxed));
        out += line("matrixdb_vram_used_bytes", "gauge",
                    "VRAM bytes currently used.", vram_used);
        out += line("matrixdb_vram_total_bytes", "gauge",
                    "VRAM bytes total.", vram_total);
        return out;
    }
};

} // namespace matrixdb
