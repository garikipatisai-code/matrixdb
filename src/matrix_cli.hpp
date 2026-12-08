#pragma once
// matrixdb CLI/REPL shell — a testable line loop over streams. All logic lives here (pure over the two
// streams), so test_cli.cpp drives it with std::istringstream / std::ostringstream and matrixdb_cli.cpp is a
// thin main. Dot-commands: .load / .save / .open / .timing / .tables / .columns / .stats / .help / .quit.
// SQL router over the existing engine: scalar + grouped aggregates, cross-column WHERE, multi-aggregate,
// top-N (ORDER BY..LIMIT), HAVING, COUNT(DISTINCT), AVG, projection, and an inner equi-join — all with typed
// + string-decoded output. Lines starting with '#' are comments. No input ever throws or aborts: every engine
// status is checked, every abort-prone engine call is pre-guarded, and failures print a single "Error: ..." line.
#include "compute_mock.cpp"
#include <fstream>
#include <istream>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>
#include <map>
#include <limits>
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <chrono>

namespace matrixcli_detail {

inline std::string trim(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}
inline std::vector<std::string> split_ws(const std::string& s) {
    std::vector<std::string> t; std::istringstream is(s); std::string w;
    while (is >> w) t.push_back(w);
    return t;
}
inline std::string upper(std::string s) {
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}
inline const char* type_name(MatrixType t) {
    return t == MatrixType::I64 ? "i64" : t == MatrixType::F64 ? "f64" : "u32";
}
inline const char* tier_name(MemorySpace m) {
    return m == MemorySpace::DEVICE ? "DEVICE" : m == MemorySpace::COLD ? "COLD"
         : m == MemorySpace::UNIFIED ? "UNIFIED" : "HOST";
}
// Decode a raw column value by its numeric storage type (u32 unsigned / i64 signed / f64). NOT string-aware:
// dictionary codes (column_type U32) print as integers here; string decoding happens at the call sites that
// know the value is a code (projection, grouped key).
inline std::string decode_num(CPUMockEngine& eng, uint64_t col, uint64_t v) {
    switch (eng.column_type(col)) {
        case MatrixType::I64: return std::to_string(static_cast<int64_t>(v));
        case MatrixType::F64: { std::ostringstream o; o << matrix_bit_cast<double>(v); return o.str(); }
        default:              return std::to_string(v);
    }
}
// Decode an aggregate result: COUNT is always an integer count (never a column value), so it must not be
// reinterpreted by column type; SUM/MIN/MAX are values, decoded by the value column's storage type.
inline std::string decode_agg(CPUMockEngine& eng, const MatrixQuery& q, uint64_t v) {
    return q.agg == AGG_COUNT ? std::to_string(v) : decode_num(eng, q.value_col, v);
}
// Decode a projected value: dictionary-encoded columns -> the string; otherwise numeric.
inline std::string decode_proj(CPUMockEngine& eng, uint64_t col, uint64_t v) {
    if (eng.string_dict_size(col) > 0) return eng.string_decode(col, static_cast<uint32_t>(v));
    return decode_num(eng, col, v);
}
struct AggResult { std::string text; double order; };       // formatted value + a numeric sort/compare key
// Reduce gathered (encoded) values by an aggregate. text = type-correct display (u32 unsigned / i64 signed /
// f64); order = the same value as double for HAVING/ORDER BY. COUNT ignores type; SUM/MIN/MAX are typed. Empty -> 0.
// ponytail: `order` is lossy above 2^53 for huge i64/u64 — fine for ranking/thresholding what a CLI prints.
inline AggResult reduce_agg(CPUMockEngine& eng, uint64_t col, MatrixAggOp agg, const std::vector<uint64_t>& vals) {
    if (agg == AGG_COUNT) return { std::to_string(vals.size()), static_cast<double>(vals.size()) };
    const MatrixType ty = eng.column_type(col);
    if (ty == MatrixType::F64) {
        double acc = (agg == AGG_SUM) ? 0.0 : (agg == AGG_MIN ? std::numeric_limits<double>::max() : std::numeric_limits<double>::lowest());
        for (uint64_t v : vals) { const double d = matrix_bit_cast<double>(v);
            if (agg == AGG_SUM) acc += d; else if (agg == AGG_MIN) acc = d < acc ? d : acc; else acc = d > acc ? d : acc; }
        if (vals.empty()) acc = 0.0;
        std::ostringstream o; o << acc; return { o.str(), acc };
    }
    if (ty == MatrixType::I64) {
        int64_t acc = (agg == AGG_SUM) ? 0 : (agg == AGG_MIN ? std::numeric_limits<int64_t>::max() : std::numeric_limits<int64_t>::min());
        for (uint64_t v : vals) { const int64_t s = static_cast<int64_t>(v);
            if (agg == AGG_SUM) acc += s; else if (agg == AGG_MIN) acc = s < acc ? s : acc; else acc = s > acc ? s : acc; }
        if (vals.empty()) acc = 0;
        return { std::to_string(acc), static_cast<double>(acc) };
    }
    uint64_t acc = (agg == AGG_SUM) ? 0 : (agg == AGG_MIN ? std::numeric_limits<uint64_t>::max() : 0);   // u32
    for (uint64_t v : vals) { const uint64_t u = v & 0xffffffffULL;
        if (agg == AGG_SUM) acc += u; else if (agg == AGG_MIN) acc = u < acc ? u : acc; else acc = u > acc ? u : acc; }
    if (vals.empty()) acc = 0;
    return { std::to_string(acc), static_cast<double>(acc) };
}

// Re-align ` │ `-separated output into padded columns (the .mode table renderer). Operates on captured LIST
// output: a line with the separator is a table row (split into fields), any other line (scalar value, a
// `… (N rows)` note, an `Error:`) passes through literally. Width = max field byte-length (exact for ASCII;
// ponytail: a multi-byte field value would over-pad — not handled in v1). All but the last column padded.
inline void align_table(const std::string& text, std::ostream& out) {
    const std::string SEP = " │ ";
    std::vector<std::string> lines; { std::istringstream is(text); std::string ln; while (std::getline(is, ln)) lines.push_back(ln); }
    std::vector<std::vector<std::string>> cells(lines.size());   // empty = literal pass-through line
    std::vector<size_t> width;
    for (size_t i = 0; i < lines.size(); ++i) {
        if (lines[i].find(SEP) == std::string::npos) continue;   // scalar / note / error -> literal
        std::vector<std::string> f; size_t p = 0, q;
        while ((q = lines[i].find(SEP, p)) != std::string::npos) { f.push_back(lines[i].substr(p, q - p)); p = q + SEP.size(); }
        f.push_back(lines[i].substr(p));
        for (size_t c = 0; c < f.size(); ++c) { if (c >= width.size()) width.push_back(0); width[c] = std::max(width[c], f[c].size()); }
        cells[i] = std::move(f);
    }
    for (size_t i = 0; i < lines.size(); ++i) {
        if (cells[i].empty()) { out << lines[i] << "\n"; continue; }
        const auto& f = cells[i];
        for (size_t c = 0; c < f.size(); ++c) {
            if (c) out << SEP;
            out << f[c];
            if (c + 1 < f.size()) for (size_t pad = f[c].size(); pad < width[c]; ++pad) out << ' ';   // pad all but the last column
        }
        out << "\n";
    }
}

}  // namespace matrixcli_detail

enum class OutMode { LIST, CSV, TABLE };   // .mode — LIST = human (│), CSV = comma (pipeable), TABLE = aligned columns

// Route a non-dot line to the right executor and format the result to `out`. Never throws; a query error
// prints "Error: ..." and returns (the REPL continues).
inline void matrix_cli_run_sql(const std::string& line, std::ostream& out, CPUMockEngine& eng, OutMode mode = OutMode::LIST) {
    using namespace matrixcli_detail;
    const std::string U = upper(line);
    const std::string sep = (mode == OutMode::CSV) ? "," : " │ ";   // .mode csv -> machine-readable field separator
    // Routing, first match wins: JOIN -> COUNT(DISTINCT) -> HAVING -> AVG -> multi-aggregate -> single
    // aggregate (incl. top-N) -> projection. Every branch decodes results by type; a raw code is never printed.
    if (U.find(" JOIN ") != std::string::npos) {            // JOIN (inner or LEFT), single or composite key
        const std::vector<std::string> tk = split_ws(line);
        size_t ji = tk.size();
        for (size_t i = 0; i < tk.size(); ++i) if (upper(tk[i]) == "JOIN") { ji = i; break; }
        if (ji == tk.size() || ji < 1) { out << "Error: could not parse join\n"; return; }
        const bool leftJoin = (ji > 0 && upper(tk[ji - 1]) == "LEFT");
        const size_t selEnd = leftJoin ? (ji - 1) : ji;
        if (selEnd < 1) { out << "Error: could not parse join (missing SELECT list)\n"; return; }
        std::string sel; for (size_t i = 1; i < selEnd; ++i) { if (i > 1) sel += ' '; sel += tk[i]; }
        // parse ON: lk = rk [AND lk2 = rk2 ...] (composite key)
        size_t p = ji + 1;
        std::vector<uint64_t> lkeys, rkeys;
        if (p >= tk.size()) { out << "Error: could not parse join (missing ON)\n"; return; }
        while (true) {
            if (p + 2 >= tk.size()) { out << "Error: could not parse join (bad ON clause)\n"; return; }
            const uint64_t lk = eng.column_id(tk[p]), rk = eng.column_id(tk[p + 2]);
            if (lk == 0 || rk == 0 || tk[p + 1] != "=") { out << "Error: could not parse join (bad ON clause)\n"; return; }
            if (eng.string_dict_size(lk) > 0 || eng.string_dict_size(rk) > 0) { out << "Error: cannot join on string-dictionary keys (independent code spaces)\n"; return; }
            const MatrixType lkt = eng.column_type(lk), rkt = eng.column_type(rk);
            if (lkt != rkt || lkt == MatrixType::F64) { out << "Error: join keys must be matching u32 or i64 columns\n"; return; }
            lkeys.push_back(lk); rkeys.push_back(rk);
            p += 3;
            if (p < tk.size() && upper(tk[p]) == "AND") { ++p; continue; }
            break;
        }
        if (lkeys.empty()) { out << "Error: could not parse join (no keys)\n"; return; }

        // COUNT(*) cardinality (inner composite count)
        if (upper(sel).find("COUNT") != std::string::npos && sel.find('*') != std::string::npos) {
            // build composite right counts
            const size_t rn = eng.column_rows(rkeys[0]);
            std::vector<std::vector<uint64_t>> rkvals(rkeys.size());
            std::vector<uint64_t> allR; allR.reserve(rn); for (size_t i = 0; i < rn; ++i) allR.push_back(i);
            for (size_t k = 0; k < rkeys.size(); ++k) rkvals[k] = eng.gather(rkeys[k], allR);
            std::map<std::vector<uint64_t>, uint64_t> build;
            for (size_t j = 0; j < rn; ++j) {
                std::vector<uint64_t> key; key.reserve(rkeys.size());
                for (size_t k = 0; k < rkeys.size(); ++k) key.push_back(rkvals[k][j]);
                ++build[key];
            }
            const size_t ln = eng.column_rows(lkeys[0]);
            std::vector<std::vector<uint64_t>> lkvals(lkeys.size());
            std::vector<uint64_t> allL; allL.reserve(ln); for (size_t i = 0; i < ln; ++i) allL.push_back(i);
            for (size_t k = 0; k < lkeys.size(); ++k) lkvals[k] = eng.gather(lkeys[k], allL);
            uint64_t pairs = 0;
            for (size_t i = 0; i < ln; ++i) {
                std::vector<uint64_t> key; key.reserve(lkeys.size());
                for (size_t k = 0; k < lkeys.size(); ++k) key.push_back(lkvals[k][i]);
                auto it = build.find(key); if (it != build.end()) pairs += it->second;
            }
            out << pairs << "\n"; return;
        }

        const size_t lp = sel.find('(');
        if (lp != std::string::npos) {                      // aggregate over the join
            const size_t rp = sel.find(')');
            if (rp == std::string::npos || rp < lp) { out << "Error: could not parse join aggregate (SELECT AGG(col) JOIN ...)\n"; return; }
            const std::string aggname = upper(trim(sel.substr(0, lp)));
            MatrixAggOp agg;
            if      (aggname == "COUNT") agg = AGG_COUNT;  else if (aggname == "SUM") agg = AGG_SUM;
            else if (aggname == "MIN")   agg = AGG_MIN;    else if (aggname == "MAX") agg = AGG_MAX;
            else { out << "Error: join aggregate supports COUNT/SUM/MIN/MAX (not " << aggname << ")\n"; return; }
            const uint64_t lcol = eng.column_id(trim(sel.substr(lp + 1, rp - lp - 1)));
            if (lcol == 0) { out << "Error: unknown aggregate column in join\n"; return; }
            // tail parse
            uint64_t gcol = 0;
            enum { POST_NONE, POST_HAVING, POST_TOPN } post = POST_NONE;
            std::string hop; double hthr = 0; size_t topn = 0; bool desc = true;
            if (p < tk.size()) {
                if (upper(tk[p]) != "GROUP" || p + 2 >= tk.size() || upper(tk[p+1]) != "BY") { out << "Error: could not parse join GROUP BY (... GROUP BY rcol)\n"; return; }
                gcol = eng.column_id(tk[p+2]);
                if (gcol == 0) { out << "Error: unknown GROUP BY column in join\n"; return; }
                p += 3;
                if (p < tk.size()) {
                    if (upper(tk[p]) == "HAVING") {
                        // HAVING agg cmp value
                        if (p + 3 >= tk.size()) { out << "Error: could not parse join HAVING\n"; return; }
                        hop = tk[p+2]; hthr = std::strtod(tk[p+3].c_str(), nullptr); post = POST_HAVING;
                        if (hop != ">" && hop != ">=" && hop != "<" && hop != "<=" && hop != "=" && hop != "!=") { out << "Error: bad HAVING comparison (use > >= < <= = !=)\n"; return; }
                        p += 4;
                    } else if (upper(tk[p]) == "ORDER") {
                        if (p + 4 >= tk.size() || upper(tk[p+1]) != "BY" || upper(tk[p+3]) != "LIMIT") {
                            // allow optional ASC/DESC before LIMIT
                        }
                        // parse: ORDER BY <agg> [ASC|DESC] LIMIT n
                        ++p; // ORDER
                        if (p >= tk.size() || upper(tk[p]) != "BY") { out << "Error: could not parse join ORDER BY\n"; return; }
                        ++p; // BY
                        if (p >= tk.size()) { out << "Error: could not parse join ORDER BY\n"; return; }
                        ++p; // agg token
                        if (p < tk.size() && (upper(tk[p]) == "ASC" || upper(tk[p]) == "DESC")) { desc = (upper(tk[p]) == "DESC"); ++p; }
                        if (p >= tk.size() || upper(tk[p]) != "LIMIT") { out << "Error: could not parse join ORDER BY LIMIT\n"; return; }
                        ++p;
                        if (p >= tk.size()) { out << "Error: could not parse join LIMIT\n"; return; }
                        topn = static_cast<size_t>(std::strtoull(tk[p].c_str(), nullptr, 10)); post = POST_TOPN;
                        ++p;
                    } else {
                        out << "Error: could not parse join GROUP BY clause\n"; return;
                    }
                }
                if (p != tk.size()) { out << "Error: could not parse join (trailing tokens)\n"; return; }
            }

            // build composite pairs (inner or left)
            const size_t ln = eng.column_rows(lkeys[0]);
            const size_t rn = eng.column_rows(rkeys[0]);
            std::vector<std::vector<uint64_t>> lkvals(lkeys.size()), rkvals(rkeys.size());
            std::vector<uint64_t> allL, allR;
            allL.reserve(ln); for (size_t i = 0; i < ln; ++i) allL.push_back(i);
            allR.reserve(rn); for (size_t i = 0; i < rn; ++i) allR.push_back(i);
            for (size_t k = 0; k < lkeys.size(); ++k) lkvals[k] = eng.gather(lkeys[k], allL);
            for (size_t k = 0; k < rkeys.size(); ++k) rkvals[k] = eng.gather(rkeys[k], allR);
            std::map<std::vector<uint64_t>, std::vector<size_t>> rightMap;
            for (size_t j = 0; j < rn; ++j) {
                std::vector<uint64_t> key; key.reserve(rkeys.size());
                for (size_t k = 0; k < rkeys.size(); ++k) key.push_back(rkvals[k][j]);
                rightMap[key].push_back(j);
            }
            struct Pair { size_t l, r; bool hasR; };
            std::vector<Pair> pairs;
            for (size_t i = 0; i < ln; ++i) {
                std::vector<uint64_t> key; key.reserve(lkeys.size());
                for (size_t k = 0; k < lkeys.size(); ++k) key.push_back(lkvals[k][i]);
                auto it = rightMap.find(key);
                if (it != rightMap.end()) for (size_t r : it->second) pairs.push_back({i, r, true});
                else if (leftJoin) pairs.push_back({i, 0, false});
            }

            // gather measure column full values
            std::vector<uint64_t> leftMeas = eng.gather(lcol, allL);
            std::vector<uint64_t> rightGroupVals;
            if (gcol != 0) {
                // gather gcol for all right rows (only valid for matched)
                rightGroupVals = eng.gather(gcol, allR);
            }

            std::vector<uint64_t> lv; lv.reserve(pairs.size());
            std::vector<uint64_t> gv; if (gcol != 0) gv.reserve(pairs.size());
            for (const auto& prp : pairs) {
                lv.push_back(leftMeas[prp.l]);
                if (gcol != 0) {
                    if (prp.hasR) gv.push_back(rightGroupVals[prp.r]);
                    else gv.push_back(0);   // unmatched left -> group key 0 (NULL/0 right; documented choice)
                }
            }
            if (gcol == 0) { out << reduce_agg(eng, lcol, agg, lv).text << "\n"; return; }
            std::map<uint64_t, std::vector<uint64_t>> buckets;
            for (size_t i = 0; i < lv.size(); ++i) buckets[gv[i]].push_back(lv[i]);
            struct GRow { std::string label, text; double order; };
            std::vector<GRow> grows;
            for (const auto& kv : buckets) {
                const std::string label = eng.string_dict_size(gcol) > 0 ? eng.string_decode(gcol, static_cast<uint32_t>(kv.first)) : std::to_string(kv.first);
                const AggResult ar = reduce_agg(eng, lcol, agg, kv.second);
                grows.push_back({ label, ar.text, ar.order });
            }
            if (post == POST_HAVING) {
                std::vector<GRow> kept;
                for (const auto& r : grows) {
                    const double x = r.order; bool ok = false;
                    if      (hop == ">")  ok = x >  hthr; else if (hop == ">=") ok = x >= hthr;
                    else if (hop == "<")  ok = x <  hthr; else if (hop == "<=") ok = x <= hthr;
                    else if (hop == "=")  ok = x == hthr; else                  ok = x != hthr;
                    if (ok) kept.push_back(r);
                }
                grows.swap(kept);
            } else if (post == POST_TOPN) {
                std::stable_sort(grows.begin(), grows.end(), [desc](const GRow& a, const GRow& b){ return desc ? a.order > b.order : a.order < b.order; });
                if (grows.size() > topn) grows.resize(topn);
            }
            for (const auto& r : grows) out << r.label << sep << r.text << "\n";
            return;
        }

        // projection: SELECT lcol, rcol [LEFT JOIN ...] [LIMIT n]
        uint64_t limit = 0;
        if (p < tk.size()) {
            if (upper(tk[p]) != "LIMIT" || p + 1 >= tk.size()) { out << "Error: could not parse join (trailing tokens)\n"; return; }
            limit = std::strtoull(tk[p+1].c_str(), nullptr, 10); p += 2;
            if (p != tk.size()) { out << "Error: could not parse join (trailing tokens)\n"; return; }
        }
        const size_t comma = sel.find(',');
        if (comma == std::string::npos) { out << "Error: join projection needs two columns: SELECT lcol, rcol JOIN ...\n"; return; }
        const uint64_t lcol = eng.column_id(trim(sel.substr(0, comma))), rcol = eng.column_id(trim(sel.substr(comma + 1)));
        if (lcol == 0 || rcol == 0) { out << "Error: unknown projected column in join\n"; return; }

        // composite pairs (inner or left)
        const size_t ln = eng.column_rows(lkeys[0]);
        const size_t rn = eng.column_rows(rkeys[0]);
        std::vector<std::vector<uint64_t>> lkvals(lkeys.size()), rkvals(rkeys.size());
        std::vector<uint64_t> allL, allR;
        allL.reserve(ln); for (size_t i = 0; i < ln; ++i) allL.push_back(i);
        allR.reserve(rn); for (size_t i = 0; i < rn; ++i) allR.push_back(i);
        for (size_t k = 0; k < lkeys.size(); ++k) lkvals[k] = eng.gather(lkeys[k], allL);
        for (size_t k = 0; k < rkeys.size(); ++k) rkvals[k] = eng.gather(rkeys[k], allR);
        std::map<std::vector<uint64_t>, std::vector<size_t>> rightMap;
        for (size_t j = 0; j < rn; ++j) {
            std::vector<uint64_t> key; key.reserve(rkeys.size());
            for (size_t k = 0; k < rkeys.size(); ++k) key.push_back(rkvals[k][j]);
            rightMap[key].push_back(j);
        }
        struct Pair { size_t l, r; bool hasR; };
        std::vector<Pair> pairs;
        for (size_t i = 0; i < ln; ++i) {
            std::vector<uint64_t> key; key.reserve(lkeys.size());
            for (size_t k = 0; k < lkeys.size(); ++k) key.push_back(lkvals[k][i]);
            auto it = rightMap.find(key);
            if (it != rightMap.end()) for (size_t r : it->second) pairs.push_back({i, r, true});
            else if (leftJoin) pairs.push_back({i, 0, false});
        }

        std::vector<uint64_t> leftVals = eng.gather(lcol, allL);
        std::vector<uint64_t> rightVals;
        bool rightIsDict = eng.string_dict_size(rcol) > 0;
        if (!leftJoin || pairs.size() == pairs.size()) rightVals = eng.gather(rcol, allR);

        const size_t cap = limit ? static_cast<size_t>(limit) : 100;
        size_t shown = 0;
        for (const auto& prp : pairs) {
            if (shown >= cap) break;
            const uint64_t lv = leftVals[prp.l];
            std::string rvstr;
            if (!prp.hasR) {
                // unmatched right: NULL/0 choice -> 0 (numeric) / empty (string dict)
                if (rightIsDict) rvstr = "";
                else rvstr = decode_num(eng, rcol, 0);
            } else {
                rvstr = decode_proj(eng, rcol, rightVals[prp.r]);
            }
            out << decode_proj(eng, lcol, lv) << sep << rvstr << "\n";
            ++shown;
        }
        if (pairs.size() > cap && mode == OutMode::LIST) out << "… (" << pairs.size() << " matches, showing " << cap << ")\n";
        return;
    }
    if (U.find("DISTINCT") != std::string::npos) {
        uint64_t n = 0;
        if (eng.distinct_query(line, n)) out << n << "\n";
        else out << "Error: could not run COUNT(DISTINCT) query\n";
        return;
    }
    if (U.find("HAVING") != std::string::npos) {            // SELECT agg(x) GROUP BY k HAVING agg <cmp> v
        MatrixQuery q{};
        if (eng.parse_query(line.substr(0, U.find("HAVING")), q) != MatrixQueryStatus::OK) {
            out << "Error: could not parse HAVING query\n"; return;
        }
        for (const auto& gv : eng.having_query(line)) {     // (group, value) pairs that pass the HAVING test
            const std::string label = eng.string_dict_size(q.key_col) > 0
                ? eng.string_decode(q.key_col, static_cast<uint32_t>(gv.first)) : std::to_string(gv.first);
            out << label << sep << decode_agg(eng, q, gv.second) << "\n";
        }
        return;
    }
    if (U.find("AVG(") != std::string::npos) {
        const std::vector<double> a = eng.avg_query(line);
        if (a.empty()) { out << "Error: could not run AVG query\n"; return; }
        if (a.size() == 1) { out << a[0] << "\n"; return; }
        for (size_t g = 0; g < a.size(); ++g) out << g << sep << a[g] << "\n";   // grouped: numeric group id (string-key decode deferred)
        return;
    }
    // multi-aggregate: SELECT a, b, c [tail] -> N single-aggregate queries sharing the tail. Run each (keeping
    // its parsed query for type-correct decoding + its label) and lay out scalar (one labeled row) or grouped
    // (key │ a │ b │ ... per group). AVG is unsupported in the list (parser-side, like query_multi) -> Error.
    if (U.rfind("SELECT", 0) == 0 && line.find('(') != std::string::npos && line.find(',') != std::string::npos) {
        const size_t listStart = 6;   // line is trimmed and starts with SELECT, so the agg list begins at index 6
        size_t cut = std::string::npos;
        for (const char* kw : {" WHERE", " GROUP", " ORDER"}) { const size_t p = U.find(kw); if (p != std::string::npos) cut = std::min(cut, p); }
        const std::string list = cut == std::string::npos ? line.substr(listStart) : line.substr(listStart, cut - listStart);
        const std::string tail = cut == std::string::npos ? std::string{} : line.substr(cut);
        std::vector<MatrixQuery> qs; std::vector<std::vector<uint64_t>> rs; std::vector<std::string> labels;
        for (size_t i = 0; i <= list.size();) {
            const size_t j = list.find(',', i);
            std::string term = trim(list.substr(i, (j == std::string::npos ? list.size() : j) - i));
            if (!term.empty()) {
                MatrixQuery q{}; std::vector<uint64_t> r;
                if (eng.parse_query("SELECT " + term + tail, q) != MatrixQueryStatus::OK ||
                    eng.execute_query(q, r) != MatrixQueryStatus::OK) { out << "Error: could not run multi-aggregate query\n"; return; }
                qs.push_back(q); rs.push_back(std::move(r)); labels.push_back(term);
            }
            if (j == std::string::npos) break;
            i = j + 1;
        }
        if (qs.empty()) { out << "Error: empty SELECT list\n"; return; }
        if (!qs[0].grouped) {                               // one labeled row of scalar aggregates
            for (size_t c = 0; c < labels.size(); ++c) out << (c ? sep : "") << labels[c];
            out << "\n";
            for (size_t c = 0; c < rs.size(); ++c) out << (c ? sep : "") << decode_agg(eng, qs[c], rs[c].empty() ? 0 : rs[c][0]);
            out << "\n";
            return;
        }
        const uint64_t key = qs[0].key_col;                 // grouped: key │ agg0 │ agg1 │ ... per group
        out << "key";
        for (const std::string& l : labels) out << sep << l;
        out << "\n";
        for (size_t g = 0; g < rs[0].size(); ++g) {
            out << (eng.string_dict_size(key) > 0 ? eng.string_decode(key, static_cast<uint32_t>(g)) : std::to_string(g));
            for (size_t c = 0; c < rs.size(); ++c) out << sep << decode_agg(eng, qs[c], rs[c][g]);
            out << "\n";
        }
        return;
    }
    if (line.find('(') != std::string::npos) {
        // support ORDER BY ... ASC|DESC LIMIT by stripping the ORDER BY clause for parsing, then sorting here
        const std::string UU = upper(line);
        size_t cutPos = line.size();
        size_t orderPos = UU.find(" ORDER ");
        size_t limitPos = UU.find(" LIMIT ");
        if (orderPos != std::string::npos) cutPos = std::min(cutPos, orderPos);
        if (limitPos != std::string::npos) cutPos = std::min(cutPos, limitPos);
        std::string baseLine = trim(line.substr(0, cutPos));
        // parse dir + limit from original
        bool hasOrder = (orderPos != std::string::npos);
        bool desc = true;
        size_t limitN = 0;
        bool hasLimit = (limitPos != std::string::npos);
        if (hasLimit) {
            // find token after LIMIT
            std::istringstream iss(line.substr(limitPos));
            std::vector<std::string> toks; std::string w;
            while (iss >> w) toks.push_back(w);
            if (toks.size() >= 2) { limitN = static_cast<size_t>(std::strtoull(toks[1].c_str(), nullptr, 10)); }
        }
        if (hasOrder) {
            std::istringstream iss(line.substr(orderPos));
            std::vector<std::string> toks; std::string w;
            while (iss >> w) toks.push_back(w);
            // ORDER BY <agg> [ASC|DESC] LIMIT ...
            for (size_t i = 0; i < toks.size(); ++i) {
                if (upper(toks[i]) == "ASC") desc = false;
                if (upper(toks[i]) == "DESC") desc = true;
            }
        }
        MatrixQuery q{};
        if (eng.parse_query(baseLine, q) != MatrixQueryStatus::OK) {
            out << "Error: could not parse query\n"; return;
        }
        std::vector<uint64_t> o;
        if (eng.execute_query(q, o) != MatrixQueryStatus::OK) { out << "Error: query rejected\n"; return; }
        if (q.grouped && (hasOrder || hasLimit || q.limit > 0)) {
            size_t lim = hasLimit ? limitN : (q.limit > 0 ? (size_t)q.limit : 0);
            // build sort keys
            std::vector<size_t> idx(o.size());
            for (size_t i = 0; i < o.size(); ++i) idx[i] = i;
            auto valOf = [&](uint64_t raw) -> double {
                if (q.agg == AGG_COUNT) return static_cast<double>(raw);
                const MatrixType ty = eng.column_type(q.value_col);
                if (ty == MatrixType::F64) return matrix_bit_cast<double>(raw);
                if (ty == MatrixType::I64) return static_cast<double>(static_cast<int64_t>(raw));
                return static_cast<double>(raw & 0xffffffffULL);
            };
            std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b){
                double va = valOf(o[a]), vb = valOf(o[b]);
                if (va != vb) return desc ? va > vb : va < vb;
                return a < b; // stable tie-break by group code
            });
            if (lim > 0 && idx.size() > lim) idx.resize(lim);
            for (size_t g : idx) {
                const std::string label = eng.string_dict_size(q.key_col) > 0
                    ? eng.string_decode(q.key_col, static_cast<uint32_t>(g)) : std::to_string(g);
                out << label << sep << decode_agg(eng, q, o[g]) << "\n";
            }
            return;
        }
        if (!q.grouped) { out << (o.empty() ? "" : decode_agg(eng, q, o[0])) << "\n"; return; }
        for (uint32_t g = 0; g < o.size(); ++g) {
            const std::string label = eng.string_dict_size(q.key_col) > 0 ? eng.string_decode(q.key_col, g) : std::to_string(g);
            out << label << sep << decode_agg(eng, q, o[g]) << "\n";
        }
        return;
    }
    // projection: SELECT <col> [WHERE ...] [ORDER BY col [ASC|DESC]] [LIMIT n]
    const std::vector<std::string> tk = split_ws(line);
    const uint64_t pcol = tk.size() >= 2 ? eng.column_id(tk[1]) : 0;
    if (pcol == 0) { out << "Error: could not run query (unknown column?)\n"; return; }
    // Parse optional ORDER BY / LIMIT in CLI (row-mask-first: engine applies WHERE).
    bool hasOrder = false, descOrder = false; uint64_t projLimit = 0; std::string baseLine = line;
    {
        const std::string U2 = upper(line);
        const size_t ob = U2.find(" ORDER BY ");
        if (ob != std::string::npos) {
            hasOrder = true;
            // parse: ORDER BY <col> [ASC|DESC] [LIMIT n]
            std::string tail = line.substr(ob + 10); // after " ORDER BY "
            std::vector<std::string> ot = split_ws(tail);
            size_t pi = 0;
            if (pi < ot.size()) { ++pi; } // skip col name (we sort by projected col value)
            if (pi < ot.size() && (upper(ot[pi]) == "ASC" || upper(ot[pi]) == "DESC")) { descOrder = (upper(ot[pi]) == "DESC"); ++pi; }
            if (pi < ot.size() && upper(ot[pi]) == "LIMIT") { ++pi; if (pi < ot.size()) projLimit = std::strtoull(ot[pi].c_str(), nullptr, 10); }
            baseLine = line.substr(0, ob);
            // preserve LIMIT if it appeared before ORDER BY (non-standard but be lenient) - not expected
            const std::string Ubase = upper(baseLine);
            const size_t limInBase = Ubase.find(" LIMIT ");
            if (limInBase != std::string::npos) {
                // LIMIT before ORDER BY: extract it
                std::vector<std::string> lt = split_ws(baseLine.substr(limInBase + 7));
                if (!lt.empty() && projLimit == 0) projLimit = std::strtoull(lt[0].c_str(), nullptr, 10);
                baseLine = baseLine.substr(0, limInBase);
            }
        } else {
            // no ORDER BY; check for LIMIT only (engine handles it, but we also handle for consistency)
            const size_t lp2 = U2.find(" LIMIT ");
            if (lp2 != std::string::npos) {
                std::vector<std::string> lt = split_ws(line.substr(lp2 + 7));
                if (!lt.empty()) projLimit = std::strtoull(lt[0].c_str(), nullptr, 10);
                // keep baseLine as-is; engine will also apply LIMIT but we cap below
            }
        }
    }
    const std::vector<uint64_t> o = eng.project_query(hasOrder ? baseLine : line);
    std::vector<uint64_t> rows = o;
    if (hasOrder) {
        std::stable_sort(rows.begin(), rows.end(), [&](uint64_t a, uint64_t b){
            const MatrixType ty = eng.column_type(pcol);
            if (ty == MatrixType::F64) { double da = matrix_bit_cast<double>(a), db = matrix_bit_cast<double>(b); return descOrder ? da > db : da < db; }
            if (ty == MatrixType::I64) { int64_t ia = static_cast<int64_t>(a), ib = static_cast<int64_t>(b); return descOrder ? ia > ib : ia < ib; }
            uint64_t ua = a & 0xffffffffULL, ub = b & 0xffffffffULL; return descOrder ? ua > ub : ua < ub;
        });
    }
    const size_t cap = projLimit ? static_cast<size_t>(projLimit) : 100;
    for (size_t i = 0; i < rows.size() && i < cap; ++i) out << decode_proj(eng, pcol, rows[i]) << "\n";
    if (mode == OutMode::LIST && rows.size() > cap) out << "… (" << rows.size() << " rows, showing " << cap << ")\n";
}

// The REPL: read lines from `in`, write results to `out`. CLI-local column-id counter starts at 1 (id 0 is
// reserved). Returns 0 on clean exit (EOF or .quit).
inline int matrix_repl(std::istream& in, std::ostream& out, CPUMockEngine& eng) {
    using namespace matrixcli_detail;
    uint64_t next_id = 1;
    bool timing = false;                                    // .timing on -> print per-query wall-time
    OutMode mode = OutMode::LIST;                           // .mode list|csv -> output field separator
    std::string raw;
    while (std::getline(in, raw)) {
        const std::string line = trim(raw);
        if (line.empty() || line[0] == '#') continue;       // blank or # comment (lets scripts self-document)
        if (line[0] != '.') {
            const auto t0 = std::chrono::steady_clock::now();
            if (mode == OutMode::TABLE) { std::ostringstream buf; matrix_cli_run_sql(line, buf, eng, OutMode::LIST); align_table(buf.str(), out); }
            else matrix_cli_run_sql(line, out, eng, mode);
            if (timing) { const auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count(); out << "(" << us << " µs)\n"; }
            continue;
        }

        const std::vector<std::string> tk = split_ws(line);
        const std::string& cmd = tk[0];
        if (cmd == ".quit" || cmd == ".exit") break;
        else if (cmd == ".help") {
            out << "commands: .load <csv> <name> <u32|i64|f64|str> [colN] [header|noheader] | "
                   ".save <file> | .open <file> | .timing on|off | .mode list|csv|table | .tables | .columns | .stats | .help | .quit\n"
                   "queries:  SELECT COUNT|SUM|MIN|MAX|AVG(col) [WHERE col <op> v] [GROUP BY key] "
                   "[HAVING agg <op> v | ORDER BY agg DESC LIMIT n]\n"
                   "          SELECT agg(a), agg(b) [...]  |  SELECT COUNT(DISTINCT col)  |  "
                   "SELECT col [WHERE col <op> v] [LIMIT n]\n"
                   "joins:    SELECT lcol, rcol JOIN lkey = rkey [LIMIT n]  |  SELECT COUNT(*) JOIN lkey = rkey\n"
                   "          SELECT agg(lcol) JOIN lkey = rkey [GROUP BY rcol [HAVING agg <op> v | ORDER BY agg DESC LIMIT n]]\n";
        }
        else if (cmd == ".tables") {
            for (const std::string& t : eng.tables()) out << t << "\n";
        }
        else if (cmd == ".columns") {
            out << "id\tname\ttype\trows\ttier\n";
            for (const ColumnInfo& c : eng.catalog_columns()) {
                const char* ty = eng.string_dict_size(c.id) > 0 ? "str" : type_name(c.type);   // dict columns store u32 codes but are strings to the user
                out << c.id << "\t" << c.name << "\t" << ty << "\t" << c.rows << "\t" << tier_name(c.tier) << "\n";
            }
        }
        else if (cmd == ".stats") {
            const EngineStats st = eng.stats();
            out << "columns=" << st.catalog_columns
                << " host_mb=" << st.host_resident_bytes / (1024 * 1024)
                << " cold_mb=" << st.cold_resident_bytes / (1024 * 1024)
                << " cold_borrows=" << st.cold_borrows << " rebalances=" << st.rebalances
                << " migrations=" << st.migrations << " queries=" << st.query_count
                << " p50_ns=" << eng.query_latency_percentile_ns(0.50)
                << " p99_ns=" << eng.query_latency_percentile_ns(0.99) << "\n";
        }
        else if (cmd == ".load") {
            // .load <path> <name> <u32|i64|f64|str> [colN] [header|noheader]   (defaults: col0, header)
            if (tk.size() < 4) { out << "Error: usage: .load <csv> <name> <u32|i64|f64|str> [colN] [header|noheader]\n"; continue; }
            const std::string& path = tk[1]; const std::string& name = tk[2]; const std::string& type = tk[3];
            size_t col = 0; bool header = true;
            for (size_t i = 4; i < tk.size(); ++i) {
                if (tk[i] == "noheader") header = false;
                else if (tk[i] == "header") header = true;
                else if (tk[i].rfind("col", 0) == 0) { const std::string d = tk[i].substr(3); std::from_chars(d.data(), d.data() + d.size(), col); }   // non-throwing; bad/empty/overflow -> col unchanged (0)
            }
            const uint64_t id = next_id;
            bool ok = false;
            if      (type == "u32") ok = eng.load_column_from_csv(id, path, col, header);
            else if (type == "i64") ok = eng.load_column_from_csv_i64(id, path, col, header);
            else if (type == "f64") ok = eng.load_column_from_csv_f64(id, path, col, header);
            else if (type == "str") ok = eng.load_string_column_from_csv(id, path, col, header);
            else { out << "Error: unknown type '" << type << "' (use u32|i64|f64|str)\n"; continue; }
            if (!ok) { out << "Error: could not load " << path << " (col " << col << ")\n"; continue; }
            eng.name_column(id, name);
            ++next_id;
            out << "loaded " << eng.column_rows(id) << " rows into \"" << name << "\" (" << type << ", col " << col << ")\n";
        }
        else if (cmd == ".save") {
            // atomic catalog snapshot (columns + names + string dictionaries); fail-soft (no abort).
            if (tk.size() < 2) { out << "Error: usage: .save <file>\n"; continue; }
            if (!eng.save_catalog(tk[1])) { out << "Error: could not save catalog to " << tk[1] << "\n"; continue; }
            out << "saved catalog to " << tk[1] << "\n";
        }
        else if (cmd == ".open") {
            if (tk.size() < 2) { out << "Error: usage: .open <file>\n"; continue; }
            if (!eng.catalog_columns().empty()) { out << "Error: .open needs a fresh session (existing columns would collide) — start a new matrixdb\n"; continue; }
            if (!std::ifstream(tk[1]).good()) { out << "Error: cannot open " << tk[1] << "\n"; continue; }
            if (!eng.load_catalog(tk[1])) { out << "Error: not a valid/compatible matrixdb snapshot: " << tk[1] << "\n"; continue; }
            for (const ColumnInfo& c : eng.catalog_columns()) if (c.id >= next_id) next_id = c.id + 1;  // don't collide with restored ids
            out << "opened " << tk[1] << " (" << eng.catalog_columns().size() << " columns)\n";
        }
        else if (cmd == ".timing") {
            timing = !(tk.size() >= 2 && tk[1] == "off");   // ".timing"/".timing on" -> on; ".timing off" -> off
            out << "timing " << (timing ? "on" : "off") << "\n";
        }
        else if (cmd == ".mode") {
            if      (tk.size() >= 2 && tk[1] == "csv")   mode = OutMode::CSV;
            else if (tk.size() >= 2 && tk[1] == "table") mode = OutMode::TABLE;
            else if (tk.size() >= 2 && tk[1] == "list")  mode = OutMode::LIST;
            else { out << "Error: usage: .mode list|csv|table\n"; continue; }
            out << "mode " << (mode == OutMode::CSV ? "csv" : mode == OutMode::TABLE ? "table" : "list") << "\n";
        }
        else out << "Error: unknown command '" << cmd << "' (try .help)\n";
    }
    return 0;
}
