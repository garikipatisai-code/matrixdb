#pragma once
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace mdb {

enum class Role { Reader, Writer, Admin };
enum class Auth { OK, UNAUTHORIZED, FORBIDDEN };

struct Ace {
  std::string key; // memory-only; never logged
  Role role = Role::Reader;
  bool all_tables = false;
  std::vector<std::string> tables;
};

struct Rbac {
  std::vector<Ace> aces;
  bool enabled = false;

  static bool ct_eq(const std::string& a, const std::string& b) { // CT_STYLE=maxlen
    size_t n = a.size() > b.size() ? a.size() : b.size();
    unsigned char acc = (a.size() == b.size()) ? 0 : 1;
    for (size_t i = 0; i < n; ++i) {
      unsigned char ca = i < a.size() ? static_cast<unsigned char>(a[i]) : 0;
      unsigned char cb = i < b.size() ? static_cast<unsigned char>(b[i]) : 0;
      acc |= static_cast<unsigned char>(ca ^ cb);
    }
    return acc == 0;
  }

  static std::string jstr(const std::string& s, size_t& i) {
    std::string out;
    while (i < s.size()) {
      char c = s[i++];
      if (c == '"') return out;
      if (c == '\\' && i < s.size()) { out.push_back(s[i++]); continue; }
      out.push_back(c);
    }
    return out;
  }

  static bool get_str(const std::string& obj, const std::string& field, std::string& out) {
    std::string k = "\"" + field + "\"";
    size_t p = obj.find(k); if (p == std::string::npos) return false;
    p = obj.find(':', p + k.size()); if (p == std::string::npos) return false;
    ++p; while (p < obj.size() && (obj[p]==' '||obj[p]=='\t'||obj[p]=='\n'||obj[p]=='\r')) ++p;
    if (p >= obj.size() || obj[p] != '"') return false;
    ++p; out = jstr(obj, p); return true;
  }

  static bool get_tables(const std::string& obj, std::vector<std::string>& tables, bool& all) {
    size_t p = obj.find("\"tables\""); if (p == std::string::npos) return false;
    p = obj.find('[', p); if (p == std::string::npos) return false;
    size_t e = p + 1; int d = 1;
    while (e < obj.size() && d > 0) { if (obj[e]=='[') ++d; else if (obj[e]==']') --d; if (d>0) ++e; }
    if (d != 0) return false;
    std::string arr = obj.substr(p + 1, e - (p + 1));
    for (size_t i = 0; i < arr.size();) {
      while (i < arr.size() && arr[i] != '"') ++i;
      if (i >= arr.size()) break;
      ++i; std::string v = jstr(arr, i);
      if (v == "*") all = true; else tables.push_back(v);
    }
    return true;
  }

  bool load(const std::string& path, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "rbac: cannot open file"; return false; }
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t i = 0; while (i < s.size() && (s[i]==' '||s[i]=='\n'||s[i]=='\r'||s[i]=='\t')) ++i;
    if (i >= s.size() || s[i] != '[') { err = "rbac: expected JSON array"; return false; }
    ++i; bool saw = false;
    while (i < s.size()) {
      while (i < s.size() && (s[i]==' '||s[i]=='\n'||s[i]=='\r'||s[i]=='\t'||s[i]==',')) ++i;
      if (i >= s.size() || s[i] == ']') break;
      if (s[i] != '{') { err = "rbac: expected object"; return false; }
      int depth = 0; size_t start = i;
      while (i < s.size()) { if (s[i]=='{') ++depth; else if (s[i]=='}') { --depth; if (depth==0){ ++i; break; } } ++i; }
      if (depth != 0) { err = "rbac: malformed object"; return false; }
      std::string obj = s.substr(start, i - start);
      Ace a; std::string role;
      if (!get_str(obj, "key", a.key) || a.key.empty()) { err = "rbac: missing key"; return false; }
      if (!get_str(obj, "role", role)) { err = "rbac: missing role"; return false; }
      if (role == "reader") a.role = Role::Reader;
      else if (role == "writer") a.role = Role::Writer;
      else if (role == "admin") a.role = Role::Admin;
      else { err = "rbac: invalid role"; return false; }
      a.all_tables = false;
      if (!get_tables(obj, a.tables, a.all_tables)) { err = "rbac: missing tables"; return false; }
      aces.push_back(std::move(a)); saw = true;
    }
    if (!saw) { err = "rbac: empty acl"; return false; }
    enabled = true; return true;
  }

  static std::string route_action(const std::string& path) {
    if (path == "/health" || path == "/ready" || path == "/metrics" || path == "/tables") return path;
    const std::string prefix = "/tables/";
    if (path.rfind(prefix, 0) == 0) {
      size_t name_start = prefix.size();
      size_t slash = path.find('/', name_start); // end of {name}
      if (slash != std::string::npos && slash + 1 < path.size()) {
        // action = last path segment after /tables/{name}/
        size_t last = path.rfind('/');
        if (last != std::string::npos && last > slash) return path.substr(last + 1);
        return path.substr(slash + 1);
      }
    }
    return path; // unknown/non-table route: treat as path itself
  }

  static bool role_allows_route(Role r, const std::string& method, const std::string& path) {
    if (r == Role::Admin) return true;
    const std::string action = route_action(path);
    auto is_reader = [&](const std::string& a) {
      return (method == "GET" && (a == "/health" || a == "/ready" || a == "/metrics" || a == "/tables")) ||
             (method == "POST" && (a == "vector_search" || a == "search_batch" || a == "search_batch_raw" || a == "aggregate"));
    };
    auto is_writer_extra = [&](const std::string& a) {
      return method == "POST" && (a == "load_raw" || a == "load_chunk" || a == "insert" ||
                                  a == "delete" || a == "drop" || a == "build_ivf" || a == "compact" ||
                                  a == "upsert" || a == "upsert_batch");
    };
    if (r == Role::Writer) return is_reader(action) || is_writer_extra(action);
    // Reader
    return is_reader(action);
  }

  Auth authorize(const std::string& method, const std::string& path,
                 const std::string& table, const std::string& api_key_header,
                 Role& role_out) const {
    if (!enabled) { role_out = Role::Admin; return Auth::OK; }
    if (path == "/health" || path == "/ready") { role_out = Role::Reader; return Auth::OK; }
    const std::string token = (api_key_header.rfind("Bearer ", 0) == 0)
                                  ? api_key_header.substr(7)
                                  : api_key_header;
    int match = -1; // constant-time scan: no early exit
    for (size_t i = 0; i < aces.size(); ++i) { if (ct_eq(aces[i].key, token)) match = static_cast<int>(i); }
    if (match < 0) return Auth::UNAUTHORIZED;
    const Ace& a = aces[static_cast<size_t>(match)];
    role_out = a.role;
    if (!role_allows_route(a.role, method, path)) return Auth::FORBIDDEN;
    if (path == "/metrics") return Auth::OK; // reader+ (any authenticated role), no table check
    if (table.empty()) return Auth::OK; // non-table route
    if (a.all_tables) return Auth::OK;
    for (const auto& t : a.tables) { if (t == table) return Auth::OK; }
    return Auth::FORBIDDEN;
  }
};

} // namespace mdb
