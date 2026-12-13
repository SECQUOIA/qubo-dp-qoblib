// qubo_dp_unified.cpp
// Unified persistent-worker exact QUBO DP engine with budget-driven resource management:
//   - Top-level --mem-limit-mib (auto-detected from /proc/meminfo & cgroups / workers)
//     and --time-limit-s budgets, with optional explicit overrides for reproducible benchmarks
//   - Connected-component decomposition (exact) + exact zero-field hub gauge breaking
//   - Stage 2: Budget-scaled ordering (thin-level, min-degree, min-fill, RCM) without fixed nc cutoffs
//   - Stage 3a: Exact Min-Fill Variable Elimination (memory-derived table/width budget)
//   - Stage 3b: Exact Dense Frontier DP (uint64_t masks, balanced LO_BITS = w/2 split LUTs,
//     optional OpenMP parallelism, two-level disk-checkpointed traceback scaling as O(2^eff_w) RAM)
//   - Stage 4: Exact Backward WMB-MM (i128-scaled) Pruned Sparse Frontier DP (u128 fast path for
//     fw <= 126, dynamic bitset key fallback for fw > 126, memory-derived max_states & W_b)
//   - Graceful MEM_LIMIT / TIME_LIMIT status reporting with best primal and certified dual bounds

#include <algorithm>
#include <bit>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;

using i64 = int64_t;
using i128 = __int128_t;
using u128 = __uint128_t;

static constexpr i128 WMB_SCALE = 1024;
static constexpr i64 INF64 = (1LL << 60);
static constexpr i64 UNREACHABLE_DP = numeric_limits<i64>::max();
static constexpr uint64_t STAGE4_BYTES_PER_STATE = 160ULL;
static constexpr double DEFAULT_MEM_FRACTION = 0.60;
static constexpr double MAX_MEM_LIMIT_MIB = 1.0e9; // ~1 PiB, safe below 2^64 / 2^20

static string i128_to_string(i128 v) {
    if (v == 0) return "0";
    bool neg = (v < 0);
    u128 mag = neg ? ((u128)(-(v + 1)) + 1) : (u128)v;
    string s;
    while (mag > 0) {
        s.push_back(char('0' + (int)(mag % 10)));
        mag /= 10;
    }
    if (neg) s.push_back('-');
    reverse(s.begin(), s.end());
    return s;
}

// Conservative downward-rounded binary64 addition for certified minimization lower bounds:
// if (a + b) rounded upward (TwoSum residual err < 0), step down 1 ULP toward -infinity.
static inline double add_down_f64(double a, double b) {
    double s = a + b;
    if (!isfinite(s)) return s;
    double bv = s - a;
    double err = (a - (s - bv)) + (b - bv);
    if (err < 0.0) s = nextafter(s, -numeric_limits<double>::infinity());
    return s;
}

struct Timer {
    chrono::steady_clock::time_point t0;
    Timer() : t0(chrono::steady_clock::now()) {}
    double elapsed() const {
        return chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    }
};

// ============================================================
// System Memory Detection & Budget-Driven Limit Derivation
// ============================================================

static bool read_u64_file(const string& path, uint64_t& out) {
    ifstream f(path);
    if (!f) return false;
    string tok;
    if (!(f >> tok)) return false;
    if (tok == "max" || tok == "unlimited" || tok.empty() || tok[0] == '-') return false;
    try {
        size_t pos = 0;
        unsigned long long v = stoull(tok, &pos, 10);
        if (pos != tok.size()) return false;
        out = (uint64_t)v;
        return true;
    } catch (...) {
        return false;
    }
}

static uint64_t read_stat_key_u64(const string& path, const string& key) {
    ifstream f(path);
    if (!f) return 0ULL;
    string k;
    uint64_t v = 0ULL;
    while (f >> k >> v) {
        if (k == key) return v;
    }
    return 0ULL;
}

struct DetectedMem {
    uint64_t bytes = 512ULL << 20;
    bool measured = false;
    string source = "fallback";
};

static DetectedMem detect_available_mem_bytes_impl() {
    DetectedMem dm;
    uint64_t avail_bytes = 0ULL;
    bool have_measurement = false;
    string src = "fallback";

    auto apply_cap = [&](uint64_t cap, const string& label) {
        if (!have_measurement || cap < avail_bytes) {
            avail_bytes = cap;
            have_measurement = true;
            src = label;
        }
    };

    {
        ifstream fin("/proc/meminfo");
        string line;
        uint64_t mem_avail_kb = 0, mem_free_kb = 0;
        while (getline(fin, line)) {
            if (line.rfind("MemAvailable:", 0) == 0) {
                istringstream iss(line.substr(13));
                iss >> mem_avail_kb;
                break;
            } else if (line.rfind("MemFree:", 0) == 0) {
                istringstream iss(line.substr(8));
                iss >> mem_free_kb;
            }
        }
        uint64_t kb = (mem_avail_kb > 0) ? mem_avail_kb : mem_free_kb;
        if (kb > 0) apply_cap(kb * 1024ULL, "proc_meminfo");
    }

    // Walk ALL cgroup v2 ancestor directories from root down to process leaf
    auto apply_cgroup_v2 = [&](const string& base_dir) {
        uint64_t cg_max = 0, cg_cur = 0;
        if (read_u64_file(base_dir + "/memory.max", cg_max) && cg_max < (1ULL << 60)) {
            read_u64_file(base_dir + "/memory.current", cg_cur);
            uint64_t inactive_file = read_stat_key_u64(base_dir + "/memory.stat", "inactive_file");
            uint64_t used = (cg_cur > inactive_file) ? (cg_cur - inactive_file) : 0ULL;
            uint64_t cg_avail = (cg_max > used) ? (cg_max - used) : 0ULL;
            apply_cap(cg_avail, "cgroup_v2");
        }
    };
    apply_cgroup_v2("/sys/fs/cgroup");
    {
        ifstream cg("/proc/self/cgroup");
        string line;
        while (getline(cg, line)) {
            if (line.rfind("0::", 0) == 0) {
                string rel = line.substr(3);
                while (!rel.empty() && (rel.back() == '\r' || rel.back() == '\n')) rel.pop_back();
                if (!rel.empty() && rel != "/") {
                    string cur = "/sys/fs/cgroup";
                    size_t pos = 0;
                    while (pos < rel.size()) {
                        while (pos < rel.size() && rel[pos] == '/') ++pos;
                        if (pos >= rel.size()) break;
                        size_t nxt = rel.find('/', pos);
                        if (nxt == string::npos) nxt = rel.size();
                        cur += "/" + rel.substr(pos, nxt - pos);
                        apply_cgroup_v2(cur);
                        pos = nxt;
                    }
                }
            }
        }
    }

    // Check cgroup v1 fallback
    {
        uint64_t cg_lim = 0, cg_use = 0;
        if (read_u64_file("/sys/fs/cgroup/memory/memory.limit_in_bytes", cg_lim) && cg_lim < (1ULL << 60)) {
            read_u64_file("/sys/fs/cgroup/memory/memory.usage_in_bytes", cg_use);
            uint64_t inactive_file = read_stat_key_u64("/sys/fs/cgroup/memory/memory.stat", "total_inactive_file");
            uint64_t used = (cg_use > inactive_file) ? (cg_use - inactive_file) : 0ULL;
            uint64_t cg_avail = (cg_lim > used) ? (cg_lim - used) : 0ULL;
            apply_cap(cg_avail, "cgroup_v1");
        }
    }

    if (have_measurement) {
        dm.bytes = avail_bytes;
        dm.measured = true;
        dm.source = src;
    } else {
        dm.bytes = 512ULL << 20;
        dm.measured = false;
        dm.source = "fallback";
    }
    return dm;
}

static const DetectedMem& get_startup_mem() {
    static const DetectedMem cached = detect_available_mem_bytes_impl();
    return cached;
}

static int floor_log2_u64(uint64_t x) {
    if (x <= 1ULL) return 0;
    return 63 - __builtin_clzll(x);
}

struct CliConfig {
    double mem_limit_mib = 0.0; // <= 0 => auto-detect startup available RAM * DEFAULT_MEM_FRACTION / workers
    bool mem_explicit = false;
    double time_limit_s = 6.0;
    bool time_explicit = false;
    int workers = 1;
    int threads = 1;
    string ckpt_dir;
    // Explicit optional overrides (< 0 means derive from mem/time budget; >= 0 is explicit ceiling)
    int ve_max_w = -1;
    int dense_max_eff_w = -1;
    int pruned_max_fw = -1;
    int wmb_wb = -1;
    uint64_t max_states = 0;
    bool force_ckpt = false;     // testing/diagnostic knob to exercise disk checkpointing on small graphs
    bool force_wide_key = false; // testing/diagnostic knob to exercise WideKey on small graphs
};

struct ActiveBudgets {
    double mem_limit_mib = 256.0;
    string mem_source = "fallback";
    uint64_t mem_bytes = 256ULL << 20;
    uint64_t stage_mem_bytes = 204ULL << 20;
    double time_limit_s = 6.0;
    double ord_md_time_s = 0.6;
    double ord_mf_time_s = 0.7;
    double ord_rcm_time_s = 0.2;
    int ve_max_w = 22;
    bool ve_mem_capped = true;
    uint64_t ve_mem_bytes = 204ULL << 20;
    int dense_max_eff_w = 21;
    bool dense_mem_capped = true;
    uint64_t dense_mem_bytes = 204ULL << 20;
    int pruned_max_fw = 1000000;
    bool pruned_fw_explicit = false;
    int wmb_wb = 10;
    bool wmb_wb_explicit = false;
    uint64_t max_states = 500000;
    uint64_t stage4_mem_bytes = 204ULL << 20;
    int width_abort = 52;
    int dg_skip = 50;
};

static ActiveBudgets derive_active_budgets(
    const CliConfig& cfg,
    double prob_mem_mib,
    int stdin_ve_w,
    int stdin_pruned_fw,
    int stdin_wmb_wb,
    uint64_t stdin_max_states,
    double stdin_time_s
) {
    ActiveBudgets B;
    if (isfinite(prob_mem_mib) && prob_mem_mib > 0.0) {
        B.mem_limit_mib = min(prob_mem_mib, MAX_MEM_LIMIT_MIB);
        B.mem_source = "protocol";
    } else if (cfg.mem_explicit && isfinite(cfg.mem_limit_mib) && cfg.mem_limit_mib > 0.0) {
        B.mem_limit_mib = min(cfg.mem_limit_mib, MAX_MEM_LIMIT_MIB);
        B.mem_source = "cli";
    } else {
        const DetectedMem& dm = get_startup_mem();
        B.mem_source = dm.source;
        double avail_mib = (double)dm.bytes / (1024.0 * 1024.0);
        double per_worker_avail = avail_mib / (double)max(1, cfg.workers);
        // Never exceed detected per-worker cgroup/host RAM; honor zero remaining cgroup capacity cleanly.
        B.mem_limit_mib = min(per_worker_avail, per_worker_avail * DEFAULT_MEM_FRACTION);
        B.mem_limit_mib = min(B.mem_limit_mib, MAX_MEM_LIMIT_MIB);
    }
    B.mem_bytes = (B.mem_limit_mib > 0.0) ? (uint64_t)floor(B.mem_limit_mib * 1024.0 * 1024.0) : 0ULL;
    B.stage_mem_bytes = (B.mem_bytes / 10ULL) * 8ULL;
    B.ve_mem_bytes = B.stage_mem_bytes;
    B.dense_mem_bytes = B.stage_mem_bytes;
    B.stage4_mem_bytes = B.stage_mem_bytes;

    // Time budget: positive finite per-problem stdin time_limit_s overrides CLI default.
    if (isfinite(stdin_time_s) && stdin_time_s > 0.0) B.time_limit_s = min(stdin_time_s, 1.0e9);
    else B.time_limit_s = min(max(1e-4, cfg.time_limit_s), 1.0e9);

    // Stage 2 ordering budgets scaled from time_limit_s
    double ord_total = min(max(0.01, 0.25 * B.time_limit_s), 0.40 * B.time_limit_s);
    B.ord_md_time_s = 0.40 * ord_total;
    B.ord_mf_time_s = 0.45 * ord_total;
    B.ord_rcm_time_s = 0.15 * ord_total;

    // Stage 3a (VE): 25 bytes/entry peak (s0, s1, new_tab = 24B + 1B traceback)
    uint64_t ve_entries_cap = B.ve_mem_bytes / 25ULL;
    int ve_mem_w = (ve_entries_cap == 0ULL) ? -1 : min(34, floor_log2_u64(ve_entries_cap));
    if (cfg.ve_max_w >= 0) {
        B.ve_max_w = (ve_mem_w < 0) ? -1 : min(cfg.ve_max_w, ve_mem_w);
        B.ve_mem_capped = (ve_mem_w < 0) || (cfg.ve_max_w >= ve_mem_w);
    } else if (stdin_ve_w >= 0) {
        B.ve_max_w = (ve_mem_w < 0) ? -1 : min(stdin_ve_w, ve_mem_w);
        B.ve_mem_capped = (ve_mem_w < 0) || (stdin_ve_w >= ve_mem_w);
    } else {
        B.ve_max_w = ve_mem_w;
        B.ve_mem_capped = true;
    }

    // Stage 3b (Dense FDP): 2 tables of i64 (16B) + >=1B traceback + overhead (~24B/state)
    uint64_t dense_states_cap = B.dense_mem_bytes / 24ULL;
    int dense_mem_eff_w = (dense_states_cap == 0ULL) ? -1 : min(34, floor_log2_u64(dense_states_cap));
    if (cfg.dense_max_eff_w >= 0) {
        B.dense_max_eff_w = (dense_mem_eff_w < 0) ? -1 : min(cfg.dense_max_eff_w, dense_mem_eff_w);
        B.dense_mem_capped = (dense_mem_eff_w < 0) || (cfg.dense_max_eff_w >= dense_mem_eff_w);
    } else {
        B.dense_max_eff_w = dense_mem_eff_w;
        B.dense_mem_capped = true;
    }

    // Stage 4 (Pruned sparse FDP): derive max_states capped strictly below INT32_MAX
    constexpr uint64_t MAX_I32_STATES = (uint64_t)numeric_limits<int32_t>::max() - 1ULL;
    uint64_t mem_states_cap = min<uint64_t>(MAX_I32_STATES, B.stage4_mem_bytes / STAGE4_BYTES_PER_STATE);
    uint64_t ms_ovr = (cfg.max_states > 0) ? cfg.max_states : stdin_max_states;
    B.max_states = (ms_ovr > 0) ? min<uint64_t>({ms_ovr, mem_states_cap, MAX_I32_STATES}) : mem_states_cap;

    // Stage 4 WMB width W_b: bounded by memory (32 * 2^wb bytes per mini-bucket) and time
    uint64_t wmb_budget = B.stage4_mem_bytes / 4ULL;
    int wb_mem_hard = 2;
    for (int w = 2; w <= 20; ++w) {
        if ((32ULL << w) <= wmb_budget / 8ULL) wb_mem_hard = w;
        else break;
    }
    int wb_ovr = (cfg.wmb_wb > 0) ? cfg.wmb_wb : ((stdin_wmb_wb > 0) ? stdin_wmb_wb : 0);
    if (wb_ovr > 0) {
        B.wmb_wb = min(wb_ovr, wb_mem_hard);
        B.wmb_wb_explicit = true;
    } else {
        int wb_time_cap = (B.time_limit_s < 10.0) ? 10 : (B.time_limit_s < 60.0) ? 12 : (B.time_limit_s < 300.0) ? 14 : 16;
        B.wmb_wb = min(wb_time_cap, wb_mem_hard);
        B.wmb_wb_explicit = false;
    }

    // Stage 4 max frontier width: unbounded by default (< 0); >= 0 is explicit ceiling
    if (cfg.pruned_max_fw >= 0) {
        B.pruned_max_fw = cfg.pruned_max_fw;
        B.pruned_fw_explicit = true;
    } else if (stdin_pruned_fw >= 0) {
        B.pruned_max_fw = stdin_pruned_fw;
        B.pruned_fw_explicit = true;
    } else {
        B.pruned_max_fw = 1000000;
        B.pruned_fw_explicit = false;
    }

    // Stage 2 ordering ceilings tied to active budget-derived width limits
    int active_w_ceil = B.pruned_fw_explicit
        ? max({B.ve_max_w, B.dense_max_eff_w + 1, min(B.pruned_max_fw, 256)})
        : max({B.ve_max_w, B.dense_max_eff_w + 1, min(256, max(64, B.dense_max_eff_w * 4))});
    B.dg_skip = active_w_ceil + 2;
    B.width_abort = active_w_ceil + 4;
    return B;
}

static inline i128 div_floor_i128(i128 a, i128 b) {
    if (a >= 0) return a / b;
    return -(((-a) + b - 1) / b);
}

static inline i128 div_ceil_i128(i128 a, i128 b) {
    if (a >= 0) return (a + b - 1) / b;
    return -((-a) / b);
}

struct WideKey {
    vector<uint64_t> words;
    WideKey() = default;
    explicit WideKey(size_t nwords) : words(nwords, 0ULL) {}
    bool operator==(const WideKey& o) const { return words == o.words; }
    bool operator!=(const WideKey& o) const { return words != o.words; }
    bool operator<(const WideKey& o) const { return words < o.words; }
    inline void set_bit(int b) { words[(size_t)(b >> 6)] |= (1ULL << (b & 63)); }
    inline bool test_bit(int b) const { return (words[(size_t)(b >> 6)] >> (b & 63)) & 1ULL; }
};

struct WideKeyHash {
    size_t operator()(const WideKey& k) const noexcept {
        uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)k.words.size();
        for (uint64_t w : k.words) {
            h ^= w + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= (h >> 33);
            h *= 0xff51afd7ed558ccdULL;
            h ^= (h >> 33);
        }
        return static_cast<size_t>(h);
    }
};

// Strict numeric token parsers rejecting trailing garbage (e.g. "-1.5" in integer mode).
static bool parse_strict_i64(const string& tok, i64& out) {
    if (tok.empty()) return false;
    const char* s = tok.c_str();
    if (s[0] == ' ' || s[0] == '\t') return false;
    errno = 0;
    char* end = nullptr;
    long long v = strtoll(s, &end, 10);
    if (errno == ERANGE || end == s || *end != '\0') return false;
    out = static_cast<i64>(v);
    return true;
}

static bool parse_strict_int(const string& tok, int& out) {
    i64 v = 0;
    if (!parse_strict_i64(tok, v)) return false;
    if (v < numeric_limits<int>::min() || v > numeric_limits<int>::max()) return false;
    out = static_cast<int>(v);
    return true;
}

static bool parse_strict_u64(const string& tok, uint64_t& out) {
    if (tok.empty() || tok[0] == '-' || tok[0] == '+' || tok[0] == ' ' || tok[0] == '\t') return false;
    char* end = nullptr;
    errno = 0;
    unsigned long long v = strtoull(tok.c_str(), &end, 10);
    if (errno == ERANGE || end != tok.c_str() + tok.size()) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

static bool parse_strict_double_any(const string& tok, double& out) {
    if (tok.empty()) return false;
    const char* s = tok.c_str();
    if (s[0] == ' ' || s[0] == '\t') return false;
    errno = 0;
    char* end = nullptr;
    double v = strtod(s, &end);
    if (end == s || *end != '\0') return false;
    out = v;
    return true;
}

static bool parse_strict_finite_double(const string& tok, double& out) {
    double v = 0.0;
    if (tok.empty() || tok[0] == ' ' || tok[0] == '\t') return false;
    errno = 0;
    char* end = nullptr;
    v = strtod(tok.c_str(), &end);
    if (errno == ERANGE || end != tok.c_str() + tok.size() || !isfinite(v)) return false;
    out = v;
    return true;
}

// VE combines disjoint sets of coefficients. Every intermediate sum is
// exact if even the sum of magnitudes fits in 53 bits in the common unit.
static bool binary64_sums_exact(const vector<double>& lin,
                               const vector<tuple<int, int, double>>& edges) {
    int unit = 1024;
    auto consider = [&](double v) {
        if (v == 0) return;
        int exp;
        uint64_t mantissa = ldexp(frexp(fabs(v), &exp), 53);
        unit = min(unit, exp - 53 + countr_zero(mantissa));
    };
    for (double a : lin) consider(a);
    for (const auto& [u, v, w] : edges) consider(w);

    uint64_t remaining = 1ULL << 53;
    auto fits = [&](double v) {
        double units = ldexp(fabs(v), -unit);
        if (units > remaining) return false;
        remaining -= static_cast<uint64_t>(units);
        return true;
    };
    for (double a : lin) if (!fits(a)) return false;
    for (const auto& [u, v, w] : edges) if (!fits(w)) return false;
    return true;
}

// Shewchuk adaptive exact floating-point summation (error-free TwoSum expansion).
// Returns true iff every input and intermediate is finite and the exact mathematical sum is 0.
static bool exact_double_sum_is_zero(const vector<double>& terms) {
    vector<double> expn;
    expn.reserve(terms.size());
    for (double b : terms) {
        if (!isfinite(b)) return false;
        if (b == 0.0) continue;
        double q = b;
        size_t out = 0;
        for (size_t i = 0; i < expn.size(); ++i) {
            double a = expn[i];
            double s = q + a;
            if (!isfinite(s)) return false;
            double bv = s - q;
            double av = s - bv;
            double br = a - bv;
            double ar = q - av;
            double err = ar + br;
            if (!isfinite(bv) || !isfinite(err)) return false;
            if (err != 0.0) expn[out++] = err;
            q = s;
        }
        expn.resize(out);
        if (q != 0.0) expn.push_back(q);
    }
    return expn.empty();
}

// Exact Shewchuk/Priest expansion summation + compression for parallel edges and self-loops:
// recovers exact cancellation before rounding to binary64, sets `exact_double = false`
// whenever the exact mathematical sum is not representable as a single binary64 value,
// and sets `overflow = true` whenever any input, intermediate, or sum is non-finite.
static double exact_expand_sum(const vector<double>& terms, bool& exact_double, bool& overflow) {
    overflow = false;
    if (terms.empty()) { exact_double = true; return 0.0; }
    if (terms.size() == 1) {
        if (!isfinite(terms[0])) { exact_double = false; overflow = true; return numeric_limits<double>::quiet_NaN(); }
        exact_double = true;
        return terms[0];
    }
    vector<double> e;
    for (double x : terms) {
        if (!isfinite(x)) { exact_double = false; overflow = true; return numeric_limits<double>::quiet_NaN(); }
        if (x == 0.0) continue;
        double q = x;
        vector<double> nxt;
        nxt.reserve(e.size() + 1);
        for (double h : e) {
            double s = q + h;
            double bv = s - q;
            double err = (q - (s - bv)) + (h - bv);
            if (!isfinite(s) || !isfinite(bv) || !isfinite(err)) {
                exact_double = false;
                overflow = true;
                return numeric_limits<double>::quiet_NaN();
            }
            if (err != 0.0) nxt.push_back(err);
            q = s;
        }
        if (q != 0.0) nxt.push_back(q);
        e.swap(nxt);
    }
    if (e.empty()) { exact_double = true; return 0.0; }
    for (int pass = 0; pass < 64 && e.size() > 1; ++pass) {
        vector<double> tmp;
        tmp.reserve(e.size());
        double q = e.back();
        for (int idx = (int)e.size() - 2; idx >= 0; --idx) {
            double h = e[idx];
            double s = q + h;
            double bv = s - q;
            double err = (q - (s - bv)) + (h - bv);
            if (!isfinite(s) || !isfinite(bv) || !isfinite(err)) {
                exact_double = false;
                overflow = true;
                return numeric_limits<double>::quiet_NaN();
            }
            if (err != 0.0) { tmp.push_back(s); q = err; }
            else { q = s; }
        }
        tmp.push_back(q);
        reverse(tmp.begin(), tmp.end());
        vector<double> tmp2;
        tmp2.reserve(tmp.size());
        q = tmp[0];
        for (size_t idx = 1; idx < tmp.size(); ++idx) {
            double h = tmp[idx];
            double s = q + h;
            double bv = s - q;
            double err = (q - (s - bv)) + (h - bv);
            if (!isfinite(s) || !isfinite(bv) || !isfinite(err)) {
                exact_double = false;
                overflow = true;
                return numeric_limits<double>::quiet_NaN();
            }
            if (err != 0.0) tmp2.push_back(err);
            q = s;
        }
        if (q != 0.0) tmp2.push_back(q);
        bool unchanged = (tmp2 == e);
        e.swap(tmp2);
        if (e.empty()) { exact_double = true; return 0.0; }
        if (unchanged) break;
    }
    double res = 0.0;
    for (double h : e) {
        res += h;
        if (!isfinite(res)) { exact_double = false; overflow = true; return numeric_limits<double>::quiet_NaN(); }
    }
    exact_double = (e.size() == 1 && e[0] == res);
    return res;
}

struct U128Hash {
    size_t operator()(const u128& x) const noexcept {
        uint64_t lo = static_cast<uint64_t>(x);
        uint64_t hi = static_cast<uint64_t>(x >> 64);
        lo ^= hi + 0x9e3779b97f4a7c15ULL + (lo << 6) + (lo >> 2);
        lo ^= (lo >> 33);
        lo *= 0xff51afd7ed558ccdULL;
        lo ^= (lo >> 33);
        lo *= 0xc4ceb9fe1a85ec53ULL;
        lo ^= (lo >> 33);
        return static_cast<size_t>(lo);
    }
};

// ============================================================
// Graph Metrics & Ordering Helpers
// ============================================================

static int compute_degeneracy(int n, const vector<vector<int>>& adj) {
    vector<int> deg(n);
    int maxd = 0;
    for (int i = 0; i < n; ++i) {
        deg[i] = (int)adj[i].size();
        maxd = max(maxd, deg[i]);
    }
    vector<vector<int>> buckets(maxd + 1);
    for (int i = 0; i < n; ++i) buckets[deg[i]].push_back(i);
    vector<char> removed(n, 0);
    int dg = 0, cur = 0, rem = n;
    while (rem > 0) {
        while (cur <= maxd && buckets[cur].empty()) ++cur;
        if (cur > maxd) break;
        int v = buckets[cur].back();
        buckets[cur].pop_back();
        if (removed[v] || deg[v] != cur) continue;
        removed[v] = 1;
        --rem;
        if (cur > dg) dg = cur;
        for (int u : adj[v]) {
            if (!removed[u]) {
                --deg[u];
                buckets[deg[u]].push_back(u);
                if (deg[u] < cur) cur = deg[u];
            }
        }
    }
    return dg;
}

static int compute_frontier_width(int n, const vector<vector<int>>& adj, const vector<int>& order) {
    vector<int> pos(n);
    for (int i = 0; i < n; ++i) pos[order[i]] = i;
    vector<int> last_nbr(n, -1);
    for (int i = 0; i < n; ++i) {
        int v = order[i];
        int mx = i;
        for (int u : adj[v]) mx = max(mx, pos[u]);
        last_nbr[i] = mx;
    }
    vector<int> diff(n + 1, 0);
    for (int i = 0; i < n; ++i) {
        if (last_nbr[i] > i) {
            diff[i] += 1;
            diff[last_nbr[i]] -= 1;
        }
    }
    int cur = 0, fw = 0;
    for (int i = 0; i < n; ++i) {
        cur += diff[i];
        if (cur > fw) fw = cur;
    }
    return fw;
}

struct ElimPlan {
    int width = 0;
    uint64_t total_entries = 0;
    vector<int> order;
    bool aborted = false;
    bool hit_mem_limit = false;
};

static ElimPlan compute_elim_order(int n, const vector<vector<int>>& adj, bool use_minfill,
                                   int width_abort, double max_sec, uint64_t mem_budget_bytes) {
    Timer et;
    ElimPlan plan;
    // The heap is rebuilt after 4*n stale entries and a step inserts at most
    // n more. Include both orders, scores, marks, touched IDs and row overhead.
    using PQItem = tuple<int, int, int>;
    const uint64_t heap_cap = 5ULL * n;
    uint64_t used = heap_cap * sizeof(PQItem) +
        (uint64_t)n * (sizeof(vector<int>) + 5 * sizeof(int) + 3 * sizeof(char) + 24);
    for (const auto& row : adj) used += row.size() * sizeof(int);
    if (used > mem_budget_bytes) {
        plan.aborted = plan.hit_mem_limit = true;
        return plan;
    }
    auto grow_row = [&](vector<int>& row) {
        if (row.size() < row.capacity()) return true;
        const size_t capacity = min<size_t>(n, max<size_t>(1, 2 * row.capacity()));
        // Both buffers exist during reallocation.
        if (used + capacity * sizeof(int) > mem_budget_bytes) return false;
        used += (capacity - row.capacity()) * sizeof(int);
        row.reserve(capacity);
        return true;
    };
    plan.order.reserve(n);
    vector<vector<int>> g = adj;
    for (auto& nb : g) {
        sort(nb.begin(), nb.end());
        nb.erase(unique(nb.begin(), nb.end()), nb.end());
    }
    vector<char> alive(n, 1);
    auto abort_order = [&]() {
        plan.aborted = true;
        for (int i = 0; i < n; ++i) if (alive[i]) plan.order.push_back(i);
        return std::move(plan);
    };

    auto count_fill = [&](int v) -> int {
        const auto& nb = g[v];
        int d = (int)nb.size();
        if (d <= 1) return 0;
        int fill = 0;
        for (int i = 0; i < d; ++i) {
            int a = nb[i];
            const auto& na = g[a];
            for (int j = i + 1; j < d; ++j) {
                int b = nb[j];
                if (!binary_search(na.begin(), na.end(), b)) ++fill;
            }
        }
        return fill;
    };

    vector<int> fill_val(n, 0);
    vector<char> dirty(n, 0);
    vector<PQItem> heap;
    heap.reserve(heap_cap);
    if (!use_minfill) {
        for (int i = 0; i < n; ++i) heap.emplace_back((int)g[i].size(), i, i);
    } else {
        for (int i = 0; i < n; ++i) {
            if ((i & 63) == 0 && et.elapsed() > max_sec) return abort_order();
            fill_val[i] = ((int)g[i].size() <= width_abort + 4) ? count_fill(i) : 1000000000;
            heap.emplace_back(fill_val[i], (int)g[i].size(), i);
        }
    }
    priority_queue<PQItem, vector<PQItem>, greater<PQItem>> pq(greater<PQItem>{}, std::move(heap));

    int rem = n;
    int steps = 0;
    while (rem > 0) {
        if ((++steps & 63) == 0 && et.elapsed() > max_sec) return abort_order();
        // Bound stale priority entries even when a large neighborhood changes repeatedly.
        if (pq.size() > 4ULL * n) {
            while (!pq.empty()) pq.pop();
            for (int i = 0; i < n; ++i) if (alive[i]) {
                if (use_minfill) pq.emplace(fill_val[i], (int)g[i].size(), i);
                else pq.emplace((int)g[i].size(), i, i);
            }
        }
        int best_v = -1;
        while (!pq.empty()) {
            auto [p1, p2, v] = pq.top();
            pq.pop();
            if (!alive[v]) continue;
            if (!use_minfill) {
                if (p1 != (int)g[v].size()) continue;
                best_v = v;
                break;
            } else {
                if (p1 != fill_val[v] || p2 != (int)g[v].size()) continue;
                best_v = v;
                break;
            }
        }
        if (best_v < 0) break;

        alive[best_v] = 0;
        --rem;
        plan.order.push_back(best_v);
        int d = (int)g[best_v].size();
        if (d > plan.width) plan.width = d;
        if (d < 60) {
            uint64_t add = (1ULL << d);
            if (plan.total_entries > (1ULL << 60) - add) plan.total_entries = (1ULL << 60);
            else plan.total_entries += add;
        } else {
            plan.total_entries = (1ULL << 60);
        }
        if (plan.width > width_abort) return abort_order();

        vector<int> nb = std::move(g[best_v]);
        for (int u : nb) {
            auto& nu = g[u];
            auto it = lower_bound(nu.begin(), nu.end(), best_v);
            if (it != nu.end() && *it == best_v) nu.erase(it);
        }
        vector<char> filled(d, 0);
        for (int i = 0; i < d; ++i) {
            if ((i & 15) == 0 && et.elapsed() > max_sec) return abort_order();
            int a = nb[i];
            for (int j = i + 1; j < d; ++j) {
                int b = nb[j];
                auto& na = g[a];
                auto it = lower_bound(na.begin(), na.end(), b);
                if (it == na.end() || *it != b) {
                    auto& nb_vec = g[b];
                    auto offset = it - na.begin();
                    if (!grow_row(na) || !grow_row(nb_vec)) {
                        plan.hit_mem_limit = true;
                        return abort_order();
                    }
                    na.insert(na.begin() + offset, b);
                    auto it2 = lower_bound(nb_vec.begin(), nb_vec.end(), a);
                    nb_vec.insert(it2, a);
                    filled[i] = filled[j] = 1;
                }
            }
        }
        used -= nb.capacity() * sizeof(int);
        if (!use_minfill) {
            for (int u : nb) pq.emplace((int)g[u].size(), u, u);
        } else {
            // Each fill endpoint can gain many edges. Scan its neighbors only once,
            // and queue each affected vertex at most once before recomputing scores.
            vector<int> touched;
            auto touch = [&](int u) {
                if (!dirty[u]) { dirty[u] = 1; touched.push_back(u); }
            };
            for (int i = 0; i < d; ++i) {
                touch(nb[i]);
                if (filled[i]) for (int w : g[nb[i]]) touch(w);
            }
            int updated = 0;
            for (int u : touched) {
                if ((updated++ & 31) == 0 && et.elapsed() > max_sec) return abort_order();
                fill_val[u] = ((int)g[u].size() <= width_abort + 4) ? count_fill(u) : 1000000000;
                dirty[u] = 0;
                pq.emplace(fill_val[u], (int)g[u].size(), u);
            }
        }
    }
    return plan;
}

static bool detect_thin_levels(
    int n,
    const vector<vector<int>>& adj,
    vector<int>& out_order,
    int& out_fw,
    double time_limit_s,
    const Timer& timer
) {
    if (n <= 1) return false;
    if (timer.elapsed() > time_limit_s) return false;
    int mindeg = n + 1;
    for (int i = 0; i < n; ++i) mindeg = min(mindeg, (int)adj[i].size());
    vector<int> vmin;
    for (int i = 0; i < n; ++i) if ((int)adj[i].size() == mindeg) vmin.push_back(i);
    if (vmin.empty()) return false;

    auto bfs_dist = [&](const vector<int>& src) -> vector<int> {
        vector<int> dist(n, -1);
        queue<int> q;
        for (int s : src) { dist[s] = 0; q.push(s); }
        while (!q.empty()) {
            int u = q.front(); q.pop();
            for (int v : adj[u]) {
                if (dist[v] == -1) { dist[v] = dist[u] + 1; q.push(v); }
            }
        }
        return dist;
    };

    int d = vmin[0];
    vector<int> dd = bfs_dist({d});
    if (timer.elapsed() > time_limit_s) return false;
    int e = d, best_de = -1;
    for (int v : vmin) {
        if (dd[v] > best_de) { best_de = dd[v]; e = v; }
    }
    vector<int> de = bfs_dist({e});
    if (timer.elapsed() > time_limit_s) return false;
    vector<int> S;
    for (int v : vmin) if (dd[v] < de[v]) S.push_back(v);
    if (S.empty()) S.push_back(d);

    vector<int> lvl = bfs_dist(S);
    if (timer.elapsed() > time_limit_s) return false;
    int max_lvl = 0;
    for (int i = 0; i < n; ++i) {
        if (lvl[i] < 0) return false;
        max_lvl = max(max_lvl, lvl[i]);
    }
    if (max_lvl == 0) return false;

    vector<vector<int>> levels(max_lvl + 1);
    for (int i = 0; i < n; ++i) levels[lvl[i]].push_back(i);

    vector<int> up_deg(n, 0), dn_deg(n, 0);
    for (int u = 0; u < n; ++u) {
        for (int v : adj[u]) {
            int diff = lvl[v] - lvl[u];
            if (diff == 0 || abs(diff) > 1) return false;
            if (diff == 1) { if (++up_deg[u] > 2) return false; }
            else           { if (++dn_deg[u] > 2) return false; }
        }
    }

    out_order.clear();
    out_order.reserve(n);
    for (int v : levels[0]) out_order.push_back(v);

    // Reusable O(n) workspaces hoisted out of the level loop (reset only slot_verts per level -> O(n+m) total!)
    vector<int> in_slot(n, 0);
    vector<char> vis(n, 0);
    for (int t = 0; t < max_lvl; ++t) {
        if ((t & 255) == 0 && timer.elapsed() > time_limit_s) return false;
        for (int v : levels[t]) in_slot[v] = 1;
        for (int v : levels[t + 1]) in_slot[v] = 2;

        struct Comp { int surplus; int min_id; vector<int> next_verts; };
        vector<Comp> comps;
        vector<int> slot_verts;
        slot_verts.reserve(levels[t].size() + levels[t + 1].size());
        slot_verts.insert(slot_verts.end(), levels[t].begin(), levels[t].end());
        slot_verts.insert(slot_verts.end(), levels[t + 1].begin(), levels[t + 1].end());

        auto slot_nbrs = [&](int u) {
            vector<int> res;
            int want = (in_slot[u] == 1) ? 2 : 1;
            for (int v : adj[u]) if (in_slot[v] == want) res.push_back(v);
            return res;
        };

        for (int s : slot_verts) {
            if (vis[s]) continue;
            vector<int> cv;
            queue<int> q;
            vis[s] = 1; q.push(s);
            while (!q.empty()) {
                int u = q.front(); q.pop();
                cv.push_back(u);
                for (int v : slot_nbrs(u)) if (!vis[v]) { vis[v] = 1; q.push(v); }
            }
            int cnt_old = 0, cnt_new = 0, min_id = n;
            vector<int> ends_old, ends_new;
            for (int u : cv) {
                min_id = min(min_id, u);
                if (in_slot[u] == 1) ++cnt_old; else ++cnt_new;
                if ((int)slot_nbrs(u).size() <= 1) {
                    if (in_slot[u] == 1) ends_old.push_back(u);
                    else ends_new.push_back(u);
                }
            }
            int start = !ends_old.empty() ? *min_element(ends_old.begin(), ends_old.end())
                      : !ends_new.empty() ? *min_element(ends_new.begin(), ends_new.end())
                                          : *min_element(cv.begin(), cv.end());
            vector<int> walk_new;
            int prev = -1, cur = start;
            for (size_t step = 0; step < cv.size(); ++step) {
                if (in_slot[cur] == 2) walk_new.push_back(cur);
                int nxt = -1;
                for (int v : slot_nbrs(cur)) if (v != prev) { nxt = v; break; }
                if (nxt < 0) break;
                prev = cur; cur = nxt;
            }
            if (!walk_new.empty()) comps.push_back({cnt_new - cnt_old, min_id, std::move(walk_new)});
        }
        sort(comps.begin(), comps.end(), [](const Comp& a, const Comp& b) {
            if (a.surplus != b.surplus) return a.surplus < b.surplus;
            return a.min_id < b.min_id;
        });
        for (const auto& c : comps) for (int v : c.next_verts) out_order.push_back(v);
        for (int v : slot_verts) { in_slot[v] = 0; vis[v] = 0; }
    }
    if ((int)out_order.size() != n) return false;
    out_fw = compute_frontier_width(n, adj, out_order);
    return true;
}

static vector<int> compute_rcm_order(int n, const vector<vector<int>>& adj, double max_sec, bool& timed_out) {
    Timer rt;
    timed_out = false;
    int start = 0;
    for (int i = 1; i < n; ++i) if (adj[i].size() < adj[start].size()) start = i;
    for (int pass = 0; pass < 3; ++pass) {
        if (rt.elapsed() > max_sec) { timed_out = true; return {}; }
        vector<int> dist(n, -1);
        queue<int> q;
        dist[start] = 0; q.push(start);
        int far = start;
        int pops = 0;
        while (!q.empty()) {
            if ((++pops & 1023) == 0 && rt.elapsed() > max_sec) { timed_out = true; return {}; }
            int u = q.front(); q.pop();
            far = u;
            for (int v : adj[u]) if (dist[v] == -1) { dist[v] = dist[u] + 1; q.push(v); }
        }
        start = far;
    }
    vector<int> order;
    order.reserve(n);
    vector<char> vis(n, 0);
    queue<int> q;
    vis[start] = 1; q.push(start);
    int pops = 0;
    while (!q.empty()) {
        if ((++pops & 1023) == 0 && rt.elapsed() > max_sec) { timed_out = true; return {}; }
        int u = q.front(); q.pop();
        order.push_back(u);
        vector<int> nbrs;
        for (int v : adj[u]) if (!vis[v]) nbrs.push_back(v);
        sort(nbrs.begin(), nbrs.end(), [&](int a, int b) {
            if (adj[a].size() != adj[b].size()) return adj[a].size() < adj[b].size();
            return a < b;
        });
        for (int v : nbrs) { vis[v] = 1; q.push(v); }
    }
    reverse(order.begin(), order.end());
    return order;
}

// ============================================================
// Stage 3a: Exact Variable Elimination (i64 or double)
// ============================================================

template <typename Val>
struct ExactVEResult {
    bool ok = false;
    bool hit_mem_limit = false;
    bool hit_time_limit = false;
    bool used_disk_ckpt = false;
    int ckpt_block_B = 0;
    bool has_certified_opt_lb = false;
    i128 certified_opt_lb = 0;
    uint64_t scatter_steps = 0;
    uint64_t parallel_gather_steps = 0;
    Val opt = 0;
    vector<int> x;
    uint64_t peak_entries = 0;
};

template <typename Val>
static ExactVEResult<Val> run_exact_ve(
    int n,
    const vector<Val>& lin,
    const vector<tuple<int, int, Val>>& edges,
    const vector<int>& order,
    const ActiveBudgets& budgets,
    const Timer& timer
) {
    ExactVEResult<Val> res;
    const double time_limit_s = budgets.time_limit_s;
    const uint64_t mem_budget_bytes = budgets.ve_mem_bytes;
    struct Factor {
        vector<int> vars;
        vector<Val> tab;
    };
    struct TraceRec {
        int v;
        vector<int> scope;
        vector<uint8_t> choice;
    };

    // One slot per input factor suffices. Allow for scope/choice allocations,
    // bucket IDs, and vector descriptors even after the tables are released.
    const uint64_t slots = n + edges.size();
    const uint64_t fixed_bytes = slots * (sizeof(Factor) + 2 * sizeof(int) + 32)
        + (uint64_t)n * (sizeof(TraceRec) + sizeof(vector<int>) + 2 * sizeof(int) + 48);
    const uint64_t initial_entries = 2ULL * n + 4ULL * edges.size();
    if (fixed_bytes + initial_entries * sizeof(Val) >= mem_budget_bytes) {
        res.hit_mem_limit = true;
        return res;
    }

    vector<Factor> factors;
    factors.reserve(slots);
    for (int i = 0; i < n; ++i) {
        if (lin[i] != 0) factors.push_back({{i}, {Val(0), lin[i]}});
    }
    for (const auto& [u, v, w] : edges) {
        if (w != 0) {
            int a = min(u, v), b = max(u, v);
            factors.push_back({{a, b}, {Val(0), Val(0), Val(0), w}});
        }
    }

    vector<TraceRec> trace;
    trace.reserve(n);

    vector<int> pos(n);
    for (int i = 0; i < n; ++i) pos[order[i]] = i;

    vector<vector<int>> buckets(n);
    auto place_factor = [&](int fid) {
        const auto& vs = factors[fid].vars;
        if (vs.empty()) return;
        int best_step = n;
        for (int v : vs) best_step = min(best_step, pos[v]);
        buckets[best_step].push_back(fid);
    };
    for (int fid = 0; fid < (int)factors.size(); ++fid) place_factor(fid);

    Val const_sum = 0;
    uint64_t live_entries = 0;
    for (const auto& f : factors) live_entries += f.tab.size();
    res.peak_entries = live_entries;
    uint64_t cum_tb_bytes = 0;
    constexpr uint64_t BYTES_PER_STEP_ENTRY = 3ULL * sizeof(Val) + 1ULL; // s0, s1, new_tab + 1B traceback

    for (int step = 0; step < n; ++step) {
        if (timer.elapsed() > time_limit_s) { res.hit_time_limit = true; return res; }
        int v = order[step];
        auto fids = std::move(buckets[step]);

        vector<int> scope;
        for (int fid : fids) {
            for (int u : factors[fid].vars) if (u != v) {
                auto it = lower_bound(scope.begin(), scope.end(), u);
                if (it != scope.end() && *it == u) continue;
                // A timed-out ordering has an unscreened suffix. Enforce the
                // caller's ceiling on the actual scope before allocating a table.
                if ((int)scope.size() >= budgets.ve_max_w) {
                    res.hit_mem_limit = budgets.ve_mem_capped;
                    return res;
                }
                scope.insert(it, u);
            }
        }

        int k = (int)scope.size();
        uint64_t sz = 1ULL << k;
        uint64_t live_bytes = fixed_bytes + live_entries * sizeof(Val);
        // Traceback retains a copy of the scope. The output factor owns the original.
        cum_tb_bytes += (k + scope.capacity()) * sizeof(int);
        if (live_bytes + cum_tb_bytes >= mem_budget_bytes ||
            sz > (mem_budget_bytes - live_bytes - cum_tb_bytes) / BYTES_PER_STEP_ENTRY) {
            res.hit_mem_limit = true;
            return res;
        }

        vector<Val> s0(sz, Val(0)), s1(sz, Val(0));
        for (int fid : fids) {
            if (timer.elapsed() > time_limit_s) { res.hit_time_limit = true; return res; }
            int vb = -1;
            vector<int> scope_bits;
            const auto& fv = factors[fid].vars;
            for (int j = 0; j < (int)fv.size(); ++j) {
                if (fv[j] == v) vb = j;
                else {
                    int idx = (int)(lower_bound(scope.begin(), scope.end(), fv[j]) - scope.begin());
                    scope_bits.push_back(idx);
                }
            }
            const auto& tab = factors[fid].tab;
            int d_other = (int)scope_bits.size();
            if (d_other == 0) {
                Val c0 = tab[0], c1 = tab[1];
                for (uint64_t m = 0; m < sz; ++m) {
                    if ((m & 131071ULL) == 0 && timer.elapsed() > time_limit_s) {
                        res.hit_time_limit = true;
                        return res;
                    }
                    s0[m] += c0; s1[m] += c1;
                }
            } else if (d_other == 1) {
                int b0 = scope_bits[0];
                int i00 = 0, i01 = (vb == 0) ? 2 : 1;
                int i10 = (1 << vb), i11 = i10 | i01;
                Val t00 = tab[i00], t01 = tab[i01], t10 = tab[i10], t11 = tab[i11];
                uint64_t bit0 = (1ULL << b0);
                for (uint64_t m = 0; m < sz; ++m) {
                    if ((m & 131071ULL) == 0 && timer.elapsed() > time_limit_s) {
                        res.hit_time_limit = true;
                        return res;
                    }
                    if (m & bit0) { s0[m] += t01; s1[m] += t11; }
                    else          { s0[m] += t00; s1[m] += t10; }
                }
            } else {
                int fdeg = d_other + 1;
                vector<int> src_pos(d_other);
                int p = 0;
                for (int j = 0; j < fdeg; ++j) if (j != vb) src_pos[p++] = j;
                size_t v_mask = (1ULL << vb);
                vector<size_t> bit_contrib(k, 0);
                for (int t = 0; t < d_other; ++t) bit_contrib[scope_bits[t]] = (1ULL << src_pos[t]);
                size_t fidx = 0;
                s0[0] += tab[0];
                s1[0] += tab[v_mask];
                for (uint64_t m = 1; m < sz; ++m) {
                    if ((m & 131071ULL) == 0 && timer.elapsed() > time_limit_s) {
                        res.hit_time_limit = true;
                        return res;
                    }
                    int lsb = __builtin_ctzll(m);
                    fidx += bit_contrib[lsb];
                    for (int b = 0; b < lsb; ++b) fidx -= bit_contrib[b];
                    s0[m] += tab[fidx];
                    s1[m] += tab[fidx | v_mask];
                }
            }
        }

        for (int fid : fids) {
            live_entries -= factors[fid].tab.size();
            factors[fid] = {};
        }

        vector<Val> new_tab(sz);
        vector<uint8_t> ch(sz);
        for (uint64_t m = 0; m < sz; ++m) {
            if ((m & 131071ULL) == 0 && timer.elapsed() > time_limit_s) {
                res.hit_time_limit = true;
                return res;
            }
            if (s1[m] < s0[m]) { new_tab[m] = s1[m]; ch[m] = 1; }
            else               { new_tab[m] = s0[m]; ch[m] = 0; }
        }
        trace.push_back({v, scope, std::move(ch)});
        cum_tb_bytes += sz;
        if (k == 0) {
            const_sum += new_tab[0];
        } else {
            // Each factor occurs in one bucket. Its slot is now free to reuse.
            int nfid = fids.front();
            live_entries += sz;
            res.peak_entries = max(res.peak_entries, live_entries);
            factors[nfid] = {std::move(scope), std::move(new_tab)};
            place_factor(nfid);
        }
    }

    res.x.assign(n, 0);
    for (int step = n - 1; step >= 0; --step) {
        const auto& tr = trace[step];
        uint64_t mask = 0;
        for (int j = 0; j < (int)tr.scope.size(); ++j) {
            if (res.x[tr.scope[j]]) mask |= (1ULL << j);
        }
        res.x[tr.v] = tr.choice[mask];
    }
    res.opt = const_sum;
    res.ok = true;
    return res;
}

// ============================================================
// Stage 3b: Exact Dense Frontier DP with Two-Level Disk-Checkpointed
// Traceback, uint64_t Masks, Balanced Split LUTs, and Optional OpenMP
// ============================================================

struct DenseStageInfo {
    vector<int> prev_f, cur_f;
    vector<int> leave_vars;
    vector<int> leave_ext_pos;
    vector<int> cur_to_prev;
    vector<int> keep_old_to_new;
    int s_in_cur = -1;
    vector<int> lv_to_prev;
    int s_in_lv = -1;
    vector<pair<int, i64>> inc_prev;
    i64 lin_s = 0;
    bool use_gather = true; // true when leave_vars.size() <= 6 (race-free OpenMP GATHER)
};

struct DenseStageTrace {
    bool is_gather = true;
    vector<uint8_t> gather_tb; // 1 byte per cidx when is_gather
    vector<uint64_t> bit_tb;   // bit-packed leave_cnt bits per cidx when !is_gather
};

static bool run_dense_step_gather(
    int s,
    const DenseStageInfo& st,
    bool zero_field_sym,
    const vector<i64>& dp_prev,
    vector<i64>& dp_cur,
    bool record_tb,
    DenseStageTrace& out_tb,
    double time_limit_s,
    const Timer& timer,
    bool& hit_time,
    uint64_t& parallel_gather_steps
) {
    const int prev_w = (int)st.prev_f.size();
    const int cur_w = (int)st.cur_f.size();
    const int leave_cnt = (int)st.leave_vars.size();
    const int cur_eff = (zero_field_sym && cur_w > 0) ? (cur_w - 1) : cur_w;
    const size_t cur_sz = 1ULL << cur_eff;
    const uint64_t prev_full_mask = (prev_w > 0) ? ((1ULL << prev_w) - 1ULL) : 0ULL;
    const bool zf_prev = (zero_field_sym && prev_w > 0);
    const bool zf_cur = (zero_field_sym && cur_w > 0);

    dp_cur.resize(cur_sz);
    out_tb.is_gather = true;
    if (record_tb && leave_cnt > 0) out_tb.gather_tb.resize(cur_sz);
    else out_tb.gather_tb.clear();

    // Balanced split LUTs: LO_BITS = cur_eff / 2, HI_BITS = cur_eff - LO_BITS (uint64_t masks)
    const int LO_BITS = cur_eff / 2;
    const int HI_BITS = cur_eff - LO_BITS;
    const uint64_t LO_MASK = (LO_BITS > 0) ? ((1ULL << LO_BITS) - 1ULL) : 0ULL;
    vector<uint64_t> pmask_lo(1ULL << LO_BITS, 0ULL), pmask_hi(1ULL << HI_BITS, 0ULL);
    for (int j = 0; j < cur_w; ++j) {
        int ob = st.cur_to_prev[j];
        if (ob < 0) continue; // variable s itself
        if (zf_cur && j == 0) continue; // bit 0 is always 0 in canonical cmask
        int cj = zf_cur ? (j - 1) : j;
        uint64_t dst = 1ULL << ob;
        if (cj < LO_BITS) {
            uint64_t bit = 1ULL << cj;
            for (uint64_t m = 0; m < (1ULL << LO_BITS); ++m) if (m & bit) pmask_lo[m] |= dst;
        } else {
            uint64_t bit = 1ULL << (cj - LO_BITS);
            for (uint64_t m = 0; m < (1ULL << HI_BITS); ++m) if (m & bit) pmask_hi[m] |= dst;
        }
    }

    const int n_lv_states = 1 << leave_cnt;
    vector<uint64_t> lv_pmask(n_lv_states, 0ULL);
    vector<int> lv_sbit(n_lv_states, 0);
    for (int lbits = 0; lbits < n_lv_states; ++lbits) {
        uint64_t pm = 0ULL;
        for (int li = 0; li < leave_cnt; ++li) {
            if ((lbits >> li) & 1) {
                if (st.lv_to_prev[li] >= 0) pm |= (1ULL << st.lv_to_prev[li]);
            }
        }
        lv_pmask[lbits] = pm;
        if (st.s_in_lv >= 0) lv_sbit[lbits] = (lbits >> st.s_in_lv) & 1;
    }

    const int s_cbit = st.s_in_cur;
    const int n_inc = (int)st.inc_prev.size();
    vector<int> inc_ob(n_inc);
    vector<i64> inc_w(n_inc);
    for (int k = 0; k < n_inc; ++k) { inc_ob[k] = st.inc_prev[k].first; inc_w[k] = st.inc_prev[k].second; }
    const int* __restrict__ inc_ob_ptr = inc_ob.data();
    const i64* __restrict__ inc_w_ptr = inc_w.data();
    const i64 lin_s = st.lin_s;
    const bool fix_first_zero = (zero_field_sym && s == 0);

    const i64* __restrict__ prev_ptr = dp_prev.data();
    i64* __restrict__ cur_ptr = dp_cur.data();
    uint8_t* __restrict__ tb_ptr = (record_tb && leave_cnt > 0) ? out_tb.gather_tb.data() : nullptr;

    if (timer.elapsed() > time_limit_s) { hit_time = true; return false; }

    atomic<bool> timed_out{false};
    #pragma omp parallel for schedule(static) if(cur_sz >= 4096)
    for (size_t cidx = 0; cidx < cur_sz; ++cidx) {
#ifdef _OPENMP
        if (cidx == 0 && omp_get_num_threads() > 1) ++parallel_gather_steps;
#endif
        if (timed_out.load(memory_order_relaxed)) continue;
        if ((cidx & 65535ULL) == 0 && timer.elapsed() > time_limit_s) {
            timed_out.store(true, memory_order_relaxed);
            continue;
        }
        uint64_t base_pm = pmask_lo[cidx & LO_MASK] | pmask_hi[cidx >> LO_BITS];
        int s_from_cur = 0;
        if (s_cbit >= 0) {
            if (zf_cur) s_from_cur = (s_cbit > 0) ? (int)((cidx >> (s_cbit - 1)) & 1ULL) : 0;
            else        s_from_cur = (int)((cidx >> s_cbit) & 1ULL);
        }

        i64 best_g = UNREACHABLE_DP;
        uint8_t best_lb = 0;

        for (int lbits = 0; lbits < n_lv_states; ++lbits) {
            int b = (s_cbit >= 0) ? s_from_cur : lv_sbit[lbits];
            if (fix_first_zero && b != 0) continue;

            uint64_t pm = base_pm | lv_pmask[lbits];
            size_t pidx;
            if (zf_prev) {
                uint64_t c_pm = pm;
                if (c_pm & 1ULL) c_pm ^= prev_full_mask;
                pidx = (size_t)(c_pm >> 1);
            } else {
                pidx = (size_t)pm;
            }

            i64 g = prev_ptr[pidx];
            if (g == UNREACHABLE_DP) continue;
            if (zero_field_sym) {
                for (int k = 0; k < n_inc; ++k) {
                    int bu = (int)((pm >> inc_ob_ptr[k]) & 1ULL);
                    g += (bu == b) ? inc_w_ptr[k] : -inc_w_ptr[k];
                }
            } else if (b) {
                g += lin_s;
                for (int k = 0; k < n_inc; ++k) {
                    if ((pm >> inc_ob_ptr[k]) & 1ULL) g += inc_w_ptr[k];
                }
            }
            if (best_g == UNREACHABLE_DP || g < best_g) {
                best_g = g;
                best_lb = (uint8_t)lbits;
            }
        }
        cur_ptr[cidx] = best_g;
        if (tb_ptr) tb_ptr[cidx] = best_lb;
    }

    if (timed_out.load(memory_order_relaxed) || timer.elapsed() > time_limit_s) { hit_time = true; return false; }
    return true;
}

static bool run_dense_step_scatter(
    int s,
    const DenseStageInfo& st,
    bool zero_field_sym,
    const vector<i64>& dp_prev,
    vector<i64>& dp_cur,
    bool record_tb,
    DenseStageTrace& out_tb,
    double time_limit_s,
    const Timer& timer,
    bool& hit_time
) {
    const int prev_w = (int)st.prev_f.size();
    const int cur_w = (int)st.cur_f.size();
    const int leave_cnt = (int)st.leave_vars.size();
    const int prev_eff = (zero_field_sym && prev_w > 0) ? (prev_w - 1) : prev_w;
    const int cur_eff = (zero_field_sym && cur_w > 0) ? (cur_w - 1) : cur_w;
    const size_t prev_sz = 1ULL << prev_eff;
    const size_t cur_sz = 1ULL << cur_eff;
    const bool zf_prev = (zero_field_sym && prev_w > 0);
    const bool zf_cur = (zero_field_sym && cur_w > 0);

    dp_cur.assign(cur_sz, UNREACHABLE_DP);
    out_tb.is_gather = false;
    if (record_tb && leave_cnt > 0) {
        size_t total_bits = cur_sz * (size_t)leave_cnt;
        out_tb.bit_tb.assign((total_bits + 63) / 64, 0ULL);
    } else {
        out_tb.bit_tb.clear();
    }

    const uint64_t cur_full_mask = (cur_w > 0) ? ((1ULL << cur_w) - 1ULL) : 0ULL;
    const uint64_t leave_full_mask = (leave_cnt > 0) ? ((1ULL << leave_cnt) - 1ULL) : 0ULL;

    // Balanced split LUTs: LO_BITS = prev_w / 2, HI_BITS = prev_w - LO_BITS (uint64_t masks!)
    const int LO_BITS = prev_w / 2;
    const int HI_BITS = prev_w - LO_BITS;
    const uint64_t LO_MASK = (LO_BITS > 0) ? ((1ULL << LO_BITS) - 1ULL) : 0ULL;
    vector<uint64_t> cur_lo(1ULL << LO_BITS, 0ULL), cur_hi(1ULL << HI_BITS, 0ULL);
    vector<uint64_t> lv_lo(1ULL << LO_BITS, 0ULL), lv_hi(1ULL << HI_BITS, 0ULL);

    for (int ob = 0; ob < prev_w; ++ob) {
        int nb = st.keep_old_to_new[ob];
        if (nb < 0) continue;
        uint64_t dst = 1ULL << nb;
        if (ob < LO_BITS) {
            uint64_t bit = 1ULL << ob;
            for (uint64_t m = 0; m < (1ULL << LO_BITS); ++m) if (m & bit) cur_lo[m] |= dst;
        } else {
            uint64_t bit = 1ULL << (ob - LO_BITS);
            for (uint64_t m = 0; m < (1ULL << HI_BITS); ++m) if (m & bit) cur_hi[m] |= dst;
        }
    }
    int s_leave_bit = -1;
    for (int li = 0; li < leave_cnt; ++li) {
        if (st.leave_ext_pos[li] == prev_w) {
            s_leave_bit = li;
        } else {
            int ob = st.leave_ext_pos[li];
            uint64_t dst = 1ULL << li;
            if (ob < LO_BITS) {
                uint64_t bit = 1ULL << ob;
                for (uint64_t m = 0; m < (1ULL << LO_BITS); ++m) if (m & bit) lv_lo[m] |= dst;
            } else {
                uint64_t bit = 1ULL << (ob - LO_BITS);
                for (uint64_t m = 0; m < (1ULL << HI_BITS); ++m) if (m & bit) lv_hi[m] |= dst;
            }
        }
    }

    const int b_hi = (zero_field_sym && s == 0) ? 0 : 1;
    const int n_inc = (int)st.inc_prev.size();
    vector<int> inc_ob_v(n_inc);
    vector<i64> inc_w_v(n_inc);
    for (int k = 0; k < n_inc; ++k) { inc_ob_v[k] = st.inc_prev[k].first; inc_w_v[k] = st.inc_prev[k].second; }
    const int* inc_ob = inc_ob_v.data();
    const i64* inc_w = inc_w_v.data();
    const i64 lin_s = st.lin_s;
    const uint64_t s_new_mask = (st.s_in_cur >= 0) ? (1ULL << st.s_in_cur) : 0ULL;
    const uint64_t s_lv_mask = (s_leave_bit >= 0) ? (1ULL << s_leave_bit) : 0ULL;

    for (size_t pidx = 0; pidx < prev_sz; ++pidx) {
        if ((pidx & 65535ULL) == 0 && timer.elapsed() > time_limit_s) { hit_time = true; return false; }
        i64 g0 = dp_prev[pidx];
        if (g0 == UNREACHABLE_DP) continue;
        uint64_t pmask = zf_prev ? ((uint64_t)pidx << 1) : (uint64_t)pidx;
        uint64_t plo = pmask & LO_MASK;
        uint64_t phi = pmask >> LO_BITS;

        uint64_t base_cur = cur_lo[plo] | cur_hi[phi];
        uint64_t base_leave = lv_lo[plo] | lv_hi[phi];

        i64 delta0 = 0, delta1 = 0;
        if (zero_field_sym) {
            for (int k = 0; k < n_inc; ++k) {
                i64 w = inc_w[k];
                if ((pmask >> inc_ob[k]) & 1ULL) { delta0 -= w; delta1 += w; }
                else                             { delta0 += w; delta1 -= w; }
            }
        } else {
            delta1 = lin_s;
            for (int k = 0; k < n_inc; ++k)
                if ((pmask >> inc_ob[k]) & 1ULL) delta1 += inc_w[k];
        }

        for (int b = 0; b <= b_hi; ++b) {
            i64 ng = g0 + (b ? delta1 : delta0);
            uint64_t cmask = base_cur | (b ? s_new_mask : 0ULL);
            uint64_t lbits = base_leave | (b ? s_lv_mask : 0ULL);

            size_t cidx;
            if (zf_cur) {
                if (cmask & 1ULL) {
                    cmask ^= cur_full_mask;
                    lbits ^= leave_full_mask;
                }
                cidx = (size_t)(cmask >> 1);
            } else {
                cidx = (size_t)cmask;
            }

            if (dp_cur[cidx] == UNREACHABLE_DP || ng < dp_cur[cidx]) {
                dp_cur[cidx] = ng;
                if (record_tb && leave_cnt > 0) {
                    size_t bit_off = cidx * (size_t)leave_cnt;
                    for (int li = 0; li < leave_cnt; ++li) {
                        size_t bp = bit_off + (size_t)li;
                        if ((lbits >> li) & 1ULL) out_tb.bit_tb[bp >> 6] |= (1ULL << (bp & 63));
                        else                      out_tb.bit_tb[bp >> 6] &= ~(1ULL << (bp & 63));
                    }
                }
            }
        }
    }
    return true;
}

// Compute sum(|frontier|) in O(n) via difference array, preflight memory, and build
// frontiers incrementally in O(n * fw) with periodic deadline checks (never O(n^2)!).
static bool build_frontiers_budgeted(
    int n,
    const vector<int>& last_nbr,
    uint64_t bytes_per_entry,
    uint64_t fixed_per_stage_bytes,
    uint64_t mem_budget_bytes,
    double time_limit_s,
    const Timer& timer,
    vector<vector<int>>& out_active,
    int& out_max_w,
    uint64_t& out_sum_fw,
    bool& hit_mem,
    bool& hit_time
) {
    out_active.clear();
    out_max_w = 0;
    out_sum_fw = 0;
    if (timer.elapsed() > time_limit_s) { hit_time = true; return false; }

    vector<int> diff(n + 1, 0);
    for (int j = 0; j < n; ++j) {
        if (last_nbr[j] > j) {
            diff[j] += 1;
            diff[last_nbr[j]] -= 1;
        }
    }
    uint64_t sum_fw = 0;
    int cur_w = 0, max_w = 0;
    for (int s = 0; s < n; ++s) {
        cur_w += diff[s];
        if (cur_w > max_w) max_w = cur_w;
        sum_fw += (uint64_t)cur_w;
    }
    out_max_w = max_w;
    out_sum_fw = sum_fw;

    uint64_t fixed_total = (uint64_t)n * fixed_per_stage_bytes;
    if (fixed_total >= mem_budget_bytes ||
        sum_fw > (mem_budget_bytes - fixed_total) / max<uint64_t>(1ULL, bytes_per_entry)) {
        hit_mem = true;
        return false;
    }

    vector<vector<int>> expire_at(n);
    for (int j = 0; j < n; ++j) {
        if (last_nbr[j] > j) expire_at[last_nbr[j]].push_back(j);
    }

    out_active.resize(n);
    vector<int> cur_list;
    cur_list.reserve(max_w + 1);
    vector<char> expired(n, 0);
    for (int s = 0; s < n; ++s) {
        if ((s & 255) == 0 && timer.elapsed() > time_limit_s) {
            out_active.clear();
            hit_time = true;
            return false;
        }
        if (last_nbr[s] > s) cur_list.push_back(s);
        if (!expire_at[s].empty()) {
            for (int v : expire_at[s]) expired[v] = 1;
            size_t wr = 0;
            for (size_t rd = 0; rd < cur_list.size(); ++rd) {
                if (!expired[cur_list[rd]]) cur_list[wr++] = cur_list[rd];
            }
            cur_list.resize(wr);
            for (int v : expire_at[s]) expired[v] = 0;
        }
        out_active[s] = cur_list;
    }
    return true;
}

static bool write_all_fd(int fd, const void* buf, size_t nbytes) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t off = 0;
    while (off < nbytes) {
        ssize_t w = ::write(fd, p + off, nbytes - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        off += (size_t)w;
    }
    return true;
}

static bool read_all_fd(int fd, void* buf, size_t nbytes) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t off = 0;
    while (off < nbytes) {
        ssize_t r = ::read(fd, p + off, nbytes - off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        off += (size_t)r;
    }
    return true;
}

struct CkptDirGuard {
    string dir_path;
    vector<string> files;
    void cleanup() {
        for (const auto& fp : files) ::unlink(fp.c_str());
        files.clear();
        if (!dir_path.empty()) {
            ::rmdir(dir_path.c_str());
            dir_path.clear();
        }
    }
    ~CkptDirGuard() { cleanup(); }
};

static ExactVEResult<i64> run_exact_dense_frontier_dp(
    int n,
    const vector<i64>& lin_orig,
    const vector<tuple<int, int, i64>>& edges_orig,
    const vector<int>& order,
    bool zero_field_sym,
    double time_limit_s,
    const Timer& timer,
    int max_eff_w,
    uint64_t mem_budget_bytes,
    const string& ckpt_dir,
    bool force_ckpt
) {
    ExactVEResult<i64> res;
    if (timer.elapsed() > time_limit_s) { res.hit_time_limit = true; return res; }
    // Preflight per-stage records and both incoming-edge lists before building them.
    const uint64_t stage_fixed_bytes = sizeof(DenseStageInfo) + sizeof(DenseStageTrace) + 128;
    const uint64_t incoming_bytes = edges_orig.size() * 4 * sizeof(pair<int, i64>);
    if (incoming_bytes + (uint64_t)n * stage_fixed_bytes >= mem_budget_bytes) {
        res.hit_mem_limit = true;
        return res;
    }
    vector<int> pos_of(n);
    for (int p = 0; p < n; ++p) pos_of[order[p]] = p;

    vector<i64> lin(n, 0);
    for (int p = 0; p < n; ++p) lin[p] = lin_orig[order[p]];

    vector<vector<pair<int, i64>>> incoming(n);
    vector<int> last_nbr(n);
    iota(last_nbr.begin(), last_nbr.end(), 0);
    for (const auto& [u0, v0, w] : edges_orig) {
        if (w == 0) continue;
        int pu = pos_of[u0], pv = pos_of[v0];
        if (pu > pv) swap(pu, pv);
        incoming[pv].emplace_back(pu, w);
        last_nbr[pu] = max(last_nbr[pu], pv);
    }

    // Preflight frontier & DenseStageInfo memory BEFORE allocating (O(n) diff array + O(n*fw) build)
    vector<vector<int>> active;
    int max_w = 0;
    uint64_t sum_fw = 0;
    if (!build_frontiers_budgeted(
            n, last_nbr, 24ULL, stage_fixed_bytes, mem_budget_bytes - incoming_bytes, time_limit_s, timer,
            active, max_w, sum_fw, res.hit_mem_limit, res.hit_time_limit)) {
        return res;
    }
    if (max_w > 60) { res.hit_mem_limit = true; return res; }
    int eff_w = zero_field_sym ? max(0, max_w - 1) : max_w;
    if (eff_w > max_eff_w) { res.hit_mem_limit = true; return res; }
    uint64_t stages_overhead_bytes = incoming_bytes + (uint64_t)n * stage_fixed_bytes + sum_fw * 24ULL;
    uint64_t max_states = 1ULL << eff_w;
    uint64_t dp_pair_bytes = 2ULL * max_states * sizeof(i64);
    if (stages_overhead_bytes >= mem_budget_bytes || dp_pair_bytes > mem_budget_bytes - stages_overhead_bytes) {
        res.hit_mem_limit = true;
        return res;
    }

    vector<DenseStageInfo> stages(n);
    uint64_t total_tb_bytes = 0;
    uint64_t max_stage_tb_bytes = 0;
    for (int s = 0; s < n; ++s) {
        if ((s & 255) == 0 && timer.elapsed() > time_limit_s) { res.hit_time_limit = true; return res; }
        DenseStageInfo& st = stages[s];
        st.prev_f = (s > 0) ? active[s - 1] : vector<int>{};
        st.cur_f = active[s];
        st.lin_s = lin[s];
        int prev_w = (int)st.prev_f.size();
        int cur_w = (int)st.cur_f.size();
        for (const auto& [u, w] : incoming[s]) {
            int ob = (int)(lower_bound(st.prev_f.begin(), st.prev_f.end(), u) - st.prev_f.begin());
            st.inc_prev.emplace_back(ob, w);
        }
        st.cur_to_prev.assign(cur_w, -1);
        for (int j = 0; j < cur_w; ++j) {
            int v = st.cur_f[j];
            if (v == s) st.s_in_cur = j;
            else st.cur_to_prev[j] = (int)(lower_bound(st.prev_f.begin(), st.prev_f.end(), v) - st.prev_f.begin());
        }
        st.keep_old_to_new.assign(prev_w, -1);
        for (int ob = 0; ob < prev_w; ++ob) {
            int v = st.prev_f[ob];
            auto it = lower_bound(st.cur_f.begin(), st.cur_f.end(), v);
            if (it != st.cur_f.end() && *it == v) {
                st.keep_old_to_new[ob] = (int)(it - st.cur_f.begin());
            } else {
                st.leave_vars.push_back(v);
                st.leave_ext_pos.push_back(ob);
                st.lv_to_prev.push_back(ob);
            }
        }
        if (st.s_in_cur < 0) {
            st.s_in_lv = (int)st.leave_vars.size();
            st.leave_vars.push_back(s);
            st.leave_ext_pos.push_back(prev_w);
            st.lv_to_prev.push_back(-1);
        }
        int leave_cnt = (int)st.leave_vars.size();
        if (leave_cnt > 60) { res.hit_mem_limit = true; return res; }
        st.use_gather = (leave_cnt <= 6);
        int cur_eff = (zero_field_sym && cur_w > 0) ? (cur_w - 1) : cur_w;
        uint64_t cur_sz = 1ULL << cur_eff;
        uint64_t st_tb = 0;
        if (leave_cnt > 0) {
            st_tb = st.use_gather ? cur_sz : ((cur_sz * (uint64_t)leave_cnt + 63ULL) / 64ULL) * 8ULL;
        }
        total_tb_bytes += st_tb;
        max_stage_tb_bytes = max(max_stage_tb_bytes, st_tb);
    }
    // Release duplicate `active` storage now that `stages` owns prev_f/cur_f
    active.clear();
    active.shrink_to_fit();

    if (stages_overhead_bytes + dp_pair_bytes + max_stage_tb_bytes > mem_budget_bytes) {
        res.hit_mem_limit = true;
        return res;
    }
    uint64_t tb_ram_budget = mem_budget_bytes - dp_pair_bytes - stages_overhead_bytes;
    bool use_disk_ckpt = force_ckpt || (total_tb_bytes > tb_ram_budget);

    i128 K_spin = 0;
    if (zero_field_sym) {
        for (int p = 0; p < n; ++p) K_spin += (i128)2 * lin[p];
        for (const auto& [u0, v0, w] : edges_orig) K_spin += w;
    }

    auto run_step = [&](int s, const vector<i64>& dp_p, vector<i64>& dp_c, bool rec_tb, DenseStageTrace& tr) -> bool {
        bool hit_t = false;
        bool ok = false;
        if (stages[s].use_gather) {
            ok = run_dense_step_gather(s, stages[s], zero_field_sym, dp_p, dp_c, rec_tb, tr,
                                       time_limit_s, timer, hit_t, res.parallel_gather_steps);
        } else {
            ++res.scatter_steps;
            ok = run_dense_step_scatter(s, stages[s], zero_field_sym, dp_p, dp_c, rec_tb, tr, time_limit_s, timer, hit_t);
        }
        if (hit_t) res.hit_time_limit = true;
        return ok;
    };

    auto traceback_stage = [&](int s, const DenseStageTrace& tr, vector<int>& xp) {
        const auto& st = stages[s];
        int leave_cnt = (int)st.leave_vars.size();
        if (leave_cnt == 0) return;
        int cur_w = (int)st.cur_f.size();
        uint64_t cmask = 0ULL;
        for (int j = 0; j < cur_w; ++j) if (xp[st.cur_f[j]]) cmask |= (1ULL << j);
        bool flipped = false;
        size_t cidx = 0;
        if (zero_field_sym && cur_w > 0) {
            if (cmask & 1ULL) {
                flipped = true;
                cmask ^= ((1ULL << cur_w) - 1ULL);
            }
            cidx = (size_t)(cmask >> 1);
        } else {
            cidx = (size_t)cmask;
        }
        if (tr.is_gather) {
            uint8_t lbits = tr.gather_tb[cidx];
            for (int li = 0; li < leave_cnt; ++li) {
                int bit = (lbits >> li) & 1;
                if (flipped) bit ^= 1;
                xp[st.leave_vars[li]] = bit;
            }
        } else {
            size_t bit_off = cidx * (size_t)leave_cnt;
            for (int li = 0; li < leave_cnt; ++li) {
                size_t bp = bit_off + (size_t)li;
                int bit = (int)((tr.bit_tb[bp >> 6] >> (bp & 63)) & 1ULL);
                if (flipped) bit ^= 1;
                xp[st.leave_vars[li]] = bit;
            }
        }
    };

    vector<i64> dp_prev(1, 0), dp_cur;
    res.peak_entries = 1;
    vector<int> xp(n, 0);
    i64 final_dp0 = 0;

    if (!use_disk_ckpt) {
        vector<DenseStageTrace> traces(n);
        for (int s = 0; s < n; ++s) {
            if (!run_step(s, dp_prev, dp_cur, true, traces[s])) return res;
            res.peak_entries = max<uint64_t>(res.peak_entries, dp_cur.size());
            dp_prev.swap(dp_cur);
        }
        final_dp0 = dp_prev[0];
        for (int s = n - 1; s >= 0; --s) traceback_stage(s, traces[s], xp);
    } else {
        // Two-level disk-checkpointed traceback: memory scales as O(block_B * 2^eff_w) <= mem_budget_bytes
        uint64_t max_b_ram = max<uint64_t>(1ULL, tb_ram_budget / max<uint64_t>(1ULL, max_stage_tb_bytes));
        uint64_t sqrt_n = (uint64_t)max(1, (int)ceil(sqrt((double)max(1, n))));
        uint64_t target_b = max<uint64_t>(64ULL, sqrt_n);
        int block_B = (int)max<uint64_t>(1ULL, min<uint64_t>({(uint64_t)n, target_b, max_b_ram}));
        if (force_ckpt && n >= 4) block_B = min(block_B, max(1, n / 3));
        res.used_disk_ckpt = true;
        res.ckpt_block_B = block_B;

        // Create private 0700 per-run directory via mkdtemp and clean up automatically via RAII
        CkptDirGuard ckpt_guard;
        string tmpl = ckpt_dir + "/qubo_dp_ckpt_XXXXXX";
        vector<char> tmpl_buf(tmpl.begin(), tmpl.end());
        tmpl_buf.push_back('\0');
        char* mk = ::mkdtemp(tmpl_buf.data());
        if (!mk) {
            cerr << "WARNING: Failed to create private checkpoint dir under " << ckpt_dir << "\n";
            res.hit_mem_limit = true;
            return res;
        }
        ckpt_guard.dir_path = string(mk);

        // Preflight estimated total checkpoint disk footprint against filesystem available space
        uint64_t est_ckpt_bytes = 0;
        for (int s = 0; s < n; s += block_B) {
            int pw = (s > 0) ? (int)stages[s - 1].cur_f.size() : 0;
            int pe = (zero_field_sym && pw > 0) ? (pw - 1) : pw;
            uint64_t psz = (s == 0) ? 1ULL : (1ULL << pe);
            est_ckpt_bytes += sizeof(uint64_t) + psz * sizeof(i64);
        }
        struct statvfs svfs {};
        if (::statvfs(ckpt_guard.dir_path.c_str(), &svfs) == 0) {
            uint64_t avail_disk = (uint64_t)svfs.f_bavail * (uint64_t)svfs.f_frsize;
            if (est_ckpt_bytes > (avail_disk / 10ULL) * 9ULL) {
                cerr << "WARNING: Estimated checkpoint disk usage (" << est_ckpt_bytes
                     << " B) exceeds available space (" << avail_disk << " B)\n";
                res.hit_mem_limit = true;
                return res;
            }
        }

        vector<int> ckpt_steps;
        vector<string> ckpt_files;
        vector<size_t> ckpt_sizes;

        auto write_ckpt = [&](int step_idx, const vector<i64>& vec) -> bool {
            string fp = ckpt_guard.dir_path + "/step_" + to_string(step_idx) + ".bin";
            int fd = ::open(fp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
            if (fd < 0) return false;
            ckpt_guard.files.push_back(fp);
            uint64_t sz = vec.size();
            bool ok = write_all_fd(fd, &sz, sizeof(sz));
            if (ok && sz > 0) ok = write_all_fd(fd, vec.data(), (size_t)sz * sizeof(i64));
            if (::close(fd) != 0) ok = false;
            if (!ok) {
                ::unlink(fp.c_str());
                return false;
            }
            ckpt_steps.push_back(step_idx);
            ckpt_files.push_back(fp);
            ckpt_sizes.push_back((size_t)sz);
            return true;
        };

        auto read_ckpt = [&](const string& fp, size_t expected_sz, vector<i64>& vec) -> bool {
            int fd = ::open(fp.c_str(), O_RDONLY | O_NOFOLLOW);
            if (fd < 0) return false;
            uint64_t sz = 0;
            bool ok = read_all_fd(fd, &sz, sizeof(sz)) && (sz == expected_sz);
            if (ok) {
                vec.resize((size_t)sz);
                if (sz > 0) ok = read_all_fd(fd, vec.data(), (size_t)sz * sizeof(i64));
            }
            ::close(fd);
            return ok;
        };

        DenseStageTrace dummy_tb;
        for (int s = 0; s < n; ++s) {
            if (s % block_B == 0) {
                if (!write_ckpt(s, dp_prev)) {
                    cerr << "WARNING: Failed to write checkpoint in " << ckpt_guard.dir_path << " at step " << s << "\n";
                    res.hit_mem_limit = true;
                    return res;
                }
            }
            if (!run_step(s, dp_prev, dp_cur, false, dummy_tb)) return res;
            res.peak_entries = max<uint64_t>(res.peak_entries, dp_cur.size());
            dp_prev.swap(dp_cur);
        }
        final_dp0 = dp_prev[0];
        // Preserve already-certified exact optimum before backward traceback replay starts!
        if (final_dp0 != UNREACHABLE_DP) {
            if (zero_field_sym) {
                i128 num = K_spin + (i128)final_dp0;
                if (num % 4 == 0) {
                    res.has_certified_opt_lb = true;
                    res.certified_opt_lb = num / 4;
                }
            } else {
                res.has_certified_opt_lb = true;
                res.certified_opt_lb = (i128)final_dp0;
            }
        }

        int n_blocks = (int)ckpt_steps.size();
        for (int b = n_blocks - 1; b >= 0; --b) {
            int s_start = ckpt_steps[b];
            int s_end = (b + 1 < n_blocks) ? ckpt_steps[b + 1] : n;
            int len = s_end - s_start;
            vector<DenseStageTrace> blk_tb(len);
            if (!read_ckpt(ckpt_files[b], ckpt_sizes[b], dp_prev)) { res.hit_mem_limit = true; return res; }
            for (int off = 0; off < len; ++off) {
                if (!run_step(s_start + off, dp_prev, dp_cur, true, blk_tb[off])) return res;
                dp_prev.swap(dp_cur);
            }
            for (int off = len - 1; off >= 0; --off) {
                traceback_stage(s_start + off, blk_tb[off], xp);
            }
            ::unlink(ckpt_files[b].c_str());
        }
    }

    if (final_dp0 == UNREACHABLE_DP) return res;
    res.x.assign(n, 0);
    for (int p = 0; p < n; ++p) res.x[order[p]] = xp[p];
    if (zero_field_sym) {
        i128 num = K_spin + (i128)final_dp0;
        if (num % 4 != 0) return res;
        res.opt = (i64)(num / 4);
    } else {
        res.opt = final_dp0;
    }
    res.ok = true;
    return res;
}

// ============================================================
// Stage 4: Exact-Scaled Backward WMB-MM + Pruned Sparse Frontier DP
// Supports both fast u128 keys (fw <= 126) and dynamic WideKey (fw > 126),
// with explicit memory-budget and time-budget guards.
// ============================================================

struct WmbFactor {
    vector<int> vars;
    vector<i128> vals;

    uint64_t payload_bytes() const {
        // Allow for alignment and allocator overhead on both buffers.
        return vars.capacity() * sizeof(int) + vals.capacity() * sizeof(i128) + 48;
    }
};

struct SuffixStage {
    using Term = pair<vector<int>, vector<i128>>;
    vector<Term> terms;
    i128 const_term = 0;
};

struct PrunedDPResult {
    bool solved = false;
    bool ran_wmb = false;
    bool aborted = false;
    bool hit_mem_limit = false;
    bool hit_time_limit = false;
    bool used_wide_key = false;
    bool has_lb = false;
    i128 ub = 0;
    i128 lb = 0;
    i128 wmb_lb = 0;
    bool has_wmb_lb = false;
    vector<int> best_x;
    uint64_t peak_states = 0;
    double wmb_s = 0.0;
};

static inline i128 eval_qubo_int_128(int n, const vector<i64>& lin, const vector<tuple<int, int, i64>>& edges, const vector<int>& x) {
    i128 acc = 0;
    for (int i = 0; i < n; ++i) if (x[i]) acc += lin[i];
    for (const auto& [u, v, w] : edges) if (x[u] && x[v]) acc += w;
    return acc;
}

static inline i64 eval_qubo_int(int n, const vector<i64>& lin, const vector<tuple<int, int, i64>>& edges, const vector<int>& x) {
    return (i64)eval_qubo_int_128(n, lin, edges, x);
}

static inline i128 trivial_lb_int_128(int n, const vector<i64>& lin, const vector<tuple<int, int, i64>>& edges) {
    i128 acc = 0;
    for (int i = 0; i < n; ++i) if (lin[i] < 0) acc += lin[i];
    for (const auto& [u, v, w] : edges) if (w < 0) acc += w;
    return acc;
}

static void local_polish_1flip(
    int n,
    const vector<i64>& lin,
    const vector<vector<pair<int, i64>>>& wadj,
    vector<int>& x,
    i128& obj,
    int fixed_v = -1,
    double time_limit_s = 1e9,
    const Timer* timer = nullptr
) {
    bool improved = true;
    int passes = 0;
    while (improved && passes < 64) {
        if (timer && timer->elapsed() > time_limit_s) break;
        improved = false;
        ++passes;
        for (int v = 0; v < n; ++v) {
            if (timer && (v & 4095) == 0 && timer->elapsed() > time_limit_s) return;
            if (v == fixed_v) continue;
            i128 delta = lin[v];
            for (const auto& [u, w] : wadj[v]) if (x[u]) delta += w;
            if (x[v] == 0) {
                if (delta < 0) { x[v] = 1; obj += delta; improved = true; }
            } else {
                if (-delta < 0) { x[v] = 0; obj -= delta; improved = true; }
            }
        }
    }
}

static inline bool key_test_bit(const u128& k, int b) { return ((k >> b) & (u128)1) != 0; }
static inline void key_set_bit(u128& k, int b) { k |= ((u128)1 << b); }
static inline u128 make_empty_key(u128*, size_t) { return (u128)0; }
static inline size_t key_extra_bytes(u128*, size_t) { return 0; }

static inline bool key_test_bit(const WideKey& k, int b) { return k.test_bit(b); }
static inline void key_set_bit(WideKey& k, int b) { k.set_bit(b); }
static inline WideKey make_empty_key(WideKey*, size_t nwords) { return WideKey(nwords); }
static inline size_t key_extra_bytes(WideKey*, size_t nwords) { return nwords * sizeof(uint64_t); }

template <typename Key, typename KeyHash>
static void run_forward_pruned_impl(
    int n,
    size_t key_nwords,
    const vector<i64>& lin,
    const vector<vector<pair<int, i64>>>& incoming,
    const vector<vector<pair<int, i64>>>& wadj,
    const vector<vector<int>>& active_at,
    const vector<SuffixStage>& suffixes,
    const vector<int>& order,
    int fixed_p,
    i128 lb0,
    i128& best_ub,
    vector<int>& best_xp,
    uint64_t max_states,
    uint64_t mem_budget_bytes,
    double time_limit_s,
    const Timer& timer,
    PrunedDPResult& res
) {
    auto eval_suffix = [&](int s, const Key& mask) -> i128 {
        const auto& st = suffixes[s];
        i128 tot = st.const_term;
        for (const auto& [fbits, vals] : st.terms) {
            size_t fidx = 0;
            for (size_t j = 0; j < fbits.size(); ++j)
                if (key_test_bit(mask, fbits[j])) fidx |= (1ULL << j);
            tot += vals[fidx];
        }
        return div_ceil_i128(tot, WMB_SCALE);
    };

    // Preflight keep_map + inc_bit storage against mem_budget_bytes
    struct TraceLink { int32_t parent; uint8_t bit; };
    uint64_t km_bytes = (uint64_t)n * (sizeof(vector<pair<int, i64>>) + sizeof(vector<pair<int, int>>)
        + sizeof(vector<TraceLink>) + sizeof(int) + 72); // three allocations per stage
    for (int s = 0; s < n; ++s) {
        km_bytes += active_at[s].size() * sizeof(pair<int, int>);
        km_bytes += incoming[s].size() * sizeof(pair<int, i64>);
    }
    if (km_bytes >= mem_budget_bytes) {
        res.hit_mem_limit = true;
        res.ub = best_ub;
        res.lb = lb0;
        res.has_lb = true;
        res.best_x.assign(n, 0);
        for (int p = 0; p < n; ++p) res.best_x[order[p]] = best_xp[p];
        return;
    }
    uint64_t rem_fwd_mem = mem_budget_bytes - km_bytes;

    vector<vector<pair<int, i64>>> inc_bit(n);
    vector<vector<pair<int, int>>> keep_map(n);
    vector<int> s_new_bit(n, -1);
    const vector<int> empty_frontier;
    for (int s = 0; s < n; ++s) {
        if ((s & 255) == 0 && timer.elapsed() > time_limit_s) {
            res.hit_time_limit = true;
            res.ub = best_ub;
            res.lb = lb0;
            res.has_lb = true;
            res.best_x.assign(n, 0);
            for (int p = 0; p < n; ++p) res.best_x[order[p]] = best_xp[p];
            return;
        }
        const auto& prev_f = (s > 0) ? active_at[s - 1] : empty_frontier;
        const auto& cur_f = active_at[s];
        inc_bit[s].reserve(incoming[s].size());
        keep_map[s].reserve(cur_f.size());
        for (const auto& [u, w] : incoming[s]) {
            int ob = (int)(lower_bound(prev_f.begin(), prev_f.end(), u) - prev_f.begin());
            inc_bit[s].emplace_back(ob, w);
        }
        for (int nb = 0; nb < (int)cur_f.size(); ++nb) {
            int v = cur_f[nb];
            if (v == s) s_new_bit[s] = nb;
            else {
                int ob = (int)(lower_bound(prev_f.begin(), prev_f.end(), v) - prev_f.begin());
                keep_map[s].emplace_back(ob, nb);
            }
        }
    }

    // Memory-bounded beam warm-start using compact per-layer parent links (NOT O(n) bit vectors per node!)
    const int BEAM = 256;
    uint64_t beam_est_bytes = (uint64_t)n * (uint64_t)BEAM * sizeof(TraceLink)
                            + (uint64_t)(2 * BEAM) * (sizeof(i128) * 2 + sizeof(Key) + key_extra_bytes((Key*)nullptr, key_nwords));
    if (beam_est_bytes <= rem_fwd_mem / 4ULL && timer.elapsed() < time_limit_s) {
        struct BeamNode { i128 f_est; i128 g; Key mask; int32_t parent; uint8_t bit; };
        vector<vector<TraceLink>> beam_tb(n);
        vector<BeamNode> beam;
        beam.push_back({lb0, 0, make_empty_key((Key*)nullptr, key_nwords), -1, 0});
        bool beam_finished = true;
        for (int s = 0; s < n && !beam.empty(); ++s) {
            if (timer.elapsed() > time_limit_s) { res.hit_time_limit = true; beam_finished = false; break; }
            vector<BeamNode> nxt;
            nxt.reserve(beam.size() * 2);
            int b_lo = 0, b_hi = (s == fixed_p) ? 0 : 1;
            for (int32_t pidx = 0; pidx < (int32_t)beam.size(); ++pidx) {
                if ((pidx & 15) == 0 && timer.elapsed() >= time_limit_s) {
                    res.hit_time_limit = true;
                    beam_finished = false;
                    break;
                }
                const auto& nd = beam[pidx];
                Key base_mask = make_empty_key((Key*)nullptr, key_nwords);
                for (const auto& [ob, nb] : keep_map[s])
                    if (key_test_bit(nd.mask, ob)) key_set_bit(base_mask, nb);
                i128 delta1 = lin[s];
                for (const auto& [ob, w] : inc_bit[s])
                    if (key_test_bit(nd.mask, ob)) delta1 += w;
                for (int b = b_lo; b <= b_hi; ++b) {
                    i128 ng = nd.g + (b ? delta1 : (i128)0);
                    Key nm = base_mask;
                    if (b && s_new_bit[s] >= 0) key_set_bit(nm, s_new_bit[s]);
                    i128 R = eval_suffix(s, nm);
                    if (ng + R >= best_ub) continue;
                    nxt.push_back({ng + R, ng, std::move(nm), pidx, (uint8_t)b});
                }
            }
            if (!beam_finished || nxt.empty()) { beam.clear(); break; }
            sort(nxt.begin(), nxt.end(), [](const BeamNode& a, const BeamNode& b) {
                if (a.mask != b.mask) return a.mask < b.mask;
                return a.g < b.g;
            });
            vector<BeamNode> uniq;
            uniq.reserve(nxt.size());
            for (auto& nd : nxt)
                if (uniq.empty() || uniq.back().mask != nd.mask) uniq.push_back(std::move(nd));
            sort(uniq.begin(), uniq.end(), [](const BeamNode& a, const BeamNode& b) {
                if (a.f_est != b.f_est) return a.f_est < b.f_est;
                return a.g < b.g;
            });
            if ((int)uniq.size() > BEAM) uniq.resize(BEAM);
            beam_tb[s].resize(uniq.size());
            for (size_t i = 0; i < uniq.size(); ++i) beam_tb[s][i] = {uniq[i].parent, uniq[i].bit};
            beam = std::move(uniq);
        }
        if (beam_finished && !beam.empty()) {
            for (size_t bi = 0; bi < beam.size(); ++bi) {
                if (timer.elapsed() > time_limit_s) break;
                vector<int> cand(n, 0);
                int32_t cur = (int32_t)bi;
                for (int s = n - 1; s >= 0; --s) {
                    cand[s] = beam_tb[s][cur].bit;
                    cur = beam_tb[s][cur].parent;
                }
                i128 cobj = beam[bi].g;
                local_polish_1flip(n, lin, wadj, cand, cobj, fixed_p, time_limit_s, &timer);
                if (cobj < best_ub) { best_ub = cobj; best_xp = cand; }
            }
        }
    }

    if (lb0 >= best_ub) {
        res.solved = true;
        res.ub = best_ub;
        res.lb = best_ub;
        res.has_lb = true;
        res.best_x.assign(n, 0);
        for (int p = 0; p < n; ++p) res.best_x[order[p]] = best_xp[p];
        res.peak_states = 1;
        return;
    }

    struct StateRec { Key mask; i128 g; i128 r_val; };
    vector<vector<TraceLink>> tb(n);
    vector<StateRec> cur_layer;
    cur_layer.push_back({make_empty_key((Key*)nullptr, key_nwords), 0, lb0});

    bool capped = false;
    i128 certified_lb = lb0;
    uint64_t cum_tb_bytes = 0;
    const uint64_t bytes_per_state = STAGE4_BYTES_PER_STATE + 2ULL * key_extra_bytes((Key*)nullptr, key_nwords);
    constexpr uint64_t MAX_I32_STATES = (uint64_t)numeric_limits<int32_t>::max() - 1ULL;

    for (int s = 0; s < n; ++s) {
        if (timer.elapsed() > time_limit_s) { capped = true; res.hit_time_limit = true; break; }
        uint64_t cur_layer_bytes = cur_layer.capacity() * sizeof(StateRec)
            + cur_layer.size() * key_extra_bytes((Key*)nullptr, key_nwords);
        if (cum_tb_bytes + cur_layer_bytes >= rem_fwd_mem) {
            capped = true;
            res.hit_mem_limit = true;
            break;
        }
        uint64_t avail_for_next = rem_fwd_mem - cum_tb_bytes - cur_layer_bytes;
        uint64_t budget_cap = avail_for_next / bytes_per_state;
        if (budget_cap == 0ULL) {
            capped = true;
            res.hit_mem_limit = true;
            break;
        }
        uint64_t stage_state_cap = min<uint64_t>({max_states, budget_cap, MAX_I32_STATES});
        if (stage_state_cap == 0ULL) {
            capped = true;
            res.hit_mem_limit = true;
            break;
        }
        size_t reserve_sz = min<size_t>(cur_layer.size() * 2, stage_state_cap);

        unordered_map<Key, int, KeyHash> next_idx;
        next_idx.reserve(reserve_sz);
        vector<StateRec> next_layer;
        next_layer.reserve(reserve_sz);
        vector<TraceLink> next_tb;
        next_tb.reserve(reserve_sz);

        int b_lo = 0, b_hi = (s == fixed_p) ? 0 : 1;

        for (int idx = 0; idx < (int)cur_layer.size(); ++idx) {
            if ((idx & 63) == 0 && timer.elapsed() > time_limit_s) {
                capped = true;
                res.hit_time_limit = true;
                break;
            }
            const auto& st = cur_layer[idx];
            Key base_mask = make_empty_key((Key*)nullptr, key_nwords);
            for (const auto& [ob, nb] : keep_map[s])
                if (key_test_bit(st.mask, ob)) key_set_bit(base_mask, nb);
            i128 delta1 = lin[s];
            for (const auto& [ob, w] : inc_bit[s])
                if (key_test_bit(st.mask, ob)) delta1 += w;
            for (int b = b_lo; b <= b_hi; ++b) {
                i128 ng = st.g + (b ? delta1 : (i128)0);
                Key nm = base_mask;
                if (b && s_new_bit[s] >= 0) key_set_bit(nm, s_new_bit[s]);

                auto it = next_idx.find(nm);
                if (it != next_idx.end()) {
                    StateRec& existing = next_layer[it->second];
                    if (ng < existing.g) {
                        existing.g = ng;
                        next_tb[it->second] = {idx, (uint8_t)b};
                    }
                } else {
                    i128 R = eval_suffix(s, nm);
                    if (ng + R >= best_ub) continue;
                    if ((uint64_t)next_layer.size() >= stage_state_cap) {
                        capped = true;
                        res.hit_mem_limit = true;
                        break;
                    }
                    int nid = (int)next_layer.size();
                    next_idx.emplace(nm, nid);
                    next_layer.push_back({std::move(nm), ng, R});
                    next_tb.push_back({idx, (uint8_t)b});
                }
            }
            if (capped) break;
        }
        if (capped) break;

        i128 stage_min_lb = best_ub;
        for (const auto& st : next_layer)
            if (st.g + st.r_val < stage_min_lb) stage_min_lb = st.g + st.r_val;
        if (stage_min_lb > certified_lb) certified_lb = stage_min_lb;

        res.peak_states = max<uint64_t>(res.peak_states, next_layer.size());
        next_tb.shrink_to_fit();
        cum_tb_bytes += (uint64_t)next_tb.capacity() * sizeof(TraceLink);
        tb[s] = std::move(next_tb);
        cur_layer = std::move(next_layer);

        if (cur_layer.empty()) {
            res.solved = true;
            res.ub = best_ub;
            res.lb = best_ub;
            res.has_lb = true;
            res.best_x.assign(n, 0);
            for (int p = 0; p < n; ++p) res.best_x[order[p]] = best_xp[p];
            return;
        }
    }

    if (!capped) {
        int best_idx = 0;
        for (int i = 1; i < (int)cur_layer.size(); ++i)
            if (cur_layer[i].g < cur_layer[best_idx].g) best_idx = i;
        if (cur_layer[best_idx].g < best_ub) {
            best_ub = cur_layer[best_idx].g;
            int cur = best_idx;
            for (int s = n - 1; s >= 0; --s) {
                best_xp[s] = tb[s][cur].bit;
                cur = tb[s][cur].parent;
            }
        }
        res.solved = true;
        res.ub = best_ub;
        res.lb = best_ub;
        res.has_lb = true;
    } else {
        res.solved = false;
        res.ub = best_ub;
        res.lb = max(lb0, certified_lb);
        res.has_lb = true;
    }
    res.best_x.assign(n, 0);
    for (int p = 0; p < n; ++p) res.best_x[order[p]] = best_xp[p];
}

static PrunedDPResult run_wmb_pruned_frontier_dp(
    int n,
    const vector<i64>& lin_orig,
    const vector<tuple<int, int, i64>>& edges_orig,
    const vector<int>& order,
    int w_b,
    uint64_t max_states,
    uint64_t mem_budget_bytes,
    double time_limit_s,
    const Timer& timer,
    bool zero_field_sym,
    bool run_forward_dp,
    bool force_wide_key = false
) {
    PrunedDPResult res;
    Timer t_wmb;

    const uint64_t wmb_mem_cap = (mem_budget_bytes / 10ULL) * 7ULL;
    // Permuted edges, incoming edges and both directions of weighted adjacency.
    const uint64_t graph_bytes = (uint64_t)n * (2 * sizeof(vector<pair<int, i64>>) + 64)
        + edges_orig.size() * (sizeof(tuple<int, int, i64>) + 6 * sizeof(pair<int, i64>));
    // Every mini-bucket consumes at least one factor before producing one.
    // Reusing those slots caps descriptor storage at the input factor count.
    const uint64_t slots = n + edges_orig.size();
    const uint64_t factor_bytes = slots * (sizeof(WmbFactor) + 3 * sizeof(int))
        + (uint64_t)n * (sizeof(vector<int>) + 24);
    if (graph_bytes + factor_bytes + (uint64_t)n * sizeof(SuffixStage) >= wmb_mem_cap) {
        res.aborted = res.hit_mem_limit = res.has_lb = true;
        res.best_x.assign(n, 0);
        res.ub = 0;
        res.lb = trivial_lb_int_128(n, lin_orig, edges_orig);
        return res;
    }

    vector<int> pos_of(n);
    for (int p = 0; p < n; ++p) pos_of[order[p]] = p;

    vector<i64> lin(n, 0);
    for (int p = 0; p < n; ++p) lin[p] = lin_orig[order[p]];

    vector<tuple<int, int, i64>> edges;
    edges.reserve(edges_orig.size());
    vector<vector<pair<int, i64>>> incoming(n);
    vector<vector<pair<int, i64>>> wadj(n);
    for (const auto& [u0, v0, w] : edges_orig) {
        if (w == 0) continue;
        int pu = pos_of[u0], pv = pos_of[v0];
        if (pu > pv) swap(pu, pv);
        edges.emplace_back(pu, pv, w);
        incoming[pv].emplace_back(pu, w);
        wadj[pu].emplace_back(pv, w);
        wadj[pv].emplace_back(pu, w);
    }

    auto eval_pos = [&](const vector<int>& xp) -> i128 {
        i128 acc = 0;
        for (int p = 0; p < n; ++p) if (xp[p]) acc += lin[p];
        for (const auto& [pu, pv, w] : edges) if (xp[pu] && xp[pv]) acc += w;
        return acc;
    };

    int fixed_p = zero_field_sym ? 0 : -1;

    // Compute fast initial primal incumbent + exact i128 trivial lower bound immediately so even
    // early WMB time/memory aborts still report valid primal and dual bounds (never -INF64!).
    vector<int> best_xp(n, 0);
    i128 best_ub = eval_pos(best_xp);
    if (timer.elapsed() < time_limit_s) {
        local_polish_1flip(n, lin, wadj, best_xp, best_ub, fixed_p, time_limit_s, &timer);
    }
    i128 triv_lb = trivial_lb_int_128(n, lin, edges);
    auto populate_partial = [&]() {
        res.ub = best_ub;
        res.lb = res.has_lb ? max(res.lb, triv_lb) : triv_lb;
        res.has_lb = true;
        res.best_x.assign(n, 0);
        for (int p = 0; p < n; ++p) res.best_x[order[p]] = best_xp[p];
    };

    auto stop_wmb = [&](bool timed_out) {
        res.aborted = true;
        res.hit_time_limit = timed_out;
        if (!timed_out) res.hit_mem_limit = true;
        res.wmb_s = t_wmb.elapsed();
        populate_partial();
        return std::move(res);
    };
    auto expired = [&](size_t iteration) {
        return (iteration & 16383) == 0 && timer.elapsed() >= time_limit_s;
    };

    vector<int> last_nbr(n, 0);
    for (int p = 0; p < n; ++p) last_nbr[p] = p;
    for (const auto& [pu, pv, w] : edges) last_nbr[pu] = max(last_nbr[pu], pv);

    // Preflight frontier storage in O(n) via diff array before allocating active_at!
    vector<vector<int>> active_at;
    int max_fw = 0;
    uint64_t sum_fw = 0;
    bool front_mem = false, front_time = false;
    if (!build_frontiers_budgeted(
            n, last_nbr, 16ULL, 64ULL, wmb_mem_cap - graph_bytes, time_limit_s, timer,
            active_at, max_fw, sum_fw, front_mem, front_time)) {
        return stop_wmb(front_time);
    }
    const uint64_t frontier_bytes = graph_bytes + sum_fw * 8ULL + (uint64_t)n * 32ULL;
    const uint64_t fixed_bytes = frontier_bytes + factor_bytes;
    if (fixed_bytes + (uint64_t)n * sizeof(SuffixStage) >= wmb_mem_cap) return stop_wmb(false);

    const bool use_wide_key = force_wide_key || (max_fw > 126);

    vector<WmbFactor> active_factors;
    active_factors.reserve(slots);
    vector<int> free_slots;
    free_slots.reserve(slots);
    vector<vector<int>> bkt(n);
    i128 c_const = 0;
    vector<SuffixStage> suffixes(n);
    uint64_t live_payload = 0;
    uint64_t suffix_store_bytes = suffixes.capacity() * sizeof(SuffixStage);

    auto add_factor = [&](vector<int> vs, vector<i128> vals) {
        if (vs.empty()) { c_const += vals[0]; return; }
        int fid;
        if (free_slots.empty()) {
            fid = (int)active_factors.size();
            active_factors.emplace_back();
        } else {
            fid = free_slots.back();
            free_slots.pop_back();
        }
        bkt[vs.back()].push_back(fid);
        active_factors[fid] = {std::move(vs), std::move(vals)};
        live_payload += active_factors[fid].payload_bytes();
    };

    for (int p = n - 1; p >= 0; --p) {
        if (timer.elapsed() >= time_limit_s) return stop_wmb(true);
        const uint64_t live_count = active_factors.size() - free_slots.size();
        // Reserve the complete snapshot before copying. Each retained term has
        // two vector descriptors, a bit-index buffer and its own table.
        const uint64_t snapshot_bytes = live_count * sizeof(SuffixStage::Term) + live_payload + 24;
        const uint64_t inputs = incoming[p].size() + (lin[p] != 0);
        const uint64_t incoming_bytes = inputs * (4 * sizeof(i128) + 2 * sizeof(int) + 48);
        const uint64_t live_bytes = fixed_bytes + live_payload + incoming_bytes;
        if (run_forward_dp && live_bytes + suffix_store_bytes + snapshot_bytes > wmb_mem_cap) {
            // Keep computing the WMB bound after dropping forward traceback.
            run_forward_dp = false;
            res.hit_mem_limit = true;
            vector<SuffixStage>().swap(suffixes);
            suffix_store_bytes = 0;
        }
        if (live_bytes > wmb_mem_cap) return stop_wmb(false);
        if (run_forward_dp) {
            SuffixStage& st = suffixes[p];
            st.const_term = c_const;
            st.terms.reserve(live_count);
            suffix_store_bytes += snapshot_bytes;
            const auto& front = active_at[p];
            for (int fid = 0; fid < (int)active_factors.size(); ++fid) {
                if (expired(fid)) return stop_wmb(true);
                if (active_factors[fid].vals.empty()) continue;
                const auto& fv = active_factors[fid].vars;
                vector<int> fbits;
                fbits.reserve(fv.size());
                for (int u : fv) {
                    int idx = (int)(lower_bound(front.begin(), front.end(), u) - front.begin());
                    fbits.push_back(idx);
                }
                st.terms.emplace_back(std::move(fbits), active_factors[fid].vals);
            }
        }

        if (lin[p] != 0) {
            add_factor({p}, {0, (i128)lin[p] * WMB_SCALE});
        }
        for (const auto& [u, w] : incoming[p]) {
            add_factor({u, p}, {0, 0, 0, (i128)w * WMB_SCALE});
        }

        auto fids = std::move(bkt[p]);
        if (fids.empty()) continue;

        sort(fids.begin(), fids.end(), [&](int a, int b) {
            return active_factors[a].vars.size() > active_factors[b].vars.size();
        });

        struct MiniBucket { vector<int> scope; vector<int> members; };
        vector<MiniBucket> mbs;

        for (int fid : fids) {
            vector<int> f_other;
            for (int u : active_factors[fid].vars) if (u != p) f_other.push_back(u);
            int best_mb = -1, best_ov = -1, best_new_sz = 1000000;
            for (int k = 0; k < (int)mbs.size(); ++k) {
                if (expired(k)) return stop_wmb(true);
                int ov = 0;
                for (int u : f_other) if (binary_search(mbs[k].scope.begin(), mbs[k].scope.end(), u)) ++ov;
                int usz = (int)mbs[k].scope.size() + (int)f_other.size() - ov;
                if (usz <= w_b && (ov > best_ov || (ov == best_ov && usz < best_new_sz))) {
                    best_ov = ov; best_new_sz = usz; best_mb = k;
                }
            }
            if (best_mb >= 0) {
                auto& sc = mbs[best_mb].scope;
                vector<int> merged;
                merged.reserve(sc.size() + f_other.size());
                set_union(sc.begin(), sc.end(), f_other.begin(), f_other.end(), back_inserter(merged));
                sc = std::move(merged);
                mbs[best_mb].members.push_back(fid);
            } else {
                mbs.push_back({std::move(f_other), {fid}});
            }
        }

        int r = (int)mbs.size();
        uint64_t step_tab_bytes = 0;
        bool step_mem_ok = true;
        for (int k = 0; k < r; ++k) {
            int d = (int)mbs[k].scope.size();
            if (d >= 30) { step_mem_ok = false; break; }
            // Account for simultaneous live input tabs[k] (2*2^d) AND output factor (2^d) + descriptor
            uint64_t tb_b = (3ULL << d) * sizeof(i128) + sizeof(WmbFactor) + 48
                          + mbs[k].scope.capacity() * sizeof(int);
            if (tb_b > wmb_mem_cap || step_tab_bytes > wmb_mem_cap - tb_b) { step_mem_ok = false; break; }
            step_tab_bytes += tb_b;
        }
        if (!step_mem_ok || fixed_bytes + live_payload + suffix_store_bytes + step_tab_bytes > wmb_mem_cap) {
            return stop_wmb(false);
        }

        vector<vector<i128>> tabs(r);
        for (int k = 0; k < r; ++k) {
            int d = (int)mbs[k].scope.size();
            size_t half = 1ULL << d;
            tabs[k].assign(half * 2, 0);
            for (int fid : mbs[k].members) {
                const auto& fv = active_factors[fid].vars;
                const auto& fvals = active_factors[fid].vals;
                int pb = (int)fv.size() - 1;
                int d_other = pb;
                vector<int> map_bit(d_other);
                for (int j = 0; j < d_other; ++j) {
                    map_bit[j] = (int)(lower_bound(mbs[k].scope.begin(), mbs[k].scope.end(), fv[j]) - mbs[k].scope.begin());
                }
                size_t pmask = (1ULL << pb);
                if (d_other == 0) {
                    i128 v0 = fvals[0], v1 = fvals[1];
                    for (size_t m = 0; m < half; ++m) {
                        if (expired(m)) return stop_wmb(true);
                        tabs[k][m] += v0;
                        tabs[k][m + half] += v1;
                    }
                } else if (d_other == 1) {
                    int sb = map_bit[0];
                    size_t smask = 1ULL << sb;
                    i128 a00 = fvals[0], a01 = fvals[1], a10 = fvals[2], a11 = fvals[3];
                    for (size_t m = 0; m < half; ++m) {
                        if (expired(m)) return stop_wmb(true);
                        if (m & smask) { tabs[k][m] += a01; tabs[k][m + half] += a11; }
                        else           { tabs[k][m] += a00; tabs[k][m + half] += a10; }
                    }
                } else {
                    vector<size_t> contrib(d, 0);
                    for (int j = 0; j < d_other; ++j) contrib[map_bit[j]] = (1ULL << j);
                    size_t fidx = 0;
                    tabs[k][0] += fvals[0];
                    tabs[k][half] += fvals[pmask];
                    for (size_t m = 1; m < half; ++m) {
                        if (expired(m - 1)) return stop_wmb(true);
                        int lsb = __builtin_ctzll(m);
                        fidx += contrib[lsb];
                        for (int b = 0; b < lsb; ++b) fidx -= contrib[b];
                        tabs[k][m] += fvals[fidx];
                        tabs[k][m + half] += fvals[fidx | pmask];
                    }
                }
            }
        }

        for (int fid : fids) {
            live_payload -= active_factors[fid].payload_bytes();
            active_factors[fid] = {};
            free_slots.push_back(fid);
        }

        if (r >= 2 && p != fixed_p) {
            vector<i128> m0(r, 0), m1(r, 0);
            i128 sum0 = 0, sum1 = 0;
            for (int k = 0; k < r; ++k) {
                size_t half = tabs[k].size() / 2;
                i128 mn0 = tabs[k][0], mn1 = tabs[k][half];
                for (size_t m = 1; m < half; ++m) {
                    if (expired(m - 1)) return stop_wmb(true);
                    if (tabs[k][m] < mn0) mn0 = tabs[k][m];
                    if (tabs[k][m + half] < mn1) mn1 = tabs[k][m + half];
                }
                m0[k] = mn0; m1[k] = mn1;
                sum0 += mn0; sum1 += mn1;
            }
            i128 avg0 = div_floor_i128(sum0, r), avg1 = div_floor_i128(sum1, r);
            i128 dsum0 = 0, dsum1 = 0;
            for (int k = 0; k < r; ++k) {
                i128 d0 = (k < r - 1) ? (avg0 - m0[k]) : (-dsum0);
                i128 d1 = (k < r - 1) ? (avg1 - m1[k]) : (-dsum1);
                if (k < r - 1) { dsum0 += d0; dsum1 += d1; }
                size_t half = tabs[k].size() / 2;
                for (size_t m = 0; m < half; ++m) {
                    if (expired(m)) return stop_wmb(true);
                    tabs[k][m] += d0;
                    tabs[k][m + half] += d1;
                }
            }

            unordered_map<int, vector<pair<int, int>>> shared_u;
            for (int k = 0; k < r; ++k)
                for (int j = 0; j < (int)mbs[k].scope.size(); ++j)
                    shared_u[mbs[k].scope[j]].emplace_back(k, j);
            for (const auto& [u, occs] : shared_u) {
                int cnt = (int)occs.size();
                if (cnt < 2) continue;
                vector<i128> mm(cnt * 4, 0);
                i128 s[4] = {0, 0, 0, 0};
                for (int idx = 0; idx < cnt; ++idx) {
                    int k = occs[idx].first, j = occs[idx].second;
                    size_t half = tabs[k].size() / 2, umask = 1ULL << j;
                    i128 mn[4]; bool init[4] = {false, false, false, false};
                    for (size_t m = 0; m < half; ++m) {
                        if (expired(m)) return stop_wmb(true);
                        int bu = (m & umask) ? 1 : 0;
                        i128 v0 = tabs[k][m], v1 = tabs[k][m + half];
                        if (!init[bu] || v0 < mn[bu]) { mn[bu] = v0; init[bu] = true; }
                        if (!init[2 + bu] || v1 < mn[2 + bu]) { mn[2 + bu] = v1; init[2 + bu] = true; }
                    }
                    for (int t = 0; t < 4; ++t) { mm[idx * 4 + t] = mn[t]; s[t] += mn[t]; }
                }
                i128 avg[4];
                for (int t = 0; t < 4; ++t) avg[t] = div_floor_i128(s[t], cnt);
                i128 dsum[4] = {0, 0, 0, 0};
                for (int idx = 0; idx < cnt; ++idx) {
                    i128 delta[4];
                    for (int t = 0; t < 4; ++t) {
                        if (idx < cnt - 1) { delta[t] = avg[t] - mm[idx * 4 + t]; dsum[t] += delta[t]; }
                        else delta[t] = -dsum[t];
                    }
                    int k = occs[idx].first, j = occs[idx].second;
                    size_t half = tabs[k].size() / 2, umask = 1ULL << j;
                    for (size_t m = 0; m < half; ++m) {
                        if (expired(m)) return stop_wmb(true);
                        int bu = (m & umask) ? 1 : 0;
                        tabs[k][m] += delta[bu];
                        tabs[k][m + half] += delta[2 + bu];
                    }
                }
            }
        }

        for (int k = 0; k < r; ++k) {
            size_t half = tabs[k].size() / 2;
            vector<i128> out(half);
            for (size_t m = 0; m < half; ++m) {
                if (expired(m)) return stop_wmb(true);
                out[m] = (p == fixed_p) ? tabs[k][m] : min(tabs[k][m], tabs[k][m + half]);
            }
            add_factor(std::move(mbs[k].scope), std::move(out));
        }
    }

    i128 lb0 = max(triv_lb, div_ceil_i128(c_const, WMB_SCALE));
    res.lb = lb0;
    res.has_lb = true;
    res.wmb_lb = lb0;
    res.has_wmb_lb = true;
    res.ran_wmb = true;
    res.wmb_s = t_wmb.elapsed();

    // Multi-start 1-flip polish for tight primal incumbent (respects time_limit_s)
    if (timer.elapsed() < time_limit_s) {
        vector<int> cand(n, 1);
        if (fixed_p >= 0) cand[fixed_p] = 0;
        i128 cobj = eval_pos(cand);
        local_polish_1flip(n, lin, wadj, cand, cobj, fixed_p, time_limit_s, &timer);
        if (cobj < best_ub) { best_ub = cobj; best_xp = cand; }

        uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (uint64_t)n;
        auto next_u64 = [&]() {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            return rng * 0x2545F4914F6CDD1DULL;
        };
        int n_starts = min(24, max(8, 2000 / max(1, n)));
        for (int r = 0; r < n_starts; ++r) {
            if (timer.elapsed() > time_limit_s) break;
            for (int p = 0; p < n; ++p) cand[p] = (p == fixed_p) ? 0 : (int)(next_u64() & 1);
            cobj = eval_pos(cand);
            local_polish_1flip(n, lin, wadj, cand, cobj, fixed_p, time_limit_s, &timer);
            if (cobj < best_ub) { best_ub = cobj; best_xp = cand; }
        }
    }

    if (run_forward_dp && !suffixes.empty() && mem_budget_bytes > suffix_store_bytes + fixed_bytes) {
        uint64_t fwd_mem = mem_budget_bytes - suffix_store_bytes - fixed_bytes;
        if (!use_wide_key) {
            run_forward_pruned_impl<u128, U128Hash>(
                n, 2, lin, incoming, wadj, active_at, suffixes, order, fixed_p,
                lb0, best_ub, best_xp, max_states, fwd_mem, time_limit_s, timer, res
            );
        } else {
            res.used_wide_key = true;
            size_t nwords = max<size_t>(1, (size_t)((max_fw + 63) / 64));
            run_forward_pruned_impl<WideKey, WideKeyHash>(
                n, nwords, lin, incoming, wadj, active_at, suffixes, order, fixed_p,
                lb0, best_ub, best_xp, max_states, fwd_mem, time_limit_s, timer, res
            );
        }
        return res;
    }

    res.ub = best_ub;
    res.lb = lb0;
    res.has_lb = true;
    res.solved = (lb0 >= best_ub);
    res.best_x.assign(n, 0);
    for (int p = 0; p < n; ++p) res.best_x[order[p]] = best_xp[p];
    return res;
}

static void print_usage(const char* prog) {
    cerr << "Usage: " << prog << " [OPTIONS]\n"
         << "  --mem-limit-mib <MiB>   Estimated input and solver storage per worker (excludes runtime and allocator overhead)\n"
         << "                          Default: 60% of available host/cgroup RAM / workers\n"
         << "  --time-limit-s <sec>    Cooperative per-problem deadline in seconds (default: 6.0)\n"
         << "  --workers <N>           Concurrent worker count for auto RAM division (default: 1)\n"
         << "  --threads <N>           OpenMP threads for Stage 3b dense frontier DP (default: 1)\n"
         << "  --ckpt-dir <dir>        Directory for Stage 3b disk-checkpointed traceback (default: $TMPDIR or /tmp)\n"
         << "  --ve-max-w <W>          Optional explicit Stage 3a VE width override (-1=auto, >=0=explicit cap)\n"
         << "  --dense-max-eff-w <W>   Optional explicit Stage 3b dense FDP effective-width override\n"
         << "  --pruned-max-fw <W>     Optional explicit Stage 4 pruned DP max frontier-width override\n"
         << "  --max-states <N>        Optional explicit Stage 4 max active states override\n"
         << "  --wmb-wb <W>            Optional explicit Stage 4 WMB mini-bucket width override\n"
         << "  --force-ckpt            Force Stage 3b disk-checkpointed traceback (for testing/diagnostics)\n"
         << "  --force-wide-key        Force Stage 4 WideKey path on small graphs (for testing/diagnostics)\n"
         << "  --help                  Show this message\n";
}

// ============================================================
// Main Persistent Worker Loop
// ============================================================

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    // Cache startup host/cgroup memory measurement once for reproducible per-worker budgets.
    (void)get_startup_mem();

    CliConfig cfg;
    const char* env_tmp = getenv("TMPDIR");
    cfg.ckpt_dir = (env_tmp && env_tmp[0] != '\0') ? string(env_tmp) : string("/tmp");

    for (int ai = 1; ai < argc; ++ai) {
        string a = argv[ai];
        auto need_val = [&](const string& flag) -> string {
            if (ai + 1 >= argc) {
                cerr << "ERROR: Missing value for " << flag << "\n";
                exit(1);
            }
            return string(argv[++ai]);
        };
        if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--mem-limit-mib") {
            string val = need_val(a);
            double v = 0.0;
            if (!parse_strict_finite_double(val, v) || v < 0.0 || v > MAX_MEM_LIMIT_MIB) {
                cerr << "ERROR: Invalid --mem-limit-mib value (expected finite value in [0, 1e9]): " << val << "\n";
                return 1;
            }
            cfg.mem_limit_mib = v;
            cfg.mem_explicit = (v > 0.0);
        } else if (a == "--time-limit-s") {
            string val = need_val(a);
            double v = 0.0;
            if (!parse_strict_finite_double(val, v) || v <= 0.0 || v > 1.0e9) {
                cerr << "ERROR: Invalid --time-limit-s value (expected finite value > 0): " << val << "\n";
                return 1;
            }
            cfg.time_limit_s = v;
            cfg.time_explicit = true;
        } else if (a == "--workers") {
            string val = need_val(a);
            int v = 0;
            if (!parse_strict_int(val, v) || v < 1) {
                cerr << "ERROR: Invalid --workers value (expected integer >= 1): " << val << "\n";
                return 1;
            }
            cfg.workers = v;
        } else if (a == "--threads") {
            string val = need_val(a);
            int v = 0;
            if (!parse_strict_int(val, v) || v < 1) {
                cerr << "ERROR: Invalid --threads value (expected integer >= 1): " << val << "\n";
                return 1;
            }
            cfg.threads = v;
        } else if (a == "--ckpt-dir") {
            cfg.ckpt_dir = need_val(a);
        } else if (a == "--ve-max-w") {
            string val = need_val(a);
            int v = 0;
            if (!parse_strict_int(val, v) || v < -1) {
                cerr << "ERROR: Invalid --ve-max-w value: " << val << "\n";
                return 1;
            }
            cfg.ve_max_w = v;
        } else if (a == "--dense-max-eff-w") {
            string val = need_val(a);
            int v = 0;
            if (!parse_strict_int(val, v) || v < -1) {
                cerr << "ERROR: Invalid --dense-max-eff-w value: " << val << "\n";
                return 1;
            }
            cfg.dense_max_eff_w = v;
        } else if (a == "--pruned-max-fw") {
            string val = need_val(a);
            int v = 0;
            if (!parse_strict_int(val, v) || v < -1) {
                cerr << "ERROR: Invalid --pruned-max-fw value: " << val << "\n";
                return 1;
            }
            cfg.pruned_max_fw = v;
        } else if (a == "--max-states") {
            string val = need_val(a);
            uint64_t v = 0;
            if (!parse_strict_u64(val, v)) {
                cerr << "ERROR: Invalid --max-states value (expected non-negative integer): " << val << "\n";
                return 1;
            }
            cfg.max_states = v;
        } else if (a == "--wmb-wb") {
            string val = need_val(a);
            int v = 0;
            if (!parse_strict_int(val, v) || v < -1) {
                cerr << "ERROR: Invalid --wmb-wb value: " << val << "\n";
                return 1;
            }
            cfg.wmb_wb = v;
        } else if (a == "--force-ckpt") {
            cfg.force_ckpt = true;
        } else if (a == "--force-wide-key") {
            cfg.force_wide_key = true;
        } else {
            cerr << "ERROR: Unknown option: " << a << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

#ifdef _OPENMP
    omp_set_num_threads(cfg.threads);
#endif

    string tok;
    while (cin >> tok) {
        if (tok == "QUIT") break;
        if (tok != "PROBLEM" && tok != "PROBLEM_BUDGET") {
            cerr << "ERROR: Unexpected protocol token: " << tok << "\n";
            return 1;
        }

        int n = 0, m = 0, is_exact_int = 1;
        int stdin_ve_w = -1, stdin_pruned_fw = -1, stdin_wmb_wb = -1;
        uint64_t stdin_max_states = 0;
        double stdin_time_s = 0.0;
        double prob_mem_mib = 0.0;

        if (tok == "PROBLEM") {
            string s_ms, s_tl;
            if (!(cin >> n >> m >> is_exact_int >> stdin_ve_w >> stdin_pruned_fw >> stdin_wmb_wb >> s_ms >> s_tl)) {
                cerr << "ERROR: Malformed PROBLEM header\n";
                return 1;
            }
            if (!parse_strict_u64(s_ms, stdin_max_states) || !parse_strict_finite_double(s_tl, stdin_time_s) || stdin_time_s < 0.0) {
                cerr << "ERROR: Invalid numeric parameter in PROBLEM header\n";
                return 1;
            }
        } else {
            // PROBLEM_BUDGET <n> <m> <is_exact_int> <mem_limit_mib> <time_limit_s>
            string s_mem, s_tl;
            if (!(cin >> n >> m >> is_exact_int >> s_mem >> s_tl)) {
                cerr << "ERROR: Malformed PROBLEM_BUDGET header\n";
                return 1;
            }
            if (!parse_strict_finite_double(s_mem, prob_mem_mib) || prob_mem_mib < 0.0 ||
                !parse_strict_finite_double(s_tl, stdin_time_s) || stdin_time_s < 0.0) {
                cerr << "ERROR: Invalid numeric parameter in PROBLEM_BUDGET header\n";
                return 1;
            }
        }
        if (n < 0 || m < 0 || (is_exact_int != 0 && is_exact_int != 1)) {
            cerr << "ERROR: Invalid problem dimensions/flags\n";
            return 1;
        }

        ActiveBudgets B = derive_active_budgets(
            cfg, prob_mem_mib, stdin_ve_w, stdin_pruned_fw, stdin_wmb_wb, stdin_max_states, stdin_time_s
        );

        // The merge map, edge list and adjacency coexist while loading. When the
        // declared graph cannot fit, validate and bound the stream without storing
        // it. The persistent worker must consume it before reading another header.
        const uint64_t input_bytes = (uint64_t)n * 128
            + (uint64_t)m * (is_exact_int ? 112 : 144);
        const bool stream_only = input_bytes > B.mem_bytes;
        const int loaded_n = stream_only ? 0 : n;
        i128 input_lb_i = 0;
        double input_lb_d = 0.0;
        vector<i64> lin_i(is_exact_int ? loaded_n : 0);
        vector<double> lin_d(is_exact_int ? 0 : loaded_n);
        vector<vector<double>> vertex_terms;
        bool inexact_merge = false;
        bool input_error = false;
        bool float_overflow = false;
        if (is_exact_int) {
            for (int i = 0; i < n; ++i) {
                string wtok;
                if (!(cin >> wtok)) {
                    cerr << "ERROR: Unexpected EOF reading linear term " << i << "\n";
                    return 1;
                }
                i64 w = 0;
                if (!parse_strict_i64(wtok, w)) input_error = true;
                else if (stream_only) input_lb_i += min<i64>(0, w);
                else lin_i[i] = w;
            }
        } else {
            vertex_terms.resize(loaded_n);
            for (int i = 0; i < n; ++i) {
                string wtok;
                if (!(cin >> wtok)) {
                    cerr << "ERROR: Unexpected EOF reading linear term " << i << "\n";
                    return 1;
                }
                double w = 0;
                if (!parse_strict_double_any(wtok, w)) {
                    input_error = true;
                } else if (!isfinite(w)) {
                    float_overflow = true;
                } else if (stream_only) {
                    if (w < 0) input_lb_d = add_down_f64(input_lb_d, w);
                } else if (w != 0.0) {
                    vertex_terms[i].push_back(w);
                }
            }
        }

        vector<tuple<int, int, i64>> edges_i;
        vector<tuple<int, int, double>> edges_d;
        vector<vector<int>> adj(loaded_n);
        bool int_overflow = false;
        if (is_exact_int) {
            vector<i128> lin128(lin_i.begin(), lin_i.end());
            map<pair<int, int>, i128> merged_i;
            for (int k = 0; k < m; ++k) {
                string utok, vtok, wtok;
                if (!(cin >> utok >> vtok >> wtok)) {
                    cerr << "ERROR: Unexpected EOF reading edge " << k << "\n";
                    return 1;
                }
                int u = 0, v = 0;
                i64 w = 0;
                if (!parse_strict_int(utok, u) || !parse_strict_int(vtok, v) || !parse_strict_i64(wtok, w) ||
                    u < 0 || u >= n || v < 0 || v >= n) {
                    input_error = true;
                    continue;
                }
                if (input_error || w == 0) continue;
                if (stream_only) { input_lb_i += min<i64>(0, w); continue; }
                if (u == v) {
                    lin128[u] += w;
                    continue;
                }
                if (u > v) swap(u, v);
                merged_i[{u, v}] += w;
            }
            if (input_error) {
                cout << "{\"status\":\"ERROR_INPUT\",\"n\":" << n << ",\"m\":0"
                     << ",\"n_comp\":0,\"n_iso\":0,\"max_comp_n\":0,"
                     << "\"dg\":0,\"md_w\":0,\"mf_w\":0,\"fw\":0,\"is_thin\":false,\"any_thin\":false,\"zero_field\":false,"
                     << "\"hub_fixed\":0,\"ve_comps\":0,\"dense_comps\":0,\"pruned_comps\":0,\"bound_comps\":0,\"skip_comps\":0,"
                     << "\"peak_states\":0,\"dp_s\":0.0,\"wmb_s\":0.0,\"exact_int\":true"
                     << ",\"obj\":null,\"lb\":null,\"x\":null}\n" << flush;
                continue;
            }
            constexpr i128 SAFE_LIM = (i128)numeric_limits<i64>::max() / 3;
            i128 total_abs = 0;
            for (int i = 0; i < loaded_n; ++i) {
                i128 a = (lin128[i] < 0) ? -lin128[i] : lin128[i];
                if (a > SAFE_LIM) int_overflow = true;
                total_abs += a;
                lin_i[i] = (i64)lin128[i];
            }
            edges_i.reserve(merged_i.size());
            for (const auto& [uv, w128] : merged_i) {
                if (w128 == 0) continue;
                i128 a = (w128 < 0) ? -w128 : w128;
                if (a > SAFE_LIM) int_overflow = true;
                total_abs += a;
                int u = uv.first, v = uv.second;
                edges_i.emplace_back(u, v, (i64)w128);
                adj[u].push_back(v);
                adj[v].push_back(u);
            }
            if (total_abs > SAFE_LIM) int_overflow = true;
            if (int_overflow) {
                cout << "{\"status\":\"ERROR_OVERFLOW\",\"n\":" << n << ",\"m\":" << edges_i.size()
                     << ",\"n_comp\":0,\"n_iso\":0,\"max_comp_n\":0,"
                     << "\"dg\":0,\"md_w\":0,\"mf_w\":0,\"fw\":0,\"is_thin\":false,\"any_thin\":false,\"zero_field\":false,"
                     << "\"hub_fixed\":0,\"ve_comps\":0,\"dense_comps\":0,\"pruned_comps\":0,\"bound_comps\":0,\"skip_comps\":0,"
                     << "\"peak_states\":0,\"dp_s\":0.0,\"wmb_s\":0.0,\"exact_int\":true"
                     << ",\"obj\":null,\"lb\":null,\"x\":null}\n" << flush;
                continue;
            }
        } else {
            map<pair<int, int>, vector<double>> merged_terms_d;
            for (int k = 0; k < m; ++k) {
                string utok, vtok, wtok;
                if (!(cin >> utok >> vtok >> wtok)) {
                    cerr << "ERROR: Unexpected EOF reading edge " << k << "\n";
                    return 1;
                }
                int u = 0, v = 0;
                double w = 0.0;
                if (!parse_strict_int(utok, u) || !parse_strict_int(vtok, v) || !parse_strict_double_any(wtok, w) ||
                    u < 0 || u >= n || v < 0 || v >= n) {
                    input_error = true;
                    continue;
                }
                if (!isfinite(w)) {
                    float_overflow = true;
                    continue;
                }
                if (input_error || float_overflow || w == 0.0) continue;
                if (stream_only) {
                    if (w < 0) input_lb_d = add_down_f64(input_lb_d, w);
                    continue;
                }
                if (u == v) {
                    vertex_terms[u].push_back(w);
                    continue;
                }
                if (u > v) swap(u, v);
                merged_terms_d[{u, v}].push_back(w);
            }
            if (input_error) {
                cout << "{\"status\":\"ERROR_INPUT\",\"n\":" << n << ",\"m\":0"
                     << ",\"n_comp\":0,\"n_iso\":0,\"max_comp_n\":0,"
                     << "\"dg\":0,\"md_w\":0,\"mf_w\":0,\"fw\":0,\"is_thin\":false,\"any_thin\":false,\"zero_field\":false,"
                     << "\"hub_fixed\":0,\"ve_comps\":0,\"dense_comps\":0,\"pruned_comps\":0,\"bound_comps\":0,\"skip_comps\":0,"
                     << "\"peak_states\":0,\"dp_s\":0.0,\"wmb_s\":0.0,\"exact_int\":false"
                     << ",\"obj\":null,\"lb\":null,\"x\":null}\n" << flush;
                continue;
            }
            long double total_abs_d = 0.0L;
            if (!isfinite(input_lb_d)) float_overflow = true;
            for (int i = 0; i < loaded_n && !float_overflow; ++i) {
                if (!vertex_terms[i].empty()) {
                    bool ex = true, ov = false;
                    lin_d[i] = exact_expand_sum(vertex_terms[i], ex, ov);
                    if (ov || !isfinite(lin_d[i])) float_overflow = true;
                    if (!ex) inexact_merge = true;
                } else {
                    lin_d[i] = 0.0;
                }
                total_abs_d += fabs(lin_d[i]);
                if (total_abs_d > numeric_limits<double>::max()) float_overflow = true;
            }
            edges_d.reserve(merged_terms_d.size());
            for (const auto& [uv, terms] : merged_terms_d) {
                if (float_overflow) break;
                bool ex = true, ov = false;
                double w = exact_expand_sum(terms, ex, ov);
                if (ov || !isfinite(w)) {
                    float_overflow = true;
                    break;
                }
                int u = uv.first, v = uv.second;
                if (!ex) inexact_merge = true;
                if (w == 0.0) continue;
                total_abs_d += fabs(w);
                if (total_abs_d > numeric_limits<double>::max()) {
                    float_overflow = true;
                    break;
                }
                edges_d.emplace_back(u, v, w);
                adj[u].push_back(v);
                adj[v].push_back(u);
            }
            // Every downstream stage uses one binary64 coefficient per pair.
            // A rounded merge would change the problem before optimization.
            if (float_overflow || inexact_merge) {
                const char* error = float_overflow ? "ERROR_OVERFLOW" : "ERROR_INEXACT_MERGE";
                cout << "{\"status\":\"" << error << "\",\"n\":" << n << ",\"m\":" << edges_d.size()
                     << ",\"n_comp\":0,\"n_iso\":0,\"max_comp_n\":0,"
                     << "\"dg\":0,\"md_w\":0,\"mf_w\":0,\"fw\":0,\"is_thin\":false,\"any_thin\":false,\"zero_field\":false,"
                     << "\"hub_fixed\":0,\"ve_comps\":0,\"dense_comps\":0,\"pruned_comps\":0,\"bound_comps\":0,\"skip_comps\":0,"
                     << "\"peak_states\":0,\"dp_s\":0.0,\"wmb_s\":0.0,\"exact_int\":false"
                     << ",\"obj\":null,\"lb\":null,\"x\":null}\n" << flush;
                continue;
            }
        }

        if (stream_only) {
            // The sum of negative terms bounds the original objective even
            // with parallel edges or self-loops. All zeros is always feasible.
            cout << "{\"status\":\"MEM_LIMIT\",\"n\":" << n << ",\"m\":" << m
                 << ",\"n_comp\":0,\"n_iso\":0,\"max_comp_n\":0,"
                 << "\"dg\":0,\"md_w\":0,\"mf_w\":0,\"fw\":0,\"is_thin\":false,\"any_thin\":false,\"zero_field\":false,"
                 << "\"hub_fixed\":0,\"ve_comps\":0,\"dense_comps\":0,\"pruned_comps\":0,\"bound_comps\":0,\"skip_comps\":0,"
                 << "\"peak_states\":0,\"scatter_steps\":0,\"parallel_gather_steps\":0,\"dp_s\":0,\"wmb_s\":0"
                 << ",\"exact_int\":" << (is_exact_int ? "true" : "false")
                 << ",\"mem_limit_mib\":" << B.mem_limit_mib << ",\"mem_source\":\"" << B.mem_source << "\""
                 << ",\"time_limit_s\":" << B.time_limit_s
                 << ",\"derived_ve_max_w\":" << B.ve_max_w
                 << ",\"derived_dense_max_eff_w\":" << B.dense_max_eff_w
                 << ",\"derived_wmb_wb\":" << B.wmb_wb << ",\"derived_max_states\":" << B.max_states
                 << ",\"hit_mem_limit\":true,\"hit_time_limit\":false,\"used_disk_ckpt\":false,\"used_wide_key\":false"
                 << ",\"obj\":0,\"lb\":";
            if (is_exact_int) cout << i128_to_string(input_lb_i);
            else cout << defaultfloat << setprecision(17) << input_lb_d;
            cout << ",\"x\":\"";
            for (int i = 0; i < n; ++i) cout << '0';
            cout << "\"}\n" << flush;
            continue;
        }

        Timer total_timer;

        if (n == 0) {
            cout << "{\"status\":\"OPTIMAL_EMPTY\",\"n\":0,\"m\":0,\"n_comp\":0,\"n_iso\":0,\"max_comp_n\":0,"
                 << "\"dg\":0,\"md_w\":0,\"mf_w\":0,\"fw\":0,\"is_thin\":false,\"any_thin\":false,\"zero_field\":true,"
                 << "\"hub_fixed\":0,\"ve_comps\":0,\"dense_comps\":0,\"pruned_comps\":0,\"bound_comps\":0,\"skip_comps\":0,"
                 << "\"peak_states\":0,\"dp_s\":0.0,\"wmb_s\":0.0,\"exact_int\":" << (is_exact_int ? "true" : "false")
                 << ",\"mem_limit_mib\":" << fixed << setprecision(2) << B.mem_limit_mib
                 << ",\"time_limit_s\":" << fixed << setprecision(3) << B.time_limit_s
                 << ",\"hit_mem_limit\":false,\"hit_time_limit\":false,\"used_disk_ckpt\":false"
                 << ",\"obj\":0,\"lb\":0,\"x\":\"\"}\n" << flush;
            continue;
        }

        // Exact zero-field master-node / hub gauge breaking BEFORE component decomposition!
        vector<char> hub_fixed_v(n, 0);
        int hub_fixed_cnt = 0;
        {
            // Compute fields once on the merged graph. Cancelled edges cannot
            // introduce vertices outside the component being tested.
            vector<i128> field_i;
            if (is_exact_int) {
                field_i.resize(n);
                for (int u = 0; u < n; ++u) field_i[u] = (i128)2 * lin_i[u];
                for (const auto& [u, v, w] : edges_i) {
                    field_i[u] += w;
                    field_i[v] += w;
                }
            } else {
                for (int u = 0; u < n; ++u) {
                    vertex_terms[u].clear();
                    if (lin_d[u] != 0) vertex_terms[u].push_back(2 * lin_d[u]);
                }
                for (const auto& [u, v, w] : edges_d) {
                    vertex_terms[u].push_back(w);
                    vertex_terms[v].push_back(w);
                }
            }
            vector<int> init_cid(n, -1);
            for (int i = 0; i < n; ++i) {
                if (adj[i].empty() || init_cid[i] != -1) continue;
                vector<int> cv;
                queue<int> q;
                init_cid[i] = 1; q.push(i);
                while (!q.empty()) {
                    int u = q.front(); q.pop();
                    cv.push_back(u);
                    for (int v : adj[u]) if (init_cid[v] == -1) { init_cid[v] = 1; q.push(v); }
                }
                int nc = (int)cv.size();
                if (nc < 10) continue;
                int v_star = cv[0], max_deg = (int)adj[cv[0]].size();
                long long sum_deg = 0;
                for (int u : cv) {
                    int du = (int)adj[u].size();
                    sum_deg += du;
                    if (du > max_deg) { max_deg = du; v_star = u; }
                }
                double avg_deg = (double)sum_deg / nc;
                if (max_deg < 8 || (double)max_deg < 2.0 * avg_deg) continue;

                if (all_of(cv.begin(), cv.end(), [&](int u) {
                    return is_exact_int ? field_i[u] == 0 : exact_double_sum_is_zero(vertex_terms[u]);
                })) {
                    hub_fixed_v[v_star] = 1;
                    ++hub_fixed_cnt;
                }
            }
        }

        vector<vector<double>>().swap(vertex_terms);

        // Peel hubs in place. Keep the original coefficients for fallback bounds.
        if (hub_fixed_cnt) {
            for (auto& nb : adj) {
                nb.erase(remove_if(nb.begin(), nb.end(), [&](int v) { return hub_fixed_v[v]; }), nb.end());
            }
        }

        // Connected components on the hub-peeled graph
        vector<int> comp_id(n, -1);
        vector<vector<int>> comps;
        vector<int> x_sol(n, 0);
        i128 obj_iso_i = 0;
        double obj_iso_d = 0.0;
        int n_iso = 0;

        for (int i = 0; i < n; ++i) {
            if (hub_fixed_v[i]) {
                x_sol[i] = 0;
                continue;
            }
            if (adj[i].empty()) {
                ++n_iso;
                if (is_exact_int) {
                    if (lin_i[i] < 0) { x_sol[i] = 1; obj_iso_i += lin_i[i]; }
                } else {
                    if (lin_d[i] < 0.0) { x_sol[i] = 1; obj_iso_d += lin_d[i]; }
                }
                continue;
            }
            if (comp_id[i] != -1) continue;
            int cid = (int)comps.size();
            comps.emplace_back();
            queue<int> q;
            comp_id[i] = cid; q.push(i);
            while (!q.empty()) {
                int u = q.front(); q.pop();
                comps[cid].push_back(u);
                for (int v : adj[u]) if (comp_id[v] == -1) { comp_id[v] = cid; q.push(v); }
            }
            sort(comps[cid].begin(), comps[cid].end());
        }

        int C = (int)comps.size();
        vector<int> local_idx(n, -1);
        for (int c = 0; c < C; ++c)
            for (int j = 0; j < (int)comps[c].size(); ++j) local_idx[comps[c][j]] = j;

        vector<vector<tuple<int, int, i64>>> comp_edges_i(is_exact_int ? C : 0);
        vector<vector<tuple<int, int, double>>> comp_edges_d(is_exact_int ? 0 : C);
        if (is_exact_int) {
            for (const auto& [u, v, w] : edges_i) {
                if (hub_fixed_v[u] || hub_fixed_v[v]) continue;
                int c = comp_id[u];
                comp_edges_i[c].emplace_back(local_idx[u], local_idx[v], w);
            }
        } else {
            for (const auto& [u, v, w] : edges_d) {
                if (hub_fixed_v[u] || hub_fixed_v[v]) continue;
                int c = comp_id[u];
                comp_edges_d[c].emplace_back(local_idx[u], local_idx[v], w);
            }
        }

        int max_comp_n = 0, max_dg = 0, max_md_w = 0, max_mf_w = 0, max_fw = 0;
        bool any_thin = false, all_thin = (C > 0), all_zero_field = true;
        int ve_comps = 0, dense_comps = 0, pruned_comps = 0, bound_comps = 0, skip_comps = 0;
        uint64_t peak_states = 0;
        uint64_t total_scatter_steps = 0;
        uint64_t total_parallel_gather_steps = 0;
        double total_wmb_s = 0.0;
        bool any_hit_mem = false;
        bool any_hit_time = false;
        bool any_used_ckpt = false;
        bool any_used_wide_key = false;

        bool all_optimal = true;
        bool all_have_lb = true;
        i128 total_obj_i = obj_iso_i, total_lb_i = obj_iso_i;
        double total_obj_d = obj_iso_d, total_lb_d = 0.0;
        if (!is_exact_int) {
            for (int i = 0; i < n; ++i) {
                if (!hub_fixed_v[i] && adj[i].empty() && lin_d[i] < 0.0) {
                    total_lb_d = add_down_f64(total_lb_d, lin_d[i]);
                }
            }
        }

        vector<vector<int>>().swap(adj);
        vector<int>().swap(comp_id);
        vector<int>().swap(local_idx);

        vector<int> comp_order(C);
        // The graph and all component lists stay live while each kernel runs.
        // Charge vector capacities, including unfilled slots after growth.
        auto storage = [](const auto& v) -> uint64_t {
            return v.capacity() * sizeof(v[0]);
        };
        uint64_t retained = storage(lin_i) + storage(lin_d) + storage(edges_i) + storage(edges_d)
            + storage(hub_fixed_v) + storage(x_sol) + storage(comps) + storage(comp_order)
            + storage(comp_edges_i) + storage(comp_edges_d);
        for (int c = 0; c < C; ++c) {
            retained += storage(comps[c]) + (is_exact_int ? storage(comp_edges_i[c]) : storage(comp_edges_d[c]));
        }
        B.stage_mem_bytes = min(B.stage_mem_bytes, B.mem_bytes - min(retained, B.mem_bytes));
        B.ve_mem_bytes = B.dense_mem_bytes = B.stage4_mem_bytes = B.stage_mem_bytes;
        iota(comp_order.begin(), comp_order.end(), 0);
        sort(comp_order.begin(), comp_order.end(), [&](int a, int b) {
            return comps[a].size() < comps[b].size();
        });

        auto fallback_component_bounds = [&](int c, bool has_tighter_lb = false, i128 tighter_lb_i = 0) {
            int nc = (int)comps[c].size();
            if (is_exact_int) {
                vector<i64> clin(nc);
                for (int j = 0; j < nc; ++j) clin[j] = lin_i[comps[c][j]];
                vector<int> cx(nc, 0);
                i128 cobj = 0;
                if (total_timer.elapsed() < B.time_limit_s) {
                    vector<vector<pair<int, i64>>> wadj(nc);
                    for (const auto& [u, v, w] : comp_edges_i[c]) {
                        wadj[u].emplace_back(v, w);
                        wadj[v].emplace_back(u, w);
                    }
                    local_polish_1flip(nc, clin, wadj, cx, cobj, -1, B.time_limit_s, &total_timer);
                }
                i128 clb = trivial_lb_int_128(nc, clin, comp_edges_i[c]);
                if (has_tighter_lb && tighter_lb_i > clb) clb = tighter_lb_i;
                for (int j = 0; j < nc; ++j) x_sol[comps[c][j]] = cx[j];
                total_obj_i += cobj;
                total_lb_i += clb;
            } else {
                // This component contributes zero to the incumbent.
                for (int u : comps[c]) x_sol[u] = 0;
            }
        };

        try {
            for (int c : comp_order) {
                int nc = (int)comps[c].size();
                max_comp_n = max(max_comp_n, nc);

                vector<vector<int>> cadj(nc);
                if (is_exact_int) {
                    for (const auto& [u, v, w] : comp_edges_i[c]) { cadj[u].push_back(v); cadj[v].push_back(u); }
                } else {
                    for (const auto& [u, v, w] : comp_edges_d[c]) { cadj[u].push_back(v); cadj[v].push_back(u); }
                }

                bool comp_zf = false;
                bool comp_i64_safe = true;
                if (is_exact_int) {
                    comp_zf = true;
                    vector<i128> h(nc, 0);
                    i128 comp_abs = 0;
                    for (int j = 0; j < nc; ++j) {
                        i64 lv = lin_i[comps[c][j]];
                        h[j] = (i128)2 * lv;
                        comp_abs += (lv < 0) ? -(i128)lv : (i128)lv;
                    }
                    for (const auto& [u, v, w] : comp_edges_i[c]) {
                        h[u] += w; h[v] += w;
                        comp_abs += (w < 0) ? -(i128)w : (i128)w;
                    }
                    for (int j = 0; j < nc; ++j) if (h[j] != 0) { comp_zf = false; break; }
                    i128 safe_lim = (i128)numeric_limits<i64>::max() - 16;
                    if (comp_zf) safe_lim /= 2;
                    comp_i64_safe = (comp_abs <= safe_lim);
                }
                if (!comp_zf) all_zero_field = false;

                bool comp_hit_mem = false;
                bool comp_hit_time = false;
                bool comp_has_cert_lb = false;
                i128 comp_cert_lb = 0;

                if (B.stage_mem_bytes == 0ULL) {
                    comp_hit_mem = true;
                    ++skip_comps;
                    all_optimal = false;
                    any_hit_mem = true;
                    fallback_component_bounds(c);
                    continue;
                }
                if (total_timer.elapsed() >= B.time_limit_s) {
                    comp_hit_time = true;
                    ++skip_comps;
                    all_optimal = false;
                    any_hit_time = true;
                    fallback_component_bounds(c);
                    continue;
                }

                int dg = compute_degeneracy(nc, cadj);
                max_dg = max(max_dg, dg);

                vector<int> tl_order;
                int tl_fw = nc;
                bool is_thin = detect_thin_levels(nc, cadj, tl_order, tl_fw, B.time_limit_s, total_timer);
                if (is_thin) any_thin = true;
                else all_thin = false;

                // Stage 2: Budget-scaled ordering (no hardcoded nc cutoffs)
                int md_w = dg, mf_w = dg;
                ElimPlan mf_plan;
                bool ord_hit_mem_cutoff = false;
                bool ord_hit_time = false;

                double rem_for_ord = max(0.0, B.time_limit_s - total_timer.elapsed());
                if (rem_for_ord <= 0.0) {
                    comp_hit_time = true;
                    ord_hit_time = true;
                    mf_plan.aborted = true;
                    mf_plan.width = dg;
                } else if (dg <= B.dg_skip) {
                    double md_cap = min(B.ord_md_time_s, rem_for_ord * 0.45);
                    auto md_plan = compute_elim_order(nc, cadj, false, B.width_abort, md_cap, B.stage_mem_bytes);
                    md_w = md_plan.aborted ? max(md_plan.width, B.width_abort + 1) : md_plan.width;
                    double rem_after_md = max(0.0, B.time_limit_s - total_timer.elapsed());
                    if (rem_after_md > 0.0 && !md_plan.hit_mem_limit && md_plan.width <= B.width_abort) {
                        double mf_cap = min(B.ord_mf_time_s, rem_after_md * 0.55);
                        mf_plan = compute_elim_order(nc, cadj, true, B.width_abort, mf_cap, B.stage_mem_bytes);
                        mf_w = mf_plan.aborted ? max(mf_plan.width, B.width_abort + 1) : mf_plan.width;
                        if (mf_plan.aborted && !md_plan.aborted) {
                            mf_plan = std::move(md_plan);
                            mf_w = md_w;
                        }
                    } else {
                        mf_plan = std::move(md_plan);
                        mf_w = md_w;
                    }
                    if (mf_plan.aborted) {
                        if (mf_plan.hit_mem_limit || mf_plan.width > B.width_abort) ord_hit_mem_cutoff = true;
                        else ord_hit_time = true;
                    }
                } else {
                    md_w = dg; mf_w = dg;
                    mf_plan.aborted = true;
                    mf_plan.width = dg;
                    ord_hit_mem_cutoff = true;
                }
                max_md_w = max(max_md_w, md_w);
                max_mf_w = max(max_mf_w, mf_w);

                vector<int> best_forder;
                int best_fw = nc;
                if (is_thin && tl_fw < best_fw) { best_fw = tl_fw; best_forder = tl_order; }
                if (!mf_plan.order.empty() && (int)mf_plan.order.size() == nc) {
                    int fw1 = compute_frontier_width(nc, cadj, mf_plan.order);
                    if (fw1 < best_fw) { best_fw = fw1; best_forder = mf_plan.order; }
                    vector<int> rev = mf_plan.order;
                    reverse(rev.begin(), rev.end());
                    int fw2 = compute_frontier_width(nc, cadj, rev);
                    if (fw2 < best_fw) { best_fw = fw2; best_forder = std::move(rev); }
                }
                {
                    double rem_rcm = max(0.0, B.time_limit_s - total_timer.elapsed());
                    if (rem_rcm > 0.0) {
                        bool rcm_to = false;
                        auto rcm = compute_rcm_order(nc, cadj, min(B.ord_rcm_time_s, rem_rcm * 0.35), rcm_to);
                        if (!rcm_to && (int)rcm.size() == nc) {
                            int fw3 = compute_frontier_width(nc, cadj, rcm);
                            if (fw3 < best_fw) { best_fw = fw3; best_forder = std::move(rcm); }
                        }
                    }
                }
                // Always fall back to identity ordering so Stages 3b/4 are never left without an order
                if (best_forder.empty()) {
                    best_forder.resize(nc);
                    iota(best_forder.begin(), best_forder.end(), 0);
                    best_fw = compute_frontier_width(nc, cadj, best_forder);
                }
                max_fw = max(max_fw, best_fw);

                // Stage 3a: Exact Min-Fill Variable Elimination (memory-budget driven!)
                bool comp_done = false;
                bool comp_solved = false;
                bool ve_mem_hit = false;
                // Degeneracy and the completed prefix both lower-bound the
                // elimination width, even when ordering ran out of time.
                const bool ve_width_exceeded = max(dg, mf_plan.width) > B.ve_max_w;
                bool can_run_ve_order = !ve_width_exceeded && (!mf_plan.aborted ||
                    (ord_hit_time && !ord_hit_mem_cutoff && (int)mf_plan.order.size() == nc));
                if (can_run_ve_order && (!is_exact_int || comp_i64_safe) && total_timer.elapsed() < B.time_limit_s) {
                    // Traceback needs one byte per entry. For an incomplete
                    // plan the kernel checks actual scopes and bytes as it runs.
                    if (mf_plan.aborted || mf_plan.total_entries <= B.ve_mem_bytes) {
                        if (is_exact_int) {
                            vector<i64> clin(nc);
                            for (int j = 0; j < nc; ++j) clin[j] = lin_i[comps[c][j]];
                            auto ve = run_exact_ve<i64>(
                                nc, clin, comp_edges_i[c], mf_plan.order, B, total_timer
                            );
                            if (ve.ok && eval_qubo_int_128(nc, clin, comp_edges_i[c], ve.x) == (i128)ve.opt) {
                                for (int j = 0; j < nc; ++j) x_sol[comps[c][j]] = ve.x[j];
                                total_obj_i += ve.opt; total_lb_i += ve.opt;
                                peak_states = max(peak_states, ve.peak_entries);
                                ++ve_comps; comp_done = true; comp_solved = true;
                            } else {
                                if (ve.hit_mem_limit) ve_mem_hit = true;
                                if (ve.hit_time_limit) comp_hit_time = true;
                            }
                        } else {
                            vector<double> clin(nc);
                            for (int j = 0; j < nc; ++j) clin[j] = lin_d[comps[c][j]];
                            auto ve = run_exact_ve<double>(
                                nc, clin, comp_edges_d[c], mf_plan.order, B, total_timer
                            );
                            if (ve.ok) {
                                for (int j = 0; j < nc; ++j) x_sol[comps[c][j]] = ve.x[j];
                                total_obj_d += ve.opt;
                                total_lb_d = add_down_f64(total_lb_d, ve.opt);
                                peak_states = max(peak_states, ve.peak_entries);
                                ++ve_comps; comp_done = true; comp_solved = true;
                            } else {
                                if (ve.hit_mem_limit) ve_mem_hit = true;
                                if (ve.hit_time_limit) comp_hit_time = true;
                            }
                        }
                    } else {
                        ve_mem_hit = true;
                    }
                } else if (B.ve_mem_capped && (ord_hit_mem_cutoff || ve_width_exceeded)) {
                    ve_mem_hit = true;
                } else if (!is_exact_int && ord_hit_time && total_timer.elapsed() >= B.time_limit_s) {
                    comp_hit_time = true;
                }
                if (comp_done) continue;
                // Float64 has no downstream integer stages: propagate Stage 3a memory hit directly!
                if (!is_exact_int && ve_mem_hit) comp_hit_mem = true;

                // Stage 3b: Exact Dense Frontier DP (with private disk-checkpointed traceback & optional OpenMP!)
                bool dense_mem_hit = false;
                if (is_exact_int && comp_i64_safe && !best_forder.empty() && total_timer.elapsed() < B.time_limit_s) {
                    int comp_eff_w = comp_zf ? max(0, best_fw - 1) : best_fw;
                    if (comp_eff_w <= B.dense_max_eff_w) {
                        vector<i64> clin(nc);
                        for (int j = 0; j < nc; ++j) clin[j] = lin_i[comps[c][j]];
                        auto df = run_exact_dense_frontier_dp(
                            nc, clin, comp_edges_i[c], best_forder, comp_zf,
                            B.time_limit_s, total_timer, B.dense_max_eff_w, B.dense_mem_bytes,
                            cfg.ckpt_dir, cfg.force_ckpt
                        );
                        total_scatter_steps += df.scatter_steps;
                        total_parallel_gather_steps += df.parallel_gather_steps;
                        if (df.used_disk_ckpt) any_used_ckpt = true;
                        if (df.has_certified_opt_lb) {
                            comp_has_cert_lb = true;
                            comp_cert_lb = df.certified_opt_lb;
                        }
                        if (df.ok && eval_qubo_int_128(nc, clin, comp_edges_i[c], df.x) == (i128)df.opt) {
                            for (int j = 0; j < nc; ++j) x_sol[comps[c][j]] = df.x[j];
                            total_obj_i += df.opt; total_lb_i += df.opt;
                            peak_states = max(peak_states, df.peak_entries);
                            ++dense_comps; comp_done = true; comp_solved = true;
                        } else {
                            if (df.hit_mem_limit) dense_mem_hit = true;
                            if (df.hit_time_limit) comp_hit_time = true;
                        }
                    } else if (B.dense_mem_capped) {
                        dense_mem_hit = true;
                    }
                }
                if (comp_done) continue;

                // Stage 4: Exact Backward WMB-MM + Pruned Sparse Frontier DP (no hardcoded nc <= 2500!)
                if (is_exact_int && comp_i64_safe && !best_forder.empty() && best_fw <= B.pruned_max_fw &&
                    total_timer.elapsed() < B.time_limit_s) {
                    vector<i64> clin(nc);
                    for (int j = 0; j < nc; ++j) clin[j] = lin_i[comps[c][j]];
                    int wb_use = B.wmb_wb;
                    if (!B.wmb_wb_explicit && best_fw >= 24 && wb_use < 12) {
                        uint64_t wmb_budget = B.stage4_mem_bytes / 4ULL;
                        if ((32ULL << 12) <= wmb_budget / 8ULL) wb_use = 12;
                    }
                    auto pr = run_wmb_pruned_frontier_dp(
                        nc, clin, comp_edges_i[c], best_forder, wb_use, B.max_states, B.stage4_mem_bytes,
                        B.time_limit_s, total_timer, comp_zf, true, cfg.force_wide_key
                    );
                    total_wmb_s += pr.wmb_s;
                    peak_states = max(peak_states, pr.peak_states);
                    if (pr.used_wide_key) any_used_wide_key = true;
                    // Stage 4's own memory/time flags govern integer component cascade outcome (no false Stage 3a/3b pollution!)
                    if (pr.hit_mem_limit) comp_hit_mem = true;
                    if (pr.hit_time_limit) comp_hit_time = true;

                    i128 triv_c = trivial_lb_int_128(nc, clin, comp_edges_i[c]);
                    if (comp_has_cert_lb && comp_cert_lb > triv_c) triv_c = comp_cert_lb;

                    if (pr.solved && !pr.best_x.empty() && eval_qubo_int_128(nc, clin, comp_edges_i[c], pr.best_x) == pr.ub) {
                        for (int j = 0; j < nc; ++j) x_sol[comps[c][j]] = pr.best_x[j];
                        total_obj_i += pr.ub; total_lb_i += pr.lb;
                        ++pruned_comps; comp_done = true; comp_solved = true;
                    } else if (!pr.best_x.empty()) {
                        // Re-evaluate primal witness explicitly (never trust unverified pr.ub or failed solved lb!)
                        i128 verified_ub = eval_qubo_int_128(nc, clin, comp_edges_i[c], pr.best_x);
                        i128 safe_lb = triv_c;
                        if (pr.solved) {
                            if (pr.has_wmb_lb && pr.wmb_lb > safe_lb) safe_lb = pr.wmb_lb;
                        } else if (pr.has_lb && pr.lb > safe_lb) {
                            safe_lb = pr.lb;
                        }
                        for (int j = 0; j < nc; ++j) x_sol[comps[c][j]] = pr.best_x[j];
                        total_obj_i += verified_ub; total_lb_i += safe_lb;
                        ++bound_comps; all_optimal = false; comp_done = true;
                    }
                } else {
                    if (total_timer.elapsed() >= B.time_limit_s) {
                        comp_hit_time = true;
                    } else if (is_exact_int && !comp_i64_safe) {
                        // Magnitude exceeds safe i64 kernel bound: emit valid exact i128 fallback bounds
                        comp_hit_mem = true;
                    } else if (is_exact_int && !B.pruned_fw_explicit && (ve_mem_hit || dense_mem_hit)) {
                        comp_hit_mem = true;
                    }
                }

                if (!comp_solved) {
                    if (comp_hit_mem) any_hit_mem = true;
                    if (comp_hit_time) any_hit_time = true;
                }

                if (!comp_done) {
                    ++skip_comps;
                    all_optimal = false;
                    // Always populate valid fallback bounds on unresolved components so any budget exit
                    // (including mixed multi-component runs) has complete, valid global obj/lb/x!
                    fallback_component_bounds(c, comp_has_cert_lb, comp_cert_lb);
                    if (!comp_hit_mem && !comp_hit_time) {
                        all_have_lb = false;
                    }
                }
            }
        } catch (const bad_alloc&) {
            any_hit_mem = true;
            all_optimal = false;
            all_have_lb = true;
            x_sol.assign(n, 0);
            if (is_exact_int) {
                total_obj_i = 0;
                total_lb_i = 0;
                for (int i = 0; i < n; ++i) if (lin_i[i] < 0) total_lb_i += lin_i[i];
                for (const auto& [u, v, w] : edges_i) if (w < 0) total_lb_i += w;
            } else {
                total_obj_d = 0.0;
            }
        }

        if (!is_exact_int && !all_optimal) {
            // Rounding a completed VE objective downward cannot undo roundoff
            // inside VE. Bound every component from its input coefficients.
            // Re-evaluate the returned assignment too. Negating a downward
            // sum rounds the minimization upper bound toward +infinity.
            total_obj_d = total_lb_d = 0.0;
            auto accumulate_bounds = [&](double w, bool selected) {
                if (w < 0.0) total_lb_d = add_down_f64(total_lb_d, w);
                if (selected) total_obj_d = -add_down_f64(-total_obj_d, -w);
            };
            for (int i = 0; i < n; ++i) accumulate_bounds(lin_d[i], x_sol[i]);
            for (const auto& [u, v, w] : edges_d) accumulate_bounds(w, x_sol[u] && x_sol[v]);
            if (total_obj_d > 0.0) {
                fill(x_sol.begin(), x_sol.end(), 0);
                total_obj_d = 0.0;
            }
        }

        double dp_s = total_timer.elapsed();
        string status;
        if (!is_exact_int && (!isfinite(total_obj_d) || !isfinite(total_lb_d))) {
            all_optimal = all_have_lb = false;
            status = "ERROR_OVERFLOW";
        } else if (all_optimal && !is_exact_int && !binary64_sums_exact(lin_d, edges_d)) {
            // A rounded comparison can change the minimizer. Return only a
            // numerical candidate, never a certificate for the rounded value.
            status = "NUMERICAL";
        } else if (all_optimal) {
            if (C == 0) status = "OPTIMAL_TRIVIAL";
            else if (pruned_comps > 0) status = "OPTIMAL_PRUNED_DP";
            else if (dense_comps > 0) status = "OPTIMAL_DENSE_FDP";
            else status = "OPTIMAL_EXACT_VE";
        } else if (any_hit_time) {
            status = "TIME_LIMIT";
        } else if (any_hit_mem) {
            status = "MEM_LIMIT";
        } else if (all_have_lb && bound_comps > 0) {
            status = "BOUND_ONLY";
        } else {
            status = "SKIPPED_WIDTH";
        }

        cout << "{\"status\":\"" << status << "\""
             << ",\"n\":" << n << ",\"m\":" << (is_exact_int ? edges_i.size() : edges_d.size())
             << ",\"n_comp\":" << C << ",\"n_iso\":" << n_iso << ",\"max_comp_n\":" << max_comp_n
             << ",\"dg\":" << max_dg << ",\"md_w\":" << max_md_w << ",\"mf_w\":" << max_mf_w
             << ",\"fw\":" << max_fw << ",\"is_thin\":" << (all_thin ? "true" : "false")
             << ",\"any_thin\":" << (any_thin ? "true" : "false")
             << ",\"zero_field\":" << (all_zero_field ? "true" : "false")
             << ",\"hub_fixed\":" << hub_fixed_cnt
             << ",\"ve_comps\":" << ve_comps << ",\"dense_comps\":" << dense_comps
             << ",\"pruned_comps\":" << pruned_comps << ",\"bound_comps\":" << bound_comps
             << ",\"skip_comps\":" << skip_comps
             << ",\"peak_states\":" << peak_states
             << ",\"scatter_steps\":" << total_scatter_steps
             << ",\"parallel_gather_steps\":" << total_parallel_gather_steps
             << ",\"dp_s\":" << fixed << setprecision(6) << dp_s
             << ",\"wmb_s\":" << fixed << setprecision(6) << total_wmb_s
             << ",\"exact_int\":" << (is_exact_int ? "true" : "false")
             << ",\"mem_limit_mib\":" << fixed << setprecision(2) << B.mem_limit_mib
             << ",\"mem_source\":\"" << B.mem_source << "\""
             << ",\"time_limit_s\":" << fixed << setprecision(3) << B.time_limit_s
             << ",\"derived_ve_max_w\":" << B.ve_max_w
             << ",\"derived_dense_max_eff_w\":" << B.dense_max_eff_w
             << ",\"derived_wmb_wb\":" << B.wmb_wb
             << ",\"derived_max_states\":" << B.max_states
             << ",\"hit_mem_limit\":" << (any_hit_mem ? "true" : "false")
             << ",\"hit_time_limit\":" << (any_hit_time ? "true" : "false")
             << ",\"used_disk_ckpt\":" << (any_used_ckpt ? "true" : "false")
             << ",\"used_wide_key\":" << (any_used_wide_key ? "true" : "false");

        if (status != "ERROR_OVERFLOW" && (all_optimal || all_have_lb || any_hit_time || any_hit_mem)) {
            if (status == "NUMERICAL") {
                cout << defaultfloat << setprecision(17) << ",\"obj\":" << total_obj_d << ",\"lb\":null";
            } else if (is_exact_int) {
                cout << ",\"obj\":" << i128_to_string(total_obj_i) << ",\"lb\":" << i128_to_string(total_lb_i);
            } else {
                cout << defaultfloat << setprecision(17)
                     << ",\"obj\":" << total_obj_d << ",\"lb\":" << total_lb_d;
            }
            cout << ",\"x\":\"";
            for (int i = 0; i < n; ++i) cout << (x_sol[i] ? '1' : '0');
            cout << "\"";
        } else {
            cout << ",\"obj\":null,\"lb\":null,\"x\":null";
        }
        cout << "}\n" << flush;
    }
    return 0;
}
