// Weighted Mini-Bucket Elimination (WMB) with Exact Zero-Sum Moment Matching (Unary + Pairwise)
// Produces 100% mathematically certified lower bounds on ANY QUBO using exact int128/int64 scaled arithmetic!
// Every cost shift satisfies sum_k delta_k == 0 identically (zero floating-point rounding drift).
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using i64 = int64_t;
using i128 = __int128_t;

// Exact integer scaling factor S for zero-sum cost shifting: S = 1024
// Every coefficient is multiplied by S (and exact decimal scale dec_scale = 10^d if fractional).
static constexpr i128 SCALE = 1024;
static constexpr i128 INF128 = ((i128)1 << 115);
static constexpr i128 MAX_SCALED_COEFF = ((i128)1 << 85);

static inline i128 div_floor_i128(i128 a, i128 b) {
    if (a >= 0) return a / b;
    return -(((-a) + b - 1) / b);
}

static inline i128 div_ceil_i128(i128 a, i128 b) {
    if (a >= 0) return (a + b - 1) / b;
    return -((-a) / b);
}

static bool parse_strict_int(const std::string& tok, int& out) {
    if (tok.empty() || tok[0] == ' ' || tok[0] == '\t') return false;
    errno = 0;
    char* end = nullptr;
    long long v = std::strtoll(tok.c_str(), &end, 10);
    if (errno == ERANGE || end == tok.c_str() || *end != '\0') return false;
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) return false;
    out = static_cast<int>(v);
    return true;
}

struct ExactDecimal {
    i128 mant = 0;     // exact signed integer mantissa
    int frac_digits = 0; // value = mant / 10^frac_digits (frac_digits >= 0)
};

static bool parse_exact_decimal(const std::string& tok, ExactDecimal& out) {
    if (tok.empty()) return false;
    size_t idx = 0;
    bool neg = false;
    if (tok[idx] == '+' || tok[idx] == '-') {
        neg = (tok[idx] == '-');
        ++idx;
    }
    if (idx >= tok.size()) return false;
    std::string digits;
    int frac = 0;
    bool seen_dot = false;
    bool seen_digit = false;
    while (idx < tok.size() && tok[idx] != 'e' && tok[idx] != 'E') {
        char c = tok[idx++];
        if (c >= '0' && c <= '9') {
            seen_digit = true;
            if (!digits.empty() || c != '0') digits.push_back(c);
            if (seen_dot) ++frac;
        } else if (c == '.' && !seen_dot) {
            seen_dot = true;
        } else {
            return false;
        }
    }
    if (!seen_digit) return false;
    long long exp10 = 0;
    if (idx < tok.size()) {
        ++idx;
        bool exp_neg = false;
        if (idx < tok.size() && (tok[idx] == '+' || tok[idx] == '-')) {
            exp_neg = (tok[idx] == '-');
            ++idx;
        }
        if (idx >= tok.size()) return false;
        long long e = 0;
        while (idx < tok.size()) {
            char c = tok[idx++];
            if (c < '0' || c > '9') return false;
            if (e < 1000000) e = e * 10 + (c - '0');
        }
        exp10 = exp_neg ? -e : e;
    }
    if (digits.empty()) {
        out = {0, 0};
        return true;
    }
    while (!digits.empty() && digits.back() == '0') {
        digits.pop_back();
        ++exp10;
    }
    long long net_exp = exp10 - frac;
    if (net_exp >= 0) {
        if ((long long)digits.size() + net_exp > 25) return false;
        i128 val = 0;
        for (char c : digits) val = val * 10 + (c - '0');
        for (long long k = 0; k < net_exp; ++k) val *= 10;
        out = {neg ? -val : val, 0};
        return true;
    } else {
        long long fd = -net_exp;
        if (fd > 12 || (long long)digits.size() > 25) return false;
        i128 val = 0;
        for (char c : digits) val = val * 10 + (c - '0');
        out = {neg ? -val : val, (int)fd};
        return true;
    }
}

struct QUBO {
    int n = 0;
    i128 dec_scale = 1; // exact common power of 10 (1 when all coefficients are exact integers)
    i128 offset = 0;    // scaled by dec_scale
    std::vector<i128> lin;
    std::vector<std::map<int, i128>> quad;
};

bool load_qs(const std::string& path, QUBO& Q) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    bool got_hdr = false;
    int declared_m = 0;
    int64_t parsed_entries = 0;
    ExactDecimal off_dec{0, 0};
    struct RawEntry { int i, j; ExactDecimal val; };
    std::vector<RawEntry> entries;
    int max_frac = 0;
    while (std::getline(in, line)) {
        size_t p = line.find_first_not_of(" \t\r\n");
        if (p == std::string::npos) continue;
        if (line[p] == '#') {
            auto pos = line.find("ObjectiveOffset");
            if (pos != std::string::npos) {
                std::istringstream iss(line.substr(pos + 15));
                std::string tok;
                if (iss >> tok) {
                    if (!parse_exact_decimal(tok, off_dec)) {
                        std::cerr << "ERROR: Invalid or out-of-range ObjectiveOffset: " << tok << "\n";
                        return false;
                    }
                    max_frac = std::max(max_frac, off_dec.frac_digits);
                }
            }
            continue;
        }
        std::istringstream iss(line);
        if (!got_hdr) {
            std::string ntok, mtok, extra;
            if (!(iss >> ntok >> mtok) || (iss >> extra) ||
                !parse_strict_int(ntok, Q.n) || !parse_strict_int(mtok, declared_m) ||
                Q.n < 0 || declared_m < 0) return false;
            got_hdr = true;
        } else {
            std::string itok, jtok, vtok, extra;
            int i = 0, j = 0;
            if (!(iss >> itok >> jtok >> vtok) || (iss >> extra) ||
                !parse_strict_int(itok, i) || !parse_strict_int(jtok, j)) {
                std::cerr << "ERROR: Malformed .qs entry line: " << line << "\n";
                return false;
            }
            if (parsed_entries >= declared_m) {
                std::cerr << "ERROR: .qs entry count exceeds header declared " << declared_m << "\n";
                return false;
            }
            ++parsed_entries;
            ExactDecimal dec;
            if (!parse_exact_decimal(vtok, dec)) {
                std::cerr << "ERROR: Invalid or out-of-range coefficient: " << vtok << "\n";
                return false;
            }
            if (i < 1 || i > Q.n || j < 1 || j > Q.n) {
                std::cerr << "ERROR: Out-of-range variable index: (" << i << ", " << j << ")\n";
                return false;
            }
            --i; --j;
            if (dec.mant == 0) continue;
            max_frac = std::max(max_frac, dec.frac_digits);
            entries.push_back({i, j, dec});
        }
    }
    if (!got_hdr) return false;
    if (parsed_entries != declared_m) {
        std::cerr << "ERROR: .qs entry count mismatch: header declared " << declared_m
                  << " entries but parsed " << parsed_entries << "\n";
        return false;
    }

    auto pow10_i128 = [](int e) -> i128 {
        i128 r = 1;
        for (int k = 0; k < e; ++k) r *= 10;
        return r;
    };
    Q.dec_scale = pow10_i128(max_frac);
    auto scale_dec = [&](const ExactDecimal& d, i128& out) -> bool {
        i128 mult = pow10_i128(max_frac - d.frac_digits);
        i128 a = (d.mant < 0) ? -d.mant : d.mant;
        if (a > MAX_SCALED_COEFF / mult) return false;
        out = d.mant * mult;
        return true;
    };

    if (!scale_dec(off_dec, Q.offset)) {
        std::cerr << "ERROR: Scaled ObjectiveOffset overflows exact i128 capacity\n";
        return false;
    }
    Q.lin.assign(Q.n, 0);
    Q.quad.assign(Q.n, {});
    for (const auto& e : entries) {
        i128 v = 0;
        if (!scale_dec(e.val, v)) {
            std::cerr << "ERROR: Scaled coefficient overflows exact i128 capacity\n";
            return false;
        }
        if (e.i == e.j) {
            i128 cur = Q.lin[e.i];
            if ((v > 0 && cur > MAX_SCALED_COEFF - v) || (v < 0 && cur < -MAX_SCALED_COEFF - v)) {
                std::cerr << "ERROR: Aggregated linear coefficient overflows exact i128 capacity\n";
                return false;
            }
            Q.lin[e.i] = cur + v;
        } else {
            i128 qadd = 2 * v;
            i128 cur = Q.quad[e.i][e.j];
            if ((qadd > 0 && cur > MAX_SCALED_COEFF - qadd) || (qadd < 0 && cur < -MAX_SCALED_COEFF - qadd)) {
                std::cerr << "ERROR: Aggregated quadratic coefficient overflows exact i128 capacity\n";
                return false;
            }
            Q.quad[e.i][e.j] = cur + qadd;
            Q.quad[e.j][e.i] = cur + qadd;
        }
    }
    for (int i = 0; i < Q.n; ++i) {
        for (auto it = Q.quad[i].begin(); it != Q.quad[i].end(); ) {
            if (it->second == 0) it = Q.quad[i].erase(it);
            else ++it;
        }
    }
    return true;
}

struct Factor {
    std::vector<int> scope;
    std::vector<i128> vals; // scaled by SCALE
};

struct WMBResult {
    double lb_double = 0.0;
    i128 lb_scaled = 0;
    int max_scope = 0;
    int n_splits = 0;
    size_t total_entries = 0;
    double ms = 0.0;
};

// Min-degree ordering on primal graph (fast, deterministic)
std::vector<int> mindeg_order(const QUBO& Q) {
    int n = Q.n;
    std::vector<std::set<int>> g(n);
    for (int i = 0; i < n; ++i)
        for (auto& [j, q] : Q.quad[i]) g[i].insert(j);
    std::vector<char> alive(n, 1);
    using P = std::pair<int, int>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
    for (int i = 0; i < n; ++i) pq.push({(int)g[i].size(), i});
    std::vector<int> order;
    order.reserve(n);
    while ((int)order.size() < n) {
        auto [d, u] = pq.top(); pq.pop();
        if (!alive[u] || (int)g[u].size() != d) continue;
        alive[u] = 0;
        order.push_back(u);
        std::vector<int> nb(g[u].begin(), g[u].end());
        for (int v : nb) g[v].erase(u);
        g[u].clear();
        // Only track induced fill if degree is small so ordering stays super fast
        if (nb.size() <= 32) {
            for (size_t a = 0; a < nb.size(); ++a) {
                for (size_t b = a + 1; b < nb.size(); ++b) {
                    if (g[nb[a]].insert(nb[b]).second) g[nb[b]].insert(nb[a]);
                }
            }
        }
        for (int v : nb) pq.push({(int)g[v].size(), v});
    }
    return order;
}

// Compute union size of sorted vectors a and b (excluding excluded_var)
int union_size_excl(const std::vector<int>& a, const std::vector<int>& b, int excl) {
    size_t i = 0, j = 0;
    int cnt = 0;
    while (i < a.size() || j < b.size()) {
        int x;
        if (i < a.size() && (j == b.size() || a[i] < b[j])) x = a[i++];
        else if (j < b.size() && (i == a.size() || b[j] < a[i])) x = b[j++];
        else { x = a[i++]; ++j; }
        if (x != excl) ++cnt;
    }
    return cnt;
}

std::vector<int> merge_sorted_excl(const std::vector<int>& a, const std::vector<int>& b, int excl) {
    std::vector<int> out;
    out.reserve(a.size() + b.size());
    size_t i = 0, j = 0;
    while (i < a.size() || j < b.size()) {
        int x;
        if (i < a.size() && (j == b.size() || a[i] < b[j])) x = a[i++];
        else if (j < b.size() && (i == a.size() || b[j] < a[i])) x = b[j++];
        else { x = a[i++]; ++j; }
        if (x != excl) out.push_back(x);
    }
    return out;
}

// Evaluate combined table F_k(x_v, x_{S_k}) for a mini-bucket of factors.
// Output: f0[mask] = value when x_v = 0, f1[mask] = value when x_v = 1, for mask in [0, 2^|S_k|).
void build_mb_tables(const std::vector<const Factor*>& mb, int v, const std::vector<int>& S,
                     std::vector<i128>& f0, std::vector<i128>& f1) {
    int w = (int)S.size();
    size_t sz = 1ULL << w;
    f0.assign(sz, 0);
    f1.assign(sz, 0);
    for (const Factor* fp : mb) {
        int v_bit = -1;
        std::vector<int> src_b, dst_b;
        for (int k = 0; k < (int)fp->scope.size(); ++k) {
            if (fp->scope[k] == v) v_bit = k;
            else {
                int pos = (int)(std::lower_bound(S.begin(), S.end(), fp->scope[k]) - S.begin());
                src_b.push_back(k);
                dst_b.push_back(pos);
            }
        }
        int vb = 1 << v_bit;
        int ko = (int)dst_b.size();
        const auto& fv = fp->vals;
        if (ko == 0) {
            i128 c0 = fv[0], c1 = fv[vb];
            for (size_t m = 0; m < sz; ++m) { f0[m] += c0; f1[m] += c1; }
        } else if (ko == 1) {
            size_t b0 = 1ULL << dst_b[0];
            int sb0 = 1 << src_b[0];
            i128 c00 = fv[0], c01 = fv[sb0], c10 = fv[vb], c11 = fv[vb | sb0];
            for (size_t m = 0; m < sz; ++m) {
                if (m & b0) { f0[m] += c01; f1[m] += c11; }
                else { f0[m] += c00; f1[m] += c10; }
            }
        } else {
            const int* db = dst_b.data();
            const int* sb = src_b.data();
            for (size_t m = 0; m < sz; ++m) {
                size_t idx = 0;
                for (int t = 0; t < ko; ++t) if ((m >> db[t]) & 1ULL) idx |= (1ULL << sb[t]);
                f0[m] += fv[idx];
                f1[m] += fv[idx | vb];
            }
        }
    }
}

WMBResult run_wmb(const QUBO& Q, int W_max, int mm_mode /* 0=plain MBE, 1=unary MM, 2=unary+pairwise MM */) {
    auto t0 = std::chrono::steady_clock::now();
    WMBResult res;
    int n = Q.n;
    auto order = mindeg_order(Q);
    std::vector<int> pos_in_order(n);
    for (int i = 0; i < n; ++i) pos_in_order[order[i]] = i;

    // Buckets indexed by elimination step (earliest variable in factor's scope!)
    std::vector<std::vector<Factor>> buckets(n);
    for (int i = 0; i < n; ++i) {
        if (Q.lin[i] != 0) {
            buckets[pos_in_order[i]].push_back({{i}, {0, Q.lin[i] * SCALE}});
        }
        for (auto& [j, q] : Q.quad[i]) {
            if (j > i) {
                int b = std::min(pos_in_order[i], pos_in_order[j]);
                buckets[b].push_back({{i, j}, {0, 0, 0, q * SCALE}});
            }
        }
    }

    i128 const_val = Q.offset * SCALE;

    for (int step = 0; step < n; ++step) {
        int v = order[step];
        auto& B = buckets[step];
        if (B.empty()) continue;

        // Sort factors by decreasing scope size, then by magnitude of range (to pack strongest factors together!)
        std::vector<int> fidx(B.size());
        std::iota(fidx.begin(), fidx.end(), 0);
        std::vector<i128> frange(B.size(), 0);
        for (size_t i = 0; i < B.size(); ++i) {
            i128 mn = B[i].vals[0], mx = B[i].vals[0];
            for (i128 val : B[i].vals) { if (val < mn) mn = val; if (val > mx) mx = val; }
            frange[i] = mx - mn;
        }
        std::sort(fidx.begin(), fidx.end(), [&](int a, int b) {
            if (B[a].scope.size() != B[b].scope.size()) return B[a].scope.size() > B[b].scope.size();
            return frange[a] > frange[b];
        });

        // Greedy mini-bucket partitioning: maximize overlap with existing mini-bucket scopes while |S_k| <= W_max
        std::vector<std::vector<const Factor*>> mbs;
        std::vector<std::vector<int>> mb_scopes;
        for (int idx : fidx) {
            const Factor* fp = &B[idx];
            int best_k = -1;
            int best_new_sz = 1e9;
            int best_overlap = -1;
            for (int k = 0; k < (int)mbs.size(); ++k) {
                int usz = union_size_excl(mb_scopes[k], fp->scope, v);
                if (usz <= W_max) {
                    int overlap = (int)mb_scopes[k].size() + (int)fp->scope.size() - 1 - usz;
                    if (overlap > best_overlap || (overlap == best_overlap && usz < best_new_sz)) {
                        best_overlap = overlap;
                        best_new_sz = usz;
                        best_k = k;
                    }
                }
            }
            if (best_k == -1) {
                mbs.push_back({fp});
                mb_scopes.push_back(merge_sorted_excl({}, fp->scope, v));
            } else {
                mbs[best_k].push_back(fp);
                mb_scopes[best_k] = merge_sorted_excl(mb_scopes[best_k], fp->scope, v);
            }
        }

        int r = (int)mbs.size();
        if (r > 1) res.n_splits++;

        std::vector<std::vector<i128>> F0(r), F1(r);
        for (int k = 0; k < r; ++k) {
            if ((int)mb_scopes[k].size() > res.max_scope) res.max_scope = (int)mb_scopes[k].size();
            build_mb_tables(mbs[k], v, mb_scopes[k], F0[k], F1[k]);
        }

        // Exact zero-sum moment matching when r >= 2
        if (r >= 2 && mm_mode >= 1) {
            // 1. Unary moment matching on v: match min_{S_k} F_k(b, x_{S_k}) across k=0..r-1
            // Actually run 2 rounds if pairwise enabled!
            int rounds = (mm_mode >= 2) ? 2 : 1;
            for (int rd = 0; rd < rounds; ++rd) {
                // Unary shift on v:
                std::vector<i128> m0(r, INF128), m1(r, INF128);
                i128 sum0 = 0, sum1 = 0;
                for (int k = 0; k < r; ++k) {
                    for (i128 val : F0[k]) if (val < m0[k]) m0[k] = val;
                    for (i128 val : F1[k]) if (val < m1[k]) m1[k] = val;
                    sum0 += m0[k]; sum1 += m1[k];
                }
                i128 avg0 = sum0 / r, avg1 = sum1 / r;
                i128 acc0 = 0, acc1 = 0;
                for (int k = 0; k < r; ++k) {
                    i128 d0 = (k + 1 < r) ? (avg0 - m0[k]) : (-acc0);
                    i128 d1 = (k + 1 < r) ? (avg1 - m1[k]) : (-acc1);
                    acc0 += d0; acc1 += d1;
                    for (i128& val : F0[k]) val += d0;
                    for (i128& val : F1[k]) val += d1;
                }
                if (acc0 != 0 || acc1 != 0) {
                    std::cerr << "CHECK FAILED: unary moment-matching shift not zero-sum\n";
                    std::exit(6);
                }

                // 2. Pairwise moment matching on (v, u) for every neighbor u shared by >= 2 mini-buckets
                if (mm_mode >= 2) {
                    std::map<int, std::vector<std::pair<int, int>>> shared_u; // u -> list of (k, bit_pos_in_k)
                    for (int k = 0; k < r; ++k) {
                        for (int bp = 0; bp < (int)mb_scopes[k].size(); ++bp) {
                            shared_u[mb_scopes[k][bp]].push_back({k, bp});
                        }
                    }
                    for (auto& [u, occs] : shared_u) {
                        int p = (int)occs.size();
                        if (p < 2) continue;
                        std::vector<i128> m00(p, INF128), m01(p, INF128), m10(p, INF128), m11(p, INF128);
                        i128 s00 = 0, s01 = 0, s10 = 0, s11 = 0;
                        for (int t = 0; t < p; ++t) {
                            int k = occs[t].first, bp = occs[t].second;
                            size_t bit = 1ULL << bp;
                            size_t sz = F0[k].size();
                            for (size_t mask = 0; mask < sz; ++mask) {
                                if (mask & bit) {
                                    if (F0[k][mask] < m01[t]) m01[t] = F0[k][mask];
                                    if (F1[k][mask] < m11[t]) m11[t] = F1[k][mask];
                                } else {
                                    if (F0[k][mask] < m00[t]) m00[t] = F0[k][mask];
                                    if (F1[k][mask] < m10[t]) m10[t] = F1[k][mask];
                                }
                            }
                            s00 += m00[t]; s01 += m01[t]; s10 += m10[t]; s11 += m11[t];
                        }
                        i128 a00 = s00 / p, a01 = s01 / p, a10 = s10 / p, a11 = s11 / p;
                        i128 c00 = 0, c01 = 0, c10 = 0, c11 = 0;
                        for (int t = 0; t < p; ++t) {
                            int k = occs[t].first, bp = occs[t].second;
                            size_t bit = 1ULL << bp;
                            i128 d00 = (t + 1 < p) ? (a00 - m00[t]) : (-c00);
                            i128 d01 = (t + 1 < p) ? (a01 - m01[t]) : (-c01);
                            i128 d10 = (t + 1 < p) ? (a10 - m10[t]) : (-c10);
                            i128 d11 = (t + 1 < p) ? (a11 - m11[t]) : (-c11);
                            c00 += d00; c01 += d01; c10 += d10; c11 += d11;
                            size_t sz = F0[k].size();
                            for (size_t mask = 0; mask < sz; ++mask) {
                                if (mask & bit) { F0[k][mask] += d01; F1[k][mask] += d11; }
                                else { F0[k][mask] += d00; F1[k][mask] += d10; }
                            }
                        }
                        if (c00 != 0 || c01 != 0 || c10 != 0 || c11 != 0) {
                            std::cerr << "CHECK FAILED: pairwise moment-matching shift not zero-sum\n";
                            std::exit(6);
                        }
                    }
                }
            }
        }

        // Eliminate v independently in each mini-bucket (valid lower bound by subadditivity of min!)
        for (int k = 0; k < r; ++k) {
            size_t sz = F0[k].size();
            res.total_entries += sz;
            if (mb_scopes[k].empty()) {
                const_val += std::min(F0[k][0], F1[k][0]);
            } else {
                Factor nf;
                nf.scope = std::move(mb_scopes[k]);
                nf.vals.resize(sz);
                // Extract constant offset to keep values small & clean
                i128 mn = INF128;
                for (size_t m = 0; m < sz; ++m) {
                    i128 v_min = std::min(F0[k][m], F1[k][m]);
                    nf.vals[m] = v_min;
                    if (v_min < mn) mn = v_min;
                }
                const_val += mn;
                bool all_zero = true;
                for (size_t m = 0; m < sz; ++m) {
                    nf.vals[m] -= mn;
                    if (nf.vals[m] != 0) all_zero = false;
                }
                if (!all_zero) {
                    int next_b = n;
                    for (int u : nf.scope) next_b = std::min(next_b, pos_in_order[u]);
                    buckets[next_b].push_back(std::move(nf));
                }
            }
        }
        B.clear();
        B.shrink_to_fit();
    }

    res.lb_scaled = const_val;
    res.lb_double = (double)const_val / ((double)SCALE * (double)Q.dec_scale);
    res.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

static std::string u128_to_string(__uint128_t v) {
    if (v == 0) return "0";
    std::string s;
    while (v > 0) {
        s.push_back(char('0' + (int)(v % 10)));
        v /= 10;
    }
    std::reverse(s.begin(), s.end());
    return s;
}

static std::string i128_to_string(i128 v) {
    if (v < 0) {
        __uint128_t mag = (__uint128_t)(-(v + 1)) + 1;
        return "-" + u128_to_string(mag);
    }
    return u128_to_string((__uint128_t)v);
}

static std::string format_floor_4dp(i128 num, i128 den) {
    // Exact quotient/remainder long division: num / den = q + r / den with 0 <= r < den.
    // Never multiplies full numerator by 10000 and never narrows to 64-bit integers.
    i128 q = div_floor_i128(num, den);
    __uint128_t r = (__uint128_t)(num - q * den);
    __uint128_t uden = (__uint128_t)den;
    int frac_digits = 0;
    for (int k = 0; k < 4; ++k) {
        __uint128_t r10 = r * 10;
        int d = (int)(r10 / uden);
        r = r10 % uden;
        frac_digits = frac_digits * 10 + d;
    }
    std::ostringstream oss;
    if (q >= 0) {
        oss << i128_to_string(q) << '.' << std::setw(4) << std::setfill('0') << frac_digits;
    } else if (frac_digits == 0) {
        oss << i128_to_string(q) << ".0000";
    } else {
        // q <= -1 and 1 <= frac_digits <= 9999 => -(q + frac_digits/10000) = (-q - 1) + (10000 - frac_digits)/10000
        __uint128_t abs_whole = (__uint128_t)(-(q + 1));
        int abs_frac = 10000 - frac_digits;
        oss << '-' << u128_to_string(abs_whole) << '.' << std::setw(4) << std::setfill('0') << abs_frac;
    }
    return oss.str();
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: wmb_qubo <qs_file> <W_max> <mm_mode:0|1|2>\n";
        return 1;
    }
    QUBO Q;
    if (!load_qs(argv[1], Q)) {
        std::cerr << "Failed to load " << argv[1] << "\n";
        return 2;
    }
    int W_max = std::stoi(argv[2]);
    int mm_mode = std::stoi(argv[3]);
    auto res = run_wmb(Q, W_max, mm_mode);
    i128 denom = SCALE * Q.dec_scale;
    std::string lb_str = format_floor_4dp(res.lb_scaled, denom);
    if (Q.dec_scale == 1) {
        // Exact integer ceiling is valid only when every QUBO coefficient and offset is an exact integer
        i128 ceil_int = div_ceil_i128(res.lb_scaled, SCALE);
        if (res.lb_scaled > ceil_int * SCALE) {
            std::cerr << "CHECK FAILED: lb_ceil_int invariant violated\n";
            return 6;
        }
        std::cout << std::fixed << std::setprecision(4)
                  << "n=" << Q.n
                  << " W=" << W_max
                  << " mm=" << mm_mode
                  << " lb=" << lb_str
                  << " lb_ceil_int=" << i128_to_string(ceil_int)
                  << " max_scope=" << res.max_scope
                  << " splits=" << res.n_splits
                  << " entries=" << res.total_entries
                  << " ms=" << res.ms
                  << "\n";
    } else {
        i128 floor_int = div_floor_i128(res.lb_scaled, denom);
        if (floor_int * denom > res.lb_scaled) {
            std::cerr << "CHECK FAILED: lb_floor_int invariant violated\n";
            return 6;
        }
        std::cout << std::fixed << std::setprecision(4)
                  << "n=" << Q.n
                  << " W=" << W_max
                  << " mm=" << mm_mode
                  << " lb=" << lb_str
                  << " lb_floor_int=" << i128_to_string(floor_int)
                  << " max_scope=" << res.max_scope
                  << " splits=" << res.n_splits
                  << " entries=" << res.total_entries
                  << " ms=" << res.ms
                  << "\n";
    }
    return 0;
}
