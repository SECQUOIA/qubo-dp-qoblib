#include <cmath>
// Exact Chapter 38 QUBO Variable Elimination (Min-Degree & Min-Fill) + Exact Frontier DP
// Uses exact int64_t arithmetic with overflow checks and independent witness verification.
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using i64 = int64_t;
using i128 = __int128_t;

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

static bool parse_exact_i64(const std::string& tok, i64& out) {
    if (tok.empty()) return false;
    size_t idx = 0;
    bool neg = false;
    if (tok[idx] == '+' || tok[idx] == '-') {
        neg = (tok[idx] == '-');
        ++idx;
    }
    if (idx >= tok.size()) return false;
    std::string digits;
    int frac_digits = 0;
    bool seen_dot = false;
    bool seen_digit = false;
    while (idx < tok.size() && tok[idx] != 'e' && tok[idx] != 'E') {
        char c = tok[idx++];
        if (c >= '0' && c <= '9') {
            seen_digit = true;
            if (!digits.empty() || c != '0') digits.push_back(c);
            if (seen_dot) ++frac_digits;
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
        out = 0;
        return true;
    }
    while (!digits.empty() && digits.back() == '0') {
        digits.pop_back();
        ++exp10;
    }
    long long net_exp = exp10 - frac_digits;
    if (net_exp < 0) return false;
    if ((long long)digits.size() + net_exp > 19) return false;
    i128 val = 0;
    for (char c : digits) val = val * 10 + (c - '0');
    for (long long k = 0; k < net_exp; ++k) val *= 10;
    if (neg) val = -val;
    if (val < (i128)std::numeric_limits<i64>::min() || val > (i128)std::numeric_limits<i64>::max()) {
        return false;
    }
    out = (i64)val;
    return true;
}

struct QUBO {
    int n = 0;
    i64 offset = 0;
    std::vector<i64> lin; // a_i in F(x) = offset + sum a_i x_i + sum_{i<j} q_ij x_i x_j
    std::vector<std::map<int, i64>> quad; // symmetric adjacency with full q_ij (= 2 * Q_ij from .qs)
};

bool load_qs_plain(const std::string& path, QUBO& Q) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    bool got_hdr = false;
    int declared_m = 0;
    int64_t parsed_entries = 0;
    while (std::getline(in, line)) {
        size_t p = line.find_first_not_of(" \t\r\n");
        if (p == std::string::npos) continue;
        if (line[p] == '#') {
            auto pos = line.find("ObjectiveOffset");
            if (pos != std::string::npos) {
                std::istringstream iss(line.substr(pos + 15));
                std::string tok;
                if (iss >> tok) {
                    i64 off_v = 0;
                    if (!parse_exact_i64(tok, off_v)) {
                        std::cerr << "ERROR: Non-integer or invalid ObjectiveOffset: " << tok << "\n";
                        return false;
                    }
                    Q.offset = off_v;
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
            Q.lin.assign(Q.n, 0);
            Q.quad.assign(Q.n, {});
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
            i64 v = 0;
            if (!parse_exact_i64(vtok, v)) {
                std::cerr << "ERROR: Non-integer or invalid coefficient: " << vtok << "\n";
                return false;
            }
            if (i < 1 || i > Q.n || j < 1 || j > Q.n) {
                std::cerr << "ERROR: Out-of-range variable index: (" << i << ", " << j << ")\n";
                return false;
            }
            --i; --j;
            if (v == 0) continue;
            if (i == j) {
                i128 sum = (i128)Q.lin[i] + (i128)v;
                if (sum < (i128)std::numeric_limits<i64>::min() / 4 || sum > (i128)std::numeric_limits<i64>::max() / 4) {
                    std::cerr << "ERROR: Aggregated linear coefficient overflows safe int64 range\n";
                    return false;
                }
                Q.lin[i] = (i64)sum;
            } else {
                // .qs stores upper triangle of symmetric matrix Q -> term is 2 * Q_ij * x_i * x_j
                i128 qadd = (i128)2 * (i128)v;
                i128 sum = (i128)Q.quad[i][j] + qadd;
                if (sum < (i128)std::numeric_limits<i64>::min() / 4 || sum > (i128)std::numeric_limits<i64>::max() / 4) {
                    std::cerr << "ERROR: Aggregated quadratic coefficient overflows safe int64 range\n";
                    return false;
                }
                Q.quad[i][j] = (i64)sum;
                Q.quad[j][i] = (i64)sum;
            }
        }
    }
    if (!got_hdr) return false;
    if (parsed_entries != declared_m) {
        std::cerr << "ERROR: .qs entry count mismatch: header declared " << declared_m
                  << " entries but parsed " << parsed_entries << "\n";
        return false;
    }
    // Verify safe cumulative arithmetic bound before entering i64 DP
    i128 abs_sum = (Q.offset < 0) ? -(i128)Q.offset : (i128)Q.offset;
    for (int i = 0; i < Q.n; ++i) {
        abs_sum += (Q.lin[i] < 0) ? -(i128)Q.lin[i] : (i128)Q.lin[i];
        for (auto it = Q.quad[i].begin(); it != Q.quad[i].end(); ) {
            if (it->second == 0) {
                it = Q.quad[i].erase(it);
            } else {
                if (it->first > i) abs_sum += (it->second < 0) ? -(i128)it->second : (i128)it->second;
                ++it;
            }
        }
    }
    if (abs_sum > ((i128)1 << 61)) {
        std::cerr << "ERROR: Cumulative QUBO coefficient magnitude exceeds safe int64 DP bound\n";
        return false;
    }
    return true;
}

i64 eval_qubo(const QUBO& Q, const std::vector<int>& x) {
    i128 val = Q.offset;
    for (int i = 0; i < Q.n; ++i) {
        if (x[i]) {
            val += Q.lin[i];
            for (auto& [j, q] : Q.quad[i]) {
                if (j > i && x[j]) val += q;
            }
        }
    }
    return (i64)val;
}

// Factor table over a sorted list of variables `scope`.
// Entry idx has bit k = value of scope[k].
struct Factor {
    std::vector<int> scope;
    std::vector<i64> vals; // size = 1ULL << scope.size()
};

struct ElimResult {
    bool solved = false;
    std::string reason;
    int max_width = 0;
    size_t total_table_entries = 0;
    size_t peak_table_entries = 0;
    i64 optimum = 0;
    std::vector<int> witness;
    double elapsed_ms = 0.0;
    int p38_fixed = 0;
    int p38_aliased = 0;
};

// Exact Proposition 38.2 reductions (strict field & coupling dominance)
struct ReductionOp {
    int type; // 0 = fix (var = val), 1 = alias (var = target ^ flip)
    int var;
    int target;
    int val_or_flip;
};

struct ReducedQUBO {
    int n_orig = 0;
    i64 const_shift = 0;
    std::vector<int> orig_to_new;
    std::vector<int> new_to_orig;
    std::vector<ReductionOp> ops;
    QUBO sub;
    int n_fixed = 0, n_aliased = 0;
};

ReducedQUBO apply_prop38_2(const QUBO& Q) {
    ReducedQUBO R;
    R.n_orig = Q.n;
    int n = Q.n;
    // Work directly in Ising 4F = K + sum H_i s_i + sum_{i<j} J_ij s_i s_j
    // where s_i = 2 x_i - 1, H_i = 2 a_i + sum_{j!=i} q_ij, J_ij = q_ij
    std::vector<i128> H(n, 0);
    std::vector<std::map<int, i128>> J(n);
    std::vector<i128> abs_sum(n, 0);
    i128 K = (i128)4 * Q.offset;
    for (int i = 0; i < n; ++i) {
        H[i] += (i128)2 * Q.lin[i];
        K += (i128)2 * Q.lin[i];
        for (auto& [j, q] : Q.quad[i]) {
            if (j > i) {
                K += q;
                H[i] += q; H[j] += q;
                J[i][j] = q; J[j][i] = q;
                i128 aq = q < 0 ? -q : q;
                abs_sum[i] += aq; abs_sum[j] += aq;
            }
        }
    }
    std::vector<char> alive(n, 1);
    std::vector<char> in_q(n, 1);
    std::queue<int> q;
    for (int i = 0; i < n; ++i) q.push(i);

    while (!q.empty()) {
        int i = q.front(); q.pop();
        in_q[i] = 0;
        if (!alive[i]) continue;
        if (J[i].empty()) {
            // isolated variable: pick s_i = -1 if H[i] >= 0 else +1 (actually strict if H[i]!=0, or trivial fix)
            int xval = (H[i] >= 0) ? 0 : 1;
            int sval = xval ? 1 : -1;
            K += H[i] * sval;
            alive[i] = 0;
            R.ops.push_back({0, i, -1, xval});
            R.n_fixed++;
            continue;
        }
        i128 hi = H[i];
        i128 ahi = hi < 0 ? -hi : hi;
        if (ahi > abs_sum[i]) {
            int sval = (hi > 0) ? -1 : 1;
            int xval = (sval == 1) ? 1 : 0;
            K += hi * sval;
            for (auto& [j, qij] : J[i]) {
                H[j] += qij * sval;
                J[j].erase(i);
                abs_sum[j] -= (qij < 0 ? -qij : qij);
                if (!in_q[j]) { in_q[j] = 1; q.push(j); }
            }
            J[i].clear();
            alive[i] = 0;
            R.ops.push_back({0, i, -1, xval});
            R.n_fixed++;
            continue;
        }
        // Coupling dominance
        int jmax = -1; i128 qmax = 0, aqmax = -1;
        for (auto& [j, qij] : J[i]) {
            i128 aq = qij < 0 ? -qij : qij;
            if (aq > aqmax) { aqmax = aq; qmax = qij; jmax = j; }
        }
        if (aqmax > ahi + (abs_sum[i] - aqmax)) {
            int sgn = (qmax > 0) ? -1 : 1; // s_i = sgn * s_jmax
            int flip = (sgn == -1) ? 1 : 0; // x_i = x_jmax ^ flip
            K += qmax * sgn;
            H[jmax] += (i128)sgn * hi;
            J[jmax].erase(i);
            abs_sum[jmax] -= aqmax;
            for (auto& [k, qik] : J[i]) {
                if (k == jmax) continue;
                i128 aqik = qik < 0 ? -qik : qik;
                J[k].erase(i);
                abs_sum[k] -= aqik;
                i128 oldq = 0;
                auto it = J[jmax].find(k);
                if (it != J[jmax].end()) oldq = it->second;
                i128 newq = oldq + (i128)sgn * qik;
                i128 aold = oldq < 0 ? -oldq : oldq;
                i128 anew = newq < 0 ? -newq : newq;
                abs_sum[jmax] += anew - aold;
                abs_sum[k] += anew - aold;
                if (newq == 0) {
                    J[jmax].erase(k); J[k].erase(jmax);
                } else {
                    J[jmax][k] = newq; J[k][jmax] = newq;
                }
                if (!in_q[k]) { in_q[k] = 1; q.push(k); }
            }
            if (!in_q[jmax]) { in_q[jmax] = 1; q.push(jmax); }
            J[i].clear();
            alive[i] = 0;
            R.ops.push_back({1, i, jmax, flip});
            R.n_aliased++;
        }
    }

    // Reconstruct reduced QUBO in {0,1} coordinates: s_i = 2 x_i - 1
    // 4F = K + sum H_i (2x_i - 1) + sum_{i<j} J_ij (4 x_i x_j - 2 x_i - 2 x_j + 1)
    // => F = (K - sum H_i + sum_{i<j} J_ij)/4 + sum_i ((H_i - sum_{j!=i} J_ij)/2) x_i + sum_{i<j} J_ij x_i x_j
    R.orig_to_new.assign(n, -1);
    for (int i = 0; i < n; ++i) {
        if (alive[i]) {
            R.orig_to_new[i] = (int)R.new_to_orig.size();
            R.new_to_orig.push_back(i);
        }
    }
    int nr = (int)R.new_to_orig.size();
    R.sub.n = nr;
    R.sub.lin.assign(nr, 0);
    R.sub.quad.assign(nr, {});
    i128 c4 = K;
    for (int u = 0; u < nr; ++u) {
        int i = R.new_to_orig[u];
        c4 -= H[i];
        i128 lin2 = H[i];
        for (auto& [j, qij] : J[i]) {
            lin2 -= qij;
            if (j > i) {
                c4 += qij;
                int v = R.orig_to_new[j];
                R.sub.quad[u][v] = (i64)qij;
                R.sub.quad[v][u] = (i64)qij;
            }
        }
        if (lin2 % 2 != 0) {
            std::cerr << "CHECK FAILED: odd linear parity in apply_prop38_2\n";
            std::exit(6);
        }
        R.sub.lin[u] = (i64)(lin2 / 2);
    }
    if (c4 % 4 != 0) {
        std::cerr << "CHECK FAILED: non-divisible constant offset in apply_prop38_2\n";
        std::exit(6);
    }
    R.sub.offset = (i64)(c4 / 4);
    return R;
}

// Compute elimination ordering ("mindeg" or "minfill")
std::vector<int> compute_elim_order(const QUBO& Q, const std::string& mode, int& est_width, int width_cap) {
    int n = Q.n;
    std::vector<std::set<int>> g(n);
    for (int i = 0; i < n; ++i)
        for (auto& [j, q] : Q.quad[i]) g[i].insert(j);
    std::vector<char> alive(n, 1);
    std::vector<int> order;
    order.reserve(n);
    est_width = 0;

    for (int step = 0; step < n; ++step) {
        int best_u = -1;
        long long best_p1 = (1LL << 60), best_p2 = (1LL << 60);
        for (int u = 0; u < n; ++u) {
            if (!alive[u]) continue;
            long long d = (long long)g[u].size();
            if (mode == "mindeg") {
                if (d < best_p1) { best_p1 = d; best_u = u; if (d == 0) break; }
            } else {
                long long fill = 0;
                if (d <= 1) { best_p1 = 0; best_p2 = d; best_u = u; break; }
                std::vector<int> nb(g[u].begin(), g[u].end());
                for (size_t a = 0; a < nb.size(); ++a) {
                    for (size_t b = a + 1; b < nb.size(); ++b) {
                        if (!g[nb[a]].count(nb[b])) ++fill;
                    }
                }
                if (fill < best_p1 || (fill == best_p1 && d < best_p2)) {
                    best_p1 = fill; best_p2 = d; best_u = u;
                }
            }
        }
        int d = (int)g[best_u].size();
        if (d > est_width) est_width = d;
        if (est_width > width_cap) return {};
        order.push_back(best_u);
        alive[best_u] = 0;
        std::vector<int> nb(g[best_u].begin(), g[best_u].end());
        for (int v : nb) g[v].erase(best_u);
        g[best_u].clear();
        for (size_t a = 0; a < nb.size(); ++a) {
            for (size_t b = a + 1; b < nb.size(); ++b) {
                g[nb[a]].insert(nb[b]);
                g[nb[b]].insert(nb[a]);
            }
        }
    }
    return order;
}

// Exact bucket / variable elimination (Section 38.3.2, generalized to min-degree or min-fill, exact int64)
ElimResult solve_exact_ve(const QUBO& Q_in, const std::string& mode, int width_cap, size_t max_entries) {
    auto t0 = std::chrono::steady_clock::now();
    ElimResult res;
    ReducedQUBO R = apply_prop38_2(Q_in);
    res.p38_fixed = R.n_fixed;
    res.p38_aliased = R.n_aliased;
    const QUBO& Q = R.sub;

    if (Q.n == 0) {
        res.solved = true;
        res.optimum = Q.offset;
        res.witness.assign(Q_in.n, 0);
        for (int k = (int)R.ops.size() - 1; k >= 0; --k) {
            auto& op = R.ops[k];
            if (op.type == 0) res.witness[op.var] = op.val_or_flip;
            else res.witness[op.var] = res.witness[op.target] ^ op.val_or_flip;
        }
        res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }

    int est_w = 0;
    auto order = compute_elim_order(Q, mode, est_w, width_cap);
    res.max_width = est_w;
    if (order.empty()) {
        res.solved = false;
        res.reason = "width>" + std::to_string(width_cap);
        res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }

    // Build initial unary & binary factors
    std::vector<Factor> factors;
    for (int i = 0; i < Q.n; ++i) {
        if (Q.lin[i] != 0) {
            factors.push_back({{i}, {0, Q.lin[i]}});
        }
        for (auto& [j, q] : Q.quad[i]) {
            if (j > i) {
                factors.push_back({{i, j}, {0, 0, 0, q}});
            }
        }
    }

    struct TraceStep {
        int var;
        std::vector<int> scope; // remaining variables in bucket
        std::vector<uint8_t> best_bit; // bit-packed or 1 byte per entry
    };
    std::vector<TraceStep> trace;
    trace.reserve(Q.n);

    i64 const_val = Q.offset;
    size_t live_entries = 0;

    for (int v : order) {
        // Partition factors into bucket (containing v) and remaining
        std::vector<Factor> bucket, rest;
        for (auto& f : factors) {
            if (std::binary_search(f.scope.begin(), f.scope.end(), v)) bucket.push_back(std::move(f));
            else rest.push_back(std::move(f));
        }
        factors = std::move(rest);

        // Union of scopes minus v
        std::vector<int> new_scope;
        for (auto& f : bucket) {
            for (int u : f.scope) if (u != v) new_scope.push_back(u);
        }
        std::sort(new_scope.begin(), new_scope.end());
        new_scope.erase(std::unique(new_scope.begin(), new_scope.end()), new_scope.end());

        int w = (int)new_scope.size();
        if (w > res.max_width) res.max_width = w;
        if (w > width_cap) {
            res.solved = false;
            res.reason = "runtime_width>" + std::to_string(width_cap);
            return res;
        }
        size_t sz = 1ULL << w;
        if (res.total_table_entries + sz > max_entries) {
            res.solved = false;
            res.reason = "table_cap_exceeded";
            res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }

        // Precompute bit mappings for each factor in bucket
        struct FMap {
            const Factor* f;
            int v_bit; // bit position of v in f
            std::vector<int> other_dst_bits; // for each bit in f != v_bit, its bit position in new_scope
            std::vector<int> other_src_bits;
        };
        std::vector<FMap> fmaps;
        fmaps.reserve(bucket.size());
        for (auto& f : bucket) {
            FMap fm;
            fm.f = &f;
            fm.v_bit = -1;
            for (int k = 0; k < (int)f.scope.size(); ++k) {
                if (f.scope[k] == v) fm.v_bit = k;
                else {
                    int pos = (int)(std::lower_bound(new_scope.begin(), new_scope.end(), f.scope[k]) - new_scope.begin());
                    fm.other_src_bits.push_back(k);
                    fm.other_dst_bits.push_back(pos);
                }
            }
            fmaps.push_back(std::move(fm));
        }

        // Accumulate sum for v=0 and v=1 over all 2^w assignments of new_scope
        // Optimized: iterate per factor for binary/unary factors? Or directly sum!
        std::vector<i64> sum0(sz, 0), sum1(sz, 0);
        for (auto& fm : fmaps) {
            const auto& fv = fm.f->vals;
            int vb = 1 << fm.v_bit;
            int k_other = (int)fm.other_dst_bits.size();
            if (k_other == 0) {
                i64 c0 = fv[0], c1 = fv[vb];
                for (size_t mask = 0; mask < sz; ++mask) { sum0[mask] += c0; sum1[mask] += c1; }
            } else if (k_other == 1) {
                int db0 = fm.other_dst_bits[0];
                int sb0 = 1 << fm.other_src_bits[0];
                i64 c00 = fv[0], c01 = fv[sb0], c10 = fv[vb], c11 = fv[vb | sb0];
                size_t bit0 = 1ULL << db0;
                for (size_t mask = 0; mask < sz; ++mask) {
                    if (mask & bit0) { sum0[mask] += c01; sum1[mask] += c11; }
                    else { sum0[mask] += c00; sum1[mask] += c10; }
                }
            } else {
                // General factor: fast Gray/direct index computation
                const int* db = fm.other_dst_bits.data();
                const int* sb = fm.other_src_bits.data();
                for (size_t mask = 0; mask < sz; ++mask) {
                    size_t fidx = 0;
                    for (int t = 0; t < k_other; ++t) {
                        if ((mask >> db[t]) & 1ULL) fidx |= (1ULL << sb[t]);
                    }
                    sum0[mask] += fv[fidx];
                    sum1[mask] += fv[fidx | vb];
                }
            }
        }

        Factor nf;
        nf.scope = new_scope;
        nf.vals.resize(sz);
        TraceStep ts;
        ts.var = v;
        ts.scope = new_scope;
        ts.best_bit.resize(sz);
        for (size_t mask = 0; mask < sz; ++mask) {
            if (sum0[mask] <= sum1[mask]) {
                nf.vals[mask] = sum0[mask];
                ts.best_bit[mask] = 0;
            } else {
                nf.vals[mask] = sum1[mask];
                ts.best_bit[mask] = 1;
            }
        }
        res.total_table_entries += sz;
        trace.push_back(std::move(ts));

        if (w == 0) {
            const_val += nf.vals[0];
        } else {
            factors.push_back(std::move(nf));
        }
        live_entries = 0;
        for (auto& f : factors) live_entries += f.vals.size();
        if (live_entries > res.peak_table_entries) res.peak_table_entries = live_entries;
    }

    for (auto& f : factors) {
        if (!f.scope.empty()) {
            res.solved = false;
            res.reason = "CHECK_NONEMPTY_FACTOR";
            return res;
        }
        const_val += f.vals[0];
    }

    // Traceback
    std::vector<int> x_sub(Q.n, 0);
    for (int s = (int)trace.size() - 1; s >= 0; --s) {
        auto& ts = trace[s];
        size_t mask = 0;
        for (int k = 0; k < (int)ts.scope.size(); ++k) {
            if (x_sub[ts.scope[k]]) mask |= (1ULL << k);
        }
        x_sub[ts.var] = ts.best_bit[mask];
    }

    // Lift witness back to original Q_in coordinates
    std::vector<int> x_orig(Q_in.n, 0);
    for (int u = 0; u < Q.n; ++u) x_orig[R.new_to_orig[u]] = x_sub[u];
    for (int k = (int)R.ops.size() - 1; k >= 0; --k) {
        auto& op = R.ops[k];
        if (op.type == 0) x_orig[op.var] = op.val_or_flip;
        else x_orig[op.var] = x_orig[op.target] ^ op.val_or_flip;
    }

    i64 check_val = eval_qubo(Q_in, x_orig);
    if (check_val != const_val) {
        res.solved = false;
        res.reason = "CHECK_MISMATCH:" + std::to_string(const_val) + "!=" + std::to_string(check_val);
        return res;
    }
    res.solved = true;
    res.optimum = const_val;
    res.witness = std::move(x_orig);
    res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: exact_dp <qs_file> <mindeg|minfill> <width_cap> [max_entries]\n";
        return 1;
    }
    std::string path = argv[1];
    std::string mode = argv[2];
    int width_cap = std::stoi(argv[3]);
    size_t max_entries = (argc >= 5) ? std::stoull(argv[4]) : (1ULL << 28);

    QUBO Q;
    if (!load_qs_plain(path, Q)) {
        std::cerr << "Failed to load " << path << "\n";
        return 2;
    }
    auto res = solve_exact_ve(Q, mode, width_cap, max_entries);
    std::cout << "solved=" << (res.solved ? 1 : 0)
              << " mode=" << mode
              << " n=" << Q.n
              << " p38_fix=" << res.p38_fixed
              << " p38_alias=" << res.p38_aliased
              << " width=" << res.max_width
              << " total_entries=" << res.total_table_entries
              << " peak_entries=" << res.peak_table_entries
              << " opt=" << res.optimum
              << " ms=" << res.elapsed_ms
              << " reason=" << (res.solved ? "OK" : res.reason)
              << "\n";
    return 0;
}
