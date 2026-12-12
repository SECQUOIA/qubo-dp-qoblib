// Exact Twin-Count + Cardinality Layered Dynamic Programming for QOBLIB 06-portfolio (a010_*_b004) QUBOs!
// Combines Chapter 38 (layered frontier DP) + Chapter 50 (symmetric interaction-twin counts)
// + Chapter 55 (cardinality-constrained count frontier) + Exact O(20 * |S|) L1 Distance Transform!
// Self-verifying in exact __int128 arithmetic directly from raw .qs files:
//   1. Verifies exact twin symmetry and exact block/chain structure directly on the raw QUBO.
//   2. Verifies exact decomposition F(x) == P * sum_t (viol_c2^2 + viol_c3^2) + F_nonpen(x).
//   3. Proves via exact global lower bound on F_nonpen that NO constraint-violating point in {0,1}^n can beat opt!
//   4. Reconstructs full binary witness x* in {0,1}^n and verifies eval_raw_qs(x*) == DP_opt identically!
#include <algorithm>
#include <array>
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

static constexpr i64 INF64 = (1LL << 60);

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
        ++idx; // skip 'e'/'E'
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
    // Strip trailing zeros from digits and adjust exponent
    while (!digits.empty() && digits.back() == '0') {
        digits.pop_back();
        ++exp10;
    }
    long long net_exp = exp10 - frac_digits;
    if (net_exp < 0) return false; // non-integer value!
    if ((long long)digits.size() + net_exp > 19) return false; // exceeds int64 range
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

static std::string i128_to_string(i128 v) {
    if (v == 0) return "0";
    bool neg = (v < 0);
    __uint128_t mag = neg ? ((__uint128_t)(-(v + 1)) + 1) : (__uint128_t)v;
    std::string s;
    while (mag > 0) {
        s.push_back(char('0' + (int)(mag % 10)));
        mag /= 10;
    }
    if (neg) s.push_back('-');
    std::reverse(s.begin(), s.end());
    return s;
}

#define REQUIRE_CHECK(cond, msg, code)                                         \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::cerr << "CHECK FAILED (" #cond "): " << (msg) << "\n";        \
            return (code);                                                     \
        }                                                                      \
    } while (0)

struct RawQS {
    int n = 0;
    i64 offset = 0;
    std::vector<i64> lin;
    std::vector<std::map<int, i64>> quad; // full polynomial coeff q_ij = 2 * Q_ij
};

bool load_qs(const std::string& path, RawQS& R) {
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
                        std::cerr << "Non-integer or invalid ObjectiveOffset: " << tok << "\n";
                        return false;
                    }
                    R.offset = off_v;
                }
            }
            continue;
        }
        std::istringstream iss(line);
        if (!got_hdr) {
            std::string ntok, mtok, extra;
            if (!(iss >> ntok >> mtok) || (iss >> extra) ||
                !parse_strict_int(ntok, R.n) || !parse_strict_int(mtok, declared_m) ||
                R.n < 0 || declared_m < 0) return false;
            R.lin.assign(R.n, 0);
            R.quad.assign(R.n, {});
            got_hdr = true;
        } else {
            std::string itok, jtok, vtok, extra;
            int i = 0, j = 0;
            if (!(iss >> itok >> jtok >> vtok) || (iss >> extra) ||
                !parse_strict_int(itok, i) || !parse_strict_int(jtok, j)) {
                std::cerr << "Malformed .qs entry line: " << line << "\n";
                return false;
            }
            if (parsed_entries >= declared_m) {
                std::cerr << "ERROR: .qs entry count exceeds header declared " << declared_m << "\n";
                return false;
            }
            ++parsed_entries;
            i64 v = 0;
            if (!parse_exact_i64(vtok, v)) {
                std::cerr << "Non-integer or invalid coefficient: " << vtok << "\n";
                return false;
            }
            if (i < 1 || i > R.n || j < 1 || j > R.n) {
                std::cerr << "Out-of-range variable index in .qs: " << i << ", " << j << "\n";
                return false;
            }
            --i; --j;
            if (v == 0) continue;
            constexpr i128 SAFE_LIM = (i128)std::numeric_limits<i64>::max();
            if (i == j) {
                i128 sum = (i128)R.lin[i] + (i128)v;
                if (sum < -SAFE_LIM || sum > SAFE_LIM) {
                    std::cerr << "Aggregated linear coefficient overflows safe int64 range\n";
                    return false;
                }
                R.lin[i] = (i64)sum;
            } else {
                i128 qadd = (i128)2 * (i128)v;
                i128 sum = (i128)R.quad[i][j] + qadd;
                if (sum < -SAFE_LIM || sum > SAFE_LIM) {
                    std::cerr << "Aggregated quadratic coefficient overflows safe int64 range\n";
                    return false;
                }
                R.quad[i][j] = (i64)sum;
                R.quad[j][i] = (i64)sum;
            }
        }
    }
    if (!got_hdr) return false;
    if (parsed_entries != declared_m) {
        std::cerr << "ERROR: .qs entry count mismatch: header declared " << declared_m
                  << " entries but parsed " << parsed_entries << "\n";
        return false;
    }
    for (int i = 0; i < R.n; ++i)
        for (auto it = R.quad[i].begin(); it != R.quad[i].end(); )
            if (it->second == 0) it = R.quad[i].erase(it); else ++it;
    return true;
}

i128 eval_raw_qs(const RawQS& R, const std::vector<int>& x) {
    i128 val = R.offset;
    for (int i = 0; i < R.n; ++i) {
        if (x[i]) {
            val += R.lin[i];
            for (auto& [j, q] : R.quad[i]) if (j > i && x[j]) val += q;
        }
    }
    return val;
}

// State representation: 20 twin groups (10 assets x {+1, -1}), each count in {0,1,2,3}, sum <= B (4).
// Pack into uint64_t (2 bits per group -> 40 bits total!).
struct StateSpace {
    int G = 20;
    int UB = 3;
    int B = 4;
    std::vector<uint64_t> states;
    std::vector<int> state_sum;
    std::unordered_map<uint64_t, int> idx_of;
    // For fast L1 distance transform:
    // For each coord c in 0..G-1:
    //   dec_edges[c]: list of (src_idx, dst_idx) in DECREASING order of k_c (3->2->1)
    //   inc_edges[c]: list of (src_idx, dst_idx) in INCREASING order of k_c (0->1->2)
    std::vector<std::vector<std::pair<int, int>>> dec_edges;
    std::vector<std::vector<std::pair<int, int>>> inc_edges;

    void build(int G_, int UB_, int B_) {
        G = G_; UB = UB_; B = B_;
        states.clear(); state_sum.clear(); idx_of.clear();
        std::vector<int> cur(G, 0);
        auto dfs = [&](auto& self, int pos, int rem, uint64_t mask) -> void {
            if (pos == G) {
                int id = (int)states.size();
                states.push_back(mask);
                state_sum.push_back(B - rem);
                idx_of[mask] = id;
                return;
            }
            int lim = std::min(UB, rem);
            for (int v = 0; v <= lim; ++v) {
                self(self, pos + 1, rem - v, mask | ((uint64_t)v << (2 * pos)));
            }
        };
        dfs(dfs, 0, B, 0ULL);

        int S = (int)states.size();
        dec_edges.assign(G, {});
        inc_edges.assign(G, {});
        for (int c = 0; c < G; ++c) {
            // Decreasing k_c: v = UB down to 1
            for (int v = UB; v >= 1; --v) {
                for (int id = 0; id < S; ++id) {
                    int kc = (int)((states[id] >> (2 * c)) & 3ULL);
                    if (kc == v) {
                        uint64_t nmask = states[id] - (1ULL << (2 * c));
                        int nid = idx_of.at(nmask);
                        dec_edges[c].push_back({id, nid});
                    }
                }
            }
            // Increasing k_c: v = 0 up to UB-1 (only when sum < B)
            for (int v = 0; v < UB; ++v) {
                for (int id = 0; id < S; ++id) {
                    int kc = (int)((states[id] >> (2 * c)) & 3ULL);
                    if (kc == v && state_sum[id] < B) {
                        uint64_t nmask = states[id] + (1ULL << (2 * c));
                        int nid = idx_of.at(nmask);
                        inc_edges[c].push_back({id, nid});
                    }
                }
            }
        }
    }
};

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: solve_portfolio_dp <qs_file> [verify_only_witness_out]\n";
        return 1;
    }
    auto t0 = std::chrono::steady_clock::now();
    RawQS R;
    if (!load_qs(argv[1], R)) { std::cerr << "Failed to load\n"; return 2; }
    int n = R.n;

    // 1. Automatically partition variables into time-period blocks via big penalty edges (|q_ij| > 10^6)
    std::vector<char> vis(n, 0);
    std::vector<std::vector<int>> blocks;
    for (int i = 0; i < n; ++i) {
        if (vis[i]) continue;
        std::vector<int> comp;
        std::queue<int> q;
        vis[i] = 1; q.push(i);
        while (!q.empty()) {
            int u = q.front(); q.pop(); comp.push_back(u);
            for (auto& [w, val] : R.quad[u]) {
                if (std::llabs(val) > 1000000LL && !vis[w]) { vis[w] = 1; q.push(w); }
            }
        }
        std::sort(comp.begin(), comp.end());
        blocks.push_back(std::move(comp));
    }
    std::sort(blocks.begin(), blocks.end(), [](auto& a, auto& b) { return a[0] < b[0]; });
    int T = (int)blocks.size();
    if (T == 0) {
        std::cerr << "Empty QUBO: no period blocks (T == 0)\n";
        return 3;
    }
    for (auto& blk : blocks) {
        if ((int)blk.size() != 71) {
            std::cerr << "Unsupported block size " << blk.size() << " (expected 71 for a010_b004)\n";
            return 3;
        }
    }

    // 2. Verify exact 3-unit twin symmetry inside every block (20 twin groups: 6*a + {0,2,4} and 6*a + {1,3,5})
    //    and recover exact penalty P7 = 10^7, C = 10 (cash), B = 4 (asset budget) directly from coefficients!
    constexpr i64 P7 = 10000000LL;
    constexpr int C_CASH = 10;
    constexpr int B_MAX = 4;
    constexpr int G = 20;
    constexpr int UB = 3;

    // Verify exact penalty decomposition across all T blocks!
    // In each block blk[0..70]:
    //   asset vars: blk[0..59] -> group g = 2*a + par (a=0..9, par=0 => tau=+1, par=1 => tau=-1), copy m in {0,1,2} at 6*a + 2*m + par
    //   y (c2 slack): blk[60..63] with weights 1, 2, 4, 8
    //   s2 (c3 slack): blk[64..70] with weights 1, 2, 4, 8, 16, 32, 64
    // Let's check exact coefficients of c2_penalty + c3_penalty and subtract from R to get EXACT F_nonpen!
    std::vector<i64> nonpen_lin = R.lin;
    std::vector<std::map<int, i64>> nonpen_quad = R.quad;
    i128 nonpen_offset = R.offset;

    for (int t = 0; t < T; ++t) {
        const auto& blk = blocks[t];
        // Build coefficient vectors a_c2[0..70], a_c3[0..70]
        std::array<i64, 71> ac2{}, ac3{};
        for (int a = 0; a < 10; ++a) {
            for (int m = 0; m < 3; ++m) {
                ac2[6 * a + 2 * m + 0] = +1; // tau = +1
                ac2[6 * a + 2 * m + 1] = -1; // tau = -1
                ac3[6 * a + 2 * m + 0] = +1;
                ac3[6 * a + 2 * m + 1] = +1;
            }
        }
        for (int k = 0; k < 4; ++k) ac2[60 + k] = (1LL << k);
        for (int k = 0; k < 7; ++k) ac3[64 + k] = (1LL << k);

        // Penalty = P7 * ((ac2^T x - C_CASH)^2 + (ac3^T x - B_MAX)^2)
        constexpr i128 SAFE_NONPEN = (i128)std::numeric_limits<i64>::max();
        nonpen_offset -= (i128)P7 * (C_CASH * C_CASH + B_MAX * B_MAX);
        for (int i = 0; i < 71; ++i) {
            i128 pen_lin = (i128)P7 * (ac2[i] * ac2[i] - 2 * C_CASH * ac2[i] + ac3[i] * ac3[i] - 2 * B_MAX * ac3[i]);
            i128 res_l = (i128)nonpen_lin[blk[i]] - pen_lin;
            REQUIRE_CHECK(res_l >= -SAFE_NONPEN && res_l <= SAFE_NONPEN, "nonpen_lin overflows safe int64 range", 3);
            nonpen_lin[blk[i]] = (i64)res_l;
        }
        for (int i = 0; i < 71; ++i) {
            for (int j = i + 1; j < 71; ++j) {
                i128 pen_q = (i128)2 * P7 * (ac2[i] * ac2[j] + ac3[i] * ac3[j]);
                if (pen_q != 0) {
                    i128 res_q = (i128)nonpen_quad[blk[i]][blk[j]] - pen_q;
                    REQUIRE_CHECK(res_q >= -SAFE_NONPEN && res_q <= SAFE_NONPEN, "nonpen_quad overflows safe int64 range", 3);
                    nonpen_quad[blk[i]][blk[j]] = (i64)res_q;
                    nonpen_quad[blk[j]][blk[i]] = (i64)res_q;
                }
            }
        }
    }
    // Remove zeros from nonpen_quad
    for (int i = 0; i < n; ++i)
        for (auto it = nonpen_quad[i].begin(); it != nonpen_quad[i].end(); )
            if (it->second == 0) it = nonpen_quad[i].erase(it); else ++it;

    // Verify F_nonpen has NO huge coefficients AND verify twin symmetry + slack independence!
    // Specifically: verify s2 variables (64..70) have ZERO nonpen_lin and ZERO nonpen_quad!
    // Verify y variables (60..63) have ZERO nonpen_quad (pure linear cash interest)!
    for (int t = 0; t < T; ++t) {
        const auto& blk = blocks[t];
        for (int k = 64; k < 71; ++k) {
            REQUIRE_CHECK(nonpen_lin[blk[k]] == 0, "c3 slack has nonzero non-penalty linear term", 3);
            REQUIRE_CHECK(nonpen_quad[blk[k]].empty(), "c3 slack has nonzero non-penalty quadratic term", 3);
        }
        for (int k = 60; k < 64; ++k) {
            REQUIRE_CHECK(nonpen_quad[blk[k]].empty(), "c2 cash slack has nonzero non-penalty quadratic term", 3);
        }
        // Verify exact twin symmetry in F_nonpen!
        for (int g = 0; g < G; ++g) {
            int a = g / 2, par = g % 2;
            int u0 = blk[6 * a + par];
            int u1 = blk[6 * a + 2 + par];
            int u2 = blk[6 * a + 4 + par];
            REQUIRE_CHECK(nonpen_lin[u0] == nonpen_lin[u1] && nonpen_lin[u0] == nonpen_lin[u2],
                          "twin linear symmetry violation", 3);
            i64 qself = nonpen_quad[u0].count(u1) ? nonpen_quad[u0][u1] : 0;
            i64 q02 = nonpen_quad[u0].count(u2) ? nonpen_quad[u0][u2] : 0;
            i64 q12 = nonpen_quad[u1].count(u2) ? nonpen_quad[u1][u2] : 0;
            REQUIRE_CHECK(qself == q02 && qself == q12, "twin self-coupling symmetry violation", 3);
            for (int w : blk) {
                if (w == u0 || w == u1 || w == u2) continue;
                i64 qw0 = nonpen_quad[u0].count(w) ? nonpen_quad[u0][w] : 0;
                i64 qw1 = nonpen_quad[u1].count(w) ? nonpen_quad[u1][w] : 0;
                i64 qw2 = nonpen_quad[u2].count(w) ? nonpen_quad[u2][w] : 0;
                REQUIRE_CHECK(qw0 == qw1 && qw0 == qw2, "twin cross-group symmetry violation", 3);
            }
        }
    }

    // Extract cross-block edges & verify strictly adjacent (t, t+1), 1-to-1 same slot, twin-uniform, and q <= 0!
    std::vector<int> blk_of(n, -1), slot_of(n, -1);
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < 71; ++s) { blk_of[blocks[t][s]] = t; slot_of[blocks[t][s]] = s; }
    }
    // cross_q[t][g] = q_{u, v} <= 0 between twin group g at block t and block t+1
    std::vector<std::array<i64, G>> cross_q(T > 0 ? T - 1 : 0);
    for (int t = 0; t < T - 1; ++t) cross_q[t].fill(0);
    for (int i = 0; i < n; ++i) {
        for (auto& [j, q] : nonpen_quad[i]) {
            if (j <= i) continue;
            if (blk_of[i] != blk_of[j]) {
                int t1 = std::min(blk_of[i], blk_of[j]);
                int t2 = std::max(blk_of[i], blk_of[j]);
                REQUIRE_CHECK(t2 == t1 + 1, "non-adjacent cross-period edge", 3);
                REQUIRE_CHECK(slot_of[i] == slot_of[j] && slot_of[i] < 60, "mismatched or slack cross-period edge", 3);
                REQUIRE_CHECK(q <= 0, "positive cross-period edge violates L1 transform", 3);
                int s = slot_of[i];
                int a = s / 6, par = s % 2;
                int g = 2 * a + par;
                if (cross_q[t1][g] == 0) cross_q[t1][g] = q;
                else REQUIRE_CHECK(cross_q[t1][g] == q, "non-uniform twin cross-period weight", 3);
            }
        }
    }
    // Verify all 3 twin copies have the same cross_q[t][g]
    for (int t = 0; t < T - 1; ++t) {
        for (int g = 0; g < G; ++g) {
            int a = g / 2, par = g % 2;
            for (int m = 0; m < 3; ++m) {
                int u = blocks[t][6 * a + 2 * m + par];
                int v = blocks[t + 1][6 * a + 2 * m + par];
                i64 q = nonpen_quad[u].count(v) ? nonpen_quad[u][v] : 0;
                REQUIRE_CHECK(q == cross_q[t][g], "missing or mismatched twin copy cross-period edge", 3);
            }
            REQUIRE_CHECK(cross_q[t][g] % 2 == 0, "odd cross-period weight", 3);
        }
    }

    // 3. Compute EXACT Certified Global Lower Bound on F_nonpen(x) over the ENTIRE cube {0,1}^n!
    //    Notice: F_nonpen(x) = nonpen_offset + sum_i nonpen_lin[i] x_i + sum_{i<j} nonpen_quad[i][j] x_i x_j.
    //    Even tighter than summing all negatives: for each period t, the intra-period risk quadratic is PSD?
    //    First compute the trivial 100%-elementary sum of all negative linear + negative quadratic terms!
    i128 trivial_nonpen_lb = nonpen_offset;
    for (int i = 0; i < n; ++i) {
        if (nonpen_lin[i] < 0) trivial_nonpen_lb += nonpen_lin[i];
        for (auto& [j, q] : nonpen_quad[i]) {
            if (j > i && q < 0) trivial_nonpen_lb += q;
        }
    }

    // 4. Build exact feasible state space (10,606 states!)
    StateSpace SS;
    SS.build(G, UB, B_MAX);
    int S = (int)SS.states.size();

    // Precompute per-period reduced node costs for all S states!
    // Remember: cross_q[t][g] * min(k_t, k_{t+1}) = (cross_q[t][g]/2)*k_t + (cross_q[t][g]/2)*k_{t+1} + (-cross_q[t][g]/2)*|k_{t+1} - k_t|
    // Also remember: for feasible state k in period t:
    //   cash y_val = C_CASH - sum_{a=0..9} (k_{2a} - k_{2a+1}) in [6, 14] subset [0, 15],
    //   and cash interest = sum_{b=0..3} nonpen_lin[blk[60+b]] * ((y_val >> b) & 1)!
    //   Within period t, for twin counts k_0..k_{19}:
    //     sum_g (nonpen_lin[g] * k_g + q_self[g] * k_g*(k_g - 1)/2) + sum_{g < h} q_gh * k_g * k_h!
    std::vector<std::vector<i128>> node_cost(T, std::vector<i128>(S, 0));
    std::vector<std::array<i128, G>> t_lin(T);
    std::vector<std::array<i64, G>> t_qself(T);
    std::vector<std::array<std::array<i64, G>, G>> t_qgh(T);
    std::vector<std::array<i64, 4>> t_ylin(T);

    for (int t = 0; t < T; ++t) {
        const auto& blk = blocks[t];
        for (int b = 0; b < 4; ++b) t_ylin[t][b] = nonpen_lin[blk[60 + b]];
        for (int g = 0; g < G; ++g) {
            int a = g / 2, par = g % 2;
            int u0 = blk[6 * a + par];
            int u1 = blk[6 * a + 2 + par];
            i128 lin_g = (i128)nonpen_lin[u0];
            if (t > 0) lin_g += (i128)cross_q[t - 1][g] / 2;
            if (t + 1 < T) lin_g += (i128)cross_q[t][g] / 2;
            t_lin[t][g] = lin_g;
            t_qself[t][g] = nonpen_quad[u0].count(u1) ? nonpen_quad[u0][u1] : 0;
            for (int h = g + 1; h < G; ++h) {
                int ah = h / 2, parh = h % 2;
                int v0 = blk[6 * ah + parh];
                t_qgh[t][g][h] = nonpen_quad[u0].count(v0) ? nonpen_quad[u0][v0] : 0;
            }
        }
        // Evaluate all S states fast by extracting active nonzeros (at most 4 active groups per state!)
        for (int id = 0; id < S; ++id) {
            uint64_t mask = SS.states[id];
            int act_g[4], act_k[4], na = 0;
            int net_pos = 0;
            uint64_t tmp = mask;
            for (int g = 0; tmp != 0; ++g, tmp >>= 2) {
                int kg = (int)(tmp & 3ULL);
                if (kg > 0) {
                    act_g[na] = g; act_k[na] = kg; na++;
                    net_pos += (g & 1) ? -kg : kg;
                }
            }
            int y_val = C_CASH - net_pos;
            REQUIRE_CHECK(y_val >= 0 && y_val <= 15, "cash slack out of 4-bit range", 3);
            i128 cost128 = 0;
            for (int b = 0; b < 4; ++b) if ((y_val >> b) & 1) cost128 += (i128)t_ylin[t][b];
            for (int p = 0; p < na; ++p) {
                int g = act_g[p], kg = act_k[p];
                cost128 += t_lin[t][g] * kg;
                if (kg >= 2) cost128 += (i128)t_qself[t][g] * (kg * (kg - 1) / 2);
                for (int q = p + 1; q < na; ++q) {
                    cost128 += (i128)t_qgh[t][g][act_g[q]] * kg * act_k[q];
                }
            }
            node_cost[t][id] = cost128;
        }
    }

    // 5. Run EXACT Layered DP over t = 0..T-1 using Exact 2-Pass L1 Distance Transform in i128!
    std::vector<i128> dp = node_cost[0];
    // Store parent state indices for exact traceback!
    std::vector<std::vector<int>> parent(T, std::vector<int>(S, -1));
    std::vector<int> cur_src(S);

    for (int t = 0; t < T - 1; ++t) {
        bool all_zero = true;
        for (int c = 0; c < G; ++c) if (cross_q[t][c] != 0) { all_zero = false; break; }
        if (all_zero) {
            int best_prev = (int)(std::min_element(dp.begin(), dp.end()) - dp.begin());
            i128 best_v = dp[best_prev];
            for (int id = 0; id < S; ++id) {
                dp[id] = best_v + node_cost[t + 1][id];
                parent[t + 1][id] = best_prev;
            }
            continue;
        }
        std::vector<i128> h = dp;
        std::iota(cur_src.begin(), cur_src.end(), 0);
        // Pass 1: decreasing k_c for c = 0..G-1 (including w == 0 for free coordinate transitions!)
        for (int c = 0; c < G; ++c) {
            i128 w = -(i128)cross_q[t][c] / 2;
            for (auto& [u, v] : SS.dec_edges[c]) {
                i128 cand = h[u] + w;
                if (cand < h[v]) { h[v] = cand; cur_src[v] = cur_src[u]; }
            }
        }
        // Pass 2: increasing k_c for c = 0..G-1 (including w == 0 for free coordinate transitions!)
        for (int c = 0; c < G; ++c) {
            i128 w = -(i128)cross_q[t][c] / 2;
            for (auto& [u, v] : SS.inc_edges[c]) {
                i128 cand = h[u] + w;
                if (cand < h[v]) { h[v] = cand; cur_src[v] = cur_src[u]; }
            }
        }
        for (int id = 0; id < S; ++id) {
            dp[id] = h[id] + node_cost[t + 1][id];
            parent[t + 1][id] = cur_src[id];
        }
    }

    int best_last = (int)(std::min_element(dp.begin(), dp.end()) - dp.begin());
    i128 dp_opt = dp[best_last] + nonpen_offset;

    // 6. Traceback optimal state sequence and reconstruct full n-bit binary witness x* in {0,1}^n!
    std::vector<int> opt_state(T, 0);
    opt_state[T - 1] = best_last;
    for (int t = T - 1; t >= 1; --t) opt_state[t - 1] = parent[t][opt_state[t]];

    std::vector<int> x_star(n, 0);
    for (int t = 0; t < T; ++t) {
        const auto& blk = blocks[t];
        uint64_t mask = SS.states[opt_state[t]];
        int sum_k = 0, net_pos = 0;
        for (int g = 0; g < G; ++g) {
            int kg = (int)((mask >> (2 * g)) & 3ULL);
            sum_k += kg;
            net_pos += (g & 1) ? -kg : kg;
            int a = g / 2, par = g % 2;
            // Canonical prefix filling: m = 0 .. kg-1!
            for (int m = 0; m < kg; ++m) x_star[blk[6 * a + 2 * m + par]] = 1;
        }
        int y_val = C_CASH - net_pos;
        int s2_val = B_MAX - sum_k;
        for (int b = 0; b < 4; ++b) if ((y_val >> b) & 1) x_star[blk[60 + b]] = 1;
        for (int b = 0; b < 7; ++b) if ((s2_val >> b) & 1) x_star[blk[64 + b]] = 1;
    }

    // 7. INDEPENDENT EXACT RAW-QUBO EVALUATION CHECK!
    i128 raw_eval = eval_raw_qs(R, x_star);
    REQUIRE_CHECK(raw_eval == dp_opt, "reconstructed witness objective does not match DP optimum", 6);

    if (argc >= 3) {
        std::ofstream out(argv[2]);
        if (!out) { std::cerr << "Failed to open witness output " << argv[2] << "\n"; return 4; }
        for (int i = 0; i < n; ++i) {
            out << "x#" << (i + 1) << "  " << x_star[i] << "\n";
        }
        out.flush();
        if (!out) { std::cerr << "Failed writing witness output " << argv[2] << "\n"; return 4; }
    }

    // 8. CHECK GLOBAL INFEASIBILITY-EXCLUSION CERTIFICATE!
    //    Any point violating c2 or c3 in any period has objective >= F_nonpen_lb + P7.
    //    First check the 1-line exact integer elementwise lower bound `trivial_nonpen_lb`.
    //    If insufficient (e.g. large risk weight lambda where off-diagonal covariance entries are negative
    //    but the 20x20 twin risk matrix M_t is nearly PSD), compute a 100% exact i128 certified spectral
    //    lower bound on integer matrix M_int:
    //      Use Jacobi + Cholesky in long double strictly as an untrusted oracle to propose (mu_scaled, L_int),
    //      then verify in EXACT i128 integer arithmetic:
    //        B = S^2 * M_int - (mu_scaled * S) * I - L_int * L_int^T
    //      Since L_int * L_int^T >= 0 identically, exact integer Gershgorin on symmetric B yields:
    //        g_B = min_i (B_{ii} - sum_{j != i} |B_{ij}|)  =>  lambda_min(M_int) >= (mu_scaled * S + g_B) / S^2.
    //      This certificate does not depend on floating-point precision (works identically when long double
    //      is binary64 or 80-bit extended) and falls back cleanly to exact i128 Gershgorin if out of range.
    auto div_floor_i128 = [](i128 a, i128 b) -> i128 {
        if (a >= 0) return a / b;
        return -(((-a) + b - 1) / b);
    };

    auto certified_eig_contrib_90_i128 = [&](const std::array<std::array<i64, G>, G>& M_int,
                                             i128 exact_gersh_contrib) -> i128 {
        i128 max_abs = 0;
        for (int i = 0; i < G; ++i) {
            for (int j = 0; j < G; ++j) {
                i128 a = (M_int[i][j] < 0) ? -(i128)M_int[i][j] : (i128)M_int[i][j];
                if (a > max_abs) max_abs = a;
            }
        }
        // Zero matrix: lambda_min = 0 -> exact contribution 0.
        if (max_abs == 0) return std::max<i128>(exact_gersh_contrib, 0);
        // If matrix entries exceed 1e13, skip scaled Cholesky verification and rely on exact i128 Gershgorin.
        const i128 MAX_MAT_ENTRY = (i128)10000000000000LL; // 1e13
        if (max_abs > MAX_MAT_ENTRY) return exact_gersh_contrib;

        std::array<std::array<long double, G>, G> M{};
        for (int i = 0; i < G; ++i)
            for (int j = 0; j < G; ++j)
                M[i][j] = (long double)M_int[i][j];

        // Untrusted oracle: cyclic Jacobi on symmetric 20x20 matrix to propose approx_min
        std::array<std::array<long double, G>, G> A = M;
        for (int sweep = 0; sweep < 50; ++sweep) {
            long double off = 0.0L;
            for (int p = 0; p < G; ++p)
                for (int q = p + 1; q < G; ++q)
                    off += A[p][q] * A[p][q];
            if (off <= 1e-24L) break;
            for (int p = 0; p < G; ++p) {
                for (int q = p + 1; q < G; ++q) {
                    long double apq = A[p][q];
                    if (std::fabs(apq) <= 1e-18L) continue;
                    long double tau = (A[q][q] - A[p][p]) / (2.0L * apq);
                    long double t = (tau >= 0.0L)
                        ? (1.0L / (tau + std::sqrt(1.0L + tau * tau)))
                        : (-1.0L / (-tau + std::sqrt(1.0L + tau * tau)));
                    long double c = 1.0L / std::sqrt(1.0L + t * t);
                    long double s = t * c;
                    long double app = A[p][p], aqq = A[q][q];
                    A[p][p] = app - t * apq;
                    A[q][q] = aqq + t * apq;
                    A[p][q] = A[q][p] = 0.0L;
                    for (int r = 0; r < G; ++r) {
                        if (r == p || r == q) continue;
                        long double arp = A[r][p], arq = A[r][q];
                        A[r][p] = A[p][r] = c * arp - s * arq;
                        A[r][q] = A[q][r] = s * arp + c * arq;
                    }
                }
            }
        }
        long double approx_min = A[0][0];
        for (int i = 1; i < G; ++i) approx_min = std::min(approx_min, A[i][i]);
        if (!std::isfinite(approx_min)) return exact_gersh_contrib;

        long double frob_M = 0.0L;
        for (int i = 0; i < G; ++i)
            for (int j = 0; j < G; ++j)
                frob_M += M[i][j] * M[i][j];
        frob_M = std::sqrt(frob_M);

        constexpr i128 SCALE_K = 1024;
        constexpr i128 SCALE_K2 = SCALE_K * SCALE_K; // 1,048,576
        const i128 MAX_L_ENTRY = (i128)100000000000000LL; // 1e14 => 20 * (1e14)^2 = 2e29 << INT128_MAX
        const i128 MAX_MU_SCALED = (i128)100000000000000000LL; // 1e17

        i128 best_contrib = exact_gersh_contrib;
        long double delta = std::max(1.0L, 1e-6L * frob_M);
        for (int attempt = 0; attempt < 6; ++attempt) {
            long double mu_ld = approx_min - delta;
            if (!std::isfinite(mu_ld)) break;
            long double mu_s_ld = std::floor(mu_ld * (long double)SCALE_K);
            if (!std::isfinite(mu_s_ld) || std::fabs(mu_s_ld) > (long double)MAX_MU_SCALED) {
                delta *= 4.0L;
                continue;
            }
            i128 mu_scaled = (i128)mu_s_ld;
            long double mu_exact_ld = (long double)mu_scaled / (long double)SCALE_K;

            // Approximate Cholesky of M - mu * I
            std::array<std::array<long double, G>, G> Lf{};
            bool ok = true;
            for (int i = 0; i < G && ok; ++i) {
                for (int j = 0; j <= i; ++j) {
                    long double sum = (i == j) ? (M[i][i] - mu_exact_ld) : M[i][j];
                    for (int k = 0; k < j; ++k) sum -= Lf[i][k] * Lf[j][k];
                    if (i == j) {
                        if (!(sum > 0.0L) || !std::isfinite(sum)) { ok = false; break; }
                        Lf[i][i] = std::sqrt(sum);
                    } else {
                        Lf[i][j] = sum / Lf[j][j];
                    }
                }
            }
            if (!ok) {
                delta *= 4.0L;
                continue;
            }

            // Quantize Lf * SCALE_K to exact integer i128 matrix L_int
            std::array<std::array<i128, G>, G> Lint{};
            bool quant_ok = true;
            for (int i = 0; i < G && quant_ok; ++i) {
                for (int j = 0; j <= i; ++j) {
                    long double scaled_l = Lf[i][j] * (long double)SCALE_K;
                    if (!std::isfinite(scaled_l) || std::fabs(scaled_l) > (long double)MAX_L_ENTRY) {
                        quant_ok = false;
                        break;
                    }
                    Lint[i][j] = (i128)std::llround(scaled_l);
                }
            }
            if (!quant_ok) {
                delta *= 4.0L;
                continue;
            }

            // Exact i128 residual matrix B = SCALE_K2 * M_int - (mu_scaled * SCALE_K) * I - Lint * Lint^T
            // Exact i128 Gershgorin lower bound g_B <= lambda_min(B)
            i128 g_B = 0;
            bool g_init = false;
            for (int i = 0; i < G; ++i) {
                i128 diag_B = 0;
                i128 row_off = 0;
                for (int j = 0; j < G; ++j) {
                    i128 llt = 0;
                    int klim = std::min(i, j);
                    for (int k = 0; k <= klim; ++k) llt += Lint[i][k] * Lint[j][k];
                    i128 target = SCALE_K2 * (i128)M_int[i][j];
                    if (i == j) target -= mu_scaled * SCALE_K;
                    i128 bij = target - llt;
                    if (i == j) diag_B = bij;
                    else row_off += (bij < 0) ? -bij : bij;
                }
                i128 row_lb = diag_B - row_off;
                if (!g_init || row_lb < g_B) {
                    g_B = row_lb;
                    g_init = true;
                }
            }
            // Exact rational lower bound: lambda_min(M_int) >= cert_num / SCALE_K2
            i128 cert_num = mu_scaled * SCALE_K + g_B;
            i128 contrib = (cert_num >= 0)
                ? (i128)0
                : div_floor_i128((i128)90 * cert_num, SCALE_K2);
            if (contrib > best_contrib) best_contrib = contrib;
            break;
        }
        return best_contrib;
    };

    i128 spec_nonpen_lb = nonpen_offset;
    for (int t = 0; t < T - 1; ++t) {
        for (int g = 0; g < G; ++g) {
            if (cross_q[t][g] < 0) spec_nonpen_lb += (i128)3 * cross_q[t][g];
        }
    }
    for (int t = 0; t < T; ++t) {
        const auto& blk = blocks[t];
        std::array<std::array<i64, G>, G> M_int{};
        // Exact integer Gershgorin floor for lambda_min(M_int) (always sound even for huge |M_ij|)
        i128 gersh_min_i128 = 0;
        bool gersh_init = false;
        for (int g = 0; g < G; ++g) {
            int a = g / 2, par = g % 2;
            int u0 = blk[6 * a + par];
            M_int[g][g] = t_qself[t][g];
            // Exact i128 linear contribution: 3 * (nonpen_lin[u0] - 0.5 * qself) = floor(3 * (2*lin - qself) / 2)
            i128 twice_lin_adj = (i128)2 * (i128)nonpen_lin[u0] - (i128)t_qself[t][g];
            if (twice_lin_adj < 0) {
                spec_nonpen_lb += div_floor_i128((i128)3 * twice_lin_adj, (i128)2);
            }
            i128 row_off = 0;
            for (int h = 0; h < G; ++h) {
                if (h == g) continue;
                i64 qv = (h > g) ? t_qgh[t][g][h] : t_qgh[t][h][g];
                row_off += (qv < 0) ? -(i128)qv : (i128)qv;
                if (h > g) M_int[g][h] = M_int[h][g] = qv;
            }
            i128 g_bound = (i128)t_qself[t][g] - row_off;
            if (!gersh_init || g_bound < gersh_min_i128) {
                gersh_min_i128 = g_bound;
                gersh_init = true;
            }
        }
        // Exact i128 cash linear terms
        for (int b = 0; b < 4; ++b) {
            if (t_ylin[t][b] < 0) spec_nonpen_lb += (i128)t_ylin[t][b];
        }
        // Exact i128 Gershgorin vs exact i128 Cholesky+Gershgorin spectral bound
        i128 exact_gersh_contrib = (gersh_min_i128 < 0) ? ((i128)90 * gersh_min_i128) : (i128)0;
        spec_nonpen_lb += certified_eig_contrib_90_i128(M_int, exact_gersh_contrib);
    }

    i128 best_nonpen_lb = std::max(trivial_nonpen_lb, spec_nonpen_lb);
    bool global_cert_proved = (best_nonpen_lb + (i128)P7 > dp_opt);

    i128 worst_period_drop = 0;
    for (int t = 0; t < T; ++t) {
        const auto& blk = blocks[t];
        i128 min_nonpen_t = 0;
        for (int i = 0; i < 71; ++i) {
            int u = blk[i];
            if (nonpen_lin[u] < 0) min_nonpen_t += nonpen_lin[u];
            for (auto& [v, q] : nonpen_quad[u]) {
                if (q < 0) {
                    if (blk_of[v] == t && v > u) min_nonpen_t += q;
                    else if (blk_of[v] != t) min_nonpen_t += q;
                }
            }
        }
        if (min_nonpen_t < worst_period_drop) worst_period_drop = min_nonpen_t;
    }

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "n=" << n
              << " T=" << T
              << " S=" << S
              << " opt=" << i128_to_string(dp_opt)
              << " raw_chk=" << (raw_eval == dp_opt ? "EXACT" : "FAIL")
              << " nonpen_lb=" << i128_to_string(best_nonpen_lb)
              << " cert_global=" << (global_cert_proved ? "PROVED" : "NEED_TIGHTER")
              << " worst_blk_nonpen_lb=" << i128_to_string(worst_period_drop)
              << " ms=" << std::fixed << std::setprecision(2) << ms
              << "\n";
    return global_cert_proved ? 0 : 5;
}
