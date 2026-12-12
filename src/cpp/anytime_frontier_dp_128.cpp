// Anytime Interruptible Frontier DP with Backward WMB Suffix Lower Bounds & Exact State Pruning
// Directly implements & evaluates the open extension in Chapter 38.6 / Appendix A.35:
//   - Precomputes certified suffix lower bounds R_i(x_{A_i}) via fast backward WMB-MM (width W_back <= 10)
//   - Runs forward frontier DP (Eq. 38.1), emitting a certified global lower bound LB_i at EVERY stage i!
//   - Prunes every frontier state with T_i(a) + R_i(a) > U (exact incumbent from fast 1-flip local search)
//   - Measures BOTH anytime LB_i progression (if interrupted at 25%, 50%, 75%) AND peak state-space reduction!
#include <algorithm>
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
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using i64 = int64_t;
using i128 = __int128_t;
using u128 = __uint128_t;

static constexpr i128 SCALE = 1024;
static constexpr i128 INF128 = ((i128)1 << 115);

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

static bool parse_strict_int(const std::string& tok, int& out) {
    i64 v = 0;
    if (!parse_exact_i64(tok, v)) return false;
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) return false;
    out = (int)v;
    return true;
}

static bool parse_strict_size(const std::string& tok, size_t& out) {
    i64 v = 0;
    if (!parse_exact_i64(tok, v) || v <= 0) return false;
    out = (size_t)v;
    return true;
}

static bool load_witness_file(const std::string& path, int n, std::vector<int>& x) {
    std::ifstream in(path);
    if (!in) return false;
    x.assign(n, -1);
    std::string line;
    bool any_xhash = false;
    std::string bits;
    while (std::getline(in, line)) {
        size_t p = line.find_first_not_of(" \t\r\n");
        if (p == std::string::npos || line[p] == '#') continue;
        std::istringstream iss(line);
        std::string t0;
        if (!(iss >> t0)) continue;
        if (t0.rfind("x#", 0) == 0) {
            any_xhash = true;
            int idx_1 = 0;
            if (!parse_strict_int(t0.substr(2), idx_1)) return false;
            int idx = idx_1 - 1;
            int val = -1;
            if (!(iss >> val) || idx < 0 || idx >= n || (val != 0 && val != 1)) return false;
            x[idx] = val;
        } else {
            for (char c : t0) {
                if (c == '0' || c == '1') bits.push_back(c);
                else return false;
            }
            std::string rest;
            while (iss >> rest) {
                for (char c : rest) {
                    if (c == '0' || c == '1') bits.push_back(c);
                    else return false;
                }
            }
        }
    }
    if (any_xhash) {
        for (int v : x) if (v < 0) return false;
        return true;
    }
    if ((int)bits.size() != n) return false;
    for (int i = 0; i < n; ++i) x[i] = (bits[i] == '1') ? 1 : 0;
    return true;
}

struct QUBO {
    int n = 0;
    i64 offset = 0;
    std::vector<i64> lin;
    std::vector<std::map<int, i64>> quad;
};

bool load_qs(const std::string& path, QUBO& Q) {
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
                        std::cerr << "ERROR: Non-integer ObjectiveOffset: " << tok << "\n";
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
                Q.n <= 0 || declared_m < 0) return false;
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
                std::cerr << "ERROR: Non-integer coefficient: " << vtok << "\n";
                return false;
            }
            if (i < 1 || i > Q.n || j < 1 || j > Q.n) return false;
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
    if (abs_sum > ((i128)1 << 95)) {
        std::cerr << "ERROR: Cumulative QUBO objective magnitude exceeds safe i128 scaled range\n";
        return false;
    }
    return true;
}

// Generate canonical thin-level round-robin break minimization QUBO for n_teams (even >= 4)
// Exact Chapter 38.3.4 structure: n_teams*(n_teams-1)/2 vars, n_teams-1 levels of size n_teams/2,
// 2-regular bipartite slot graphs, zero spin fields h_i = 0, exact frontier width = n_teams/2 + 1!
// Objective: minimize total home/away breaks across consecutive rounds (each break = (1 + eps * s_u * s_v)/2).
QUBO make_round_robin_breaks(int n_teams, int seed = 42) {
    if (n_teams < 4 || n_teams % 2 != 0) {
        std::cerr << "ERROR: n_teams must be even and >= 4 (got " << n_teams << ")\n";
        std::exit(1);
    }
    int64_t R64 = (int64_t)n_teams - 1;
    int64_t M64 = (int64_t)n_teams / 2;
    if (R64 > 0 && M64 > 10000000LL / R64) {
        std::cerr << "ERROR: n_teams too large (R*M exceeds safe limit): " << n_teams << "\n";
        std::exit(1);
    }
    int R = (int)R64;
    int M = (int)M64;
    QUBO Q;
    Q.n = (int)(R64 * M64);
    Q.offset = 0;
    Q.lin.assign(Q.n, 0);
    Q.quad.assign(Q.n, {});

    // Circle method single round-robin timetable
    std::vector<std::vector<std::pair<int, int>>> rounds(R);
    std::vector<int> ring(n_teams - 1);
    std::iota(ring.begin(), ring.end(), 1);
    std::mt19937 rng(seed);
    std::vector<int> team_at_round(n_teams, -1);

    // Build matches per round, randomizing which team is "first" (orientation sign eps = +-1)
    std::vector<std::vector<int>> team_match(n_teams, std::vector<int>(R, -1));
    std::vector<std::vector<int>> team_sign(n_teams, std::vector<int>(R, 1));
    for (int r = 0; r < R; ++r) {
        // Match 0: team 0 vs ring[0]
        auto add_match = [&](int idx, int a, int b) {
            if (rng() & 1) std::swap(a, b);
            int vid = r * M + idx;
            team_match[a][r] = vid; team_sign[a][r] = +1; // s_vid = +1 => a is Home
            team_match[b][r] = vid; team_sign[b][r] = -1; // s_vid = +1 => b is Away
        };
        add_match(0, 0, ring[0]);
        for (int k = 1; k < M; ++k) {
            add_match(k, ring[k], ring[n_teams - 1 - k]);
        }
        std::rotate(ring.begin(), ring.begin() + 1, ring.end());
    }

    // Break indicator for team t between round r and r+1:
    // Both home or both away <=> (team_sign[t][r]*s_u) == (team_sign[t][r+1]*s_v)
    // Break = (1 + eps * s_u * s_v) / 2, where eps = team_sign[t][r]*team_sign[t][r+1] in {-1,+1}.
    // In {0,1} coordinates (s = 2x - 1):
    //   s_u s_v = 4 x_u x_v - 2 x_u - 2 x_v + 1
    //   (1 + eps * s_u s_v)/2 = (1 + eps)/2 - eps * x_u - eps * x_v + 2 * eps * x_u x_v
    // Wait: let's double it (or keep exact integer breaks! Notice (1+eps)/2 is 0 or 1, -eps is integer, 2*eps is integer!)
    for (int t = 0; t < n_teams; ++t) {
        for (int r = 0; r < R - 1; ++r) {
            int u = team_match[t][r];
            int v = team_match[t][r + 1];
            int eps = team_sign[t][r] * team_sign[t][r + 1];
            Q.offset += (1 + eps) / 2;
            Q.lin[u] += -eps;
            Q.lin[v] += -eps;
            Q.quad[u][v] += 2 * eps;
            Q.quad[v][u] += 2 * eps;
        }
    }
    for (int i = 0; i < Q.n; ++i)
        for (auto it = Q.quad[i].begin(); it != Q.quad[i].end(); )
            if (it->second == 0) it = Q.quad[i].erase(it); else ++it;
    return Q;
}

i128 eval_qubo(const QUBO& Q, const std::vector<int>& x) {
    i128 val = (i128)Q.offset;
    for (int i = 0; i < Q.n; ++i) {
        if (x[i]) {
            val += (i128)Q.lin[i];
            for (auto& [j, q] : Q.quad[i]) if (j > i && x[j]) val += (i128)q;
        }
    }
    return val;
}

// Fast multi-start 1-flip local search for incumbent upper bound U
i128 fast_heuristic_ub(const QUBO& Q, std::vector<int>& best_x, int restarts = 40) {
    int n = Q.n;
    std::mt19937 rng(12345);
    bool has_best = false;
    i128 best_val = 0;
    best_x.assign(n, 0);
    std::vector<int> x(n);
    for (int r = 0; r < restarts; ++r) {
        for (int i = 0; i < n; ++i) x[i] = (r == 0) ? 0 : (rng() & 1);
        i128 cur = eval_qubo(Q, x);
        // 1-flip greedy polish
        for (int it = 0; it < 20 * n; ++it) {
            int best_i = -1;
            i128 best_delta = 0;
            for (int i = 0; i < n; ++i) {
                i128 d = (i128)Q.lin[i];
                for (auto& [j, q] : Q.quad[i]) if (x[j]) d += (i128)q;
                i128 delta = x[i] ? -d : d;
                if (delta < best_delta) { best_delta = delta; best_i = i; }
            }
            if (best_i == -1) break;
            x[best_i] ^= 1;
            cur += best_delta;
        }
        if (!has_best || cur < best_val) { best_val = cur; best_x = x; has_best = true; }
    }
    if (eval_qubo(Q, best_x) != best_val) {
        std::cerr << "CHECK FAILED: fast_heuristic_ub witness mismatch\n";
        std::exit(6);
    }
    return best_val;
}

// Compute frontier-minimizing ordering:
//   - For thin-level graphs: exact Proposition 38.5 surplus path/cycle walk!
//   - Otherwise: greedy min-frontier / RCM ordering!
std::vector<int> compute_frontier_order(const QUBO& Q, bool& used_thin_levels) {
    int n = Q.n;
    used_thin_levels = false;
    // Try Chapter 38.3.4 thin-level detector first!
    int min_deg = 1e9;
    for (int i = 0; i < n; ++i) min_deg = std::min(min_deg, (int)Q.quad[i].size());
    std::vector<int> vmin;
    for (int i = 0; i < n; ++i) if ((int)Q.quad[i].size() == min_deg) vmin.push_back(i);
    auto bfs = [&](const std::vector<int>& srcs) {
        std::vector<int> dist(n, -1);
        std::queue<int> q;
        for (int s : srcs) { dist[s] = 0; q.push(s); }
        while (!q.empty()) {
            int u = q.front(); q.pop();
            for (auto& [w, val] : Q.quad[u]) {
                if (dist[w] == -1) { dist[w] = dist[u] + 1; q.push(w); }
            }
        }
        return dist;
    };
    auto dd = bfs({vmin[0]});
    bool connected = std::all_of(dd.begin(), dd.end(), [](int d){ return d >= 0; });
    if (connected) {
        int maxd = -1, e = vmin[0];
        for (int u : vmin) if (dd[u] > maxd) { maxd = dd[u]; e = u; }
        auto de = bfs({e});
        std::vector<int> S;
        for (int u : vmin) if (dd[u] < de[u]) S.push_back(u);
        if (S.empty()) S.push_back(vmin[0]);
        auto lv = bfs(S);
        int max_lv = *std::max_element(lv.begin(), lv.end());
        bool thin = true;
        for (int u = 0; u < n && thin; ++u) {
            int up = 0, dn = 0;
            for (auto& [w, val] : Q.quad[u]) {
                if (lv[w] == lv[u]) thin = false;
                else if (lv[w] == lv[u] + 1) up++;
                else if (lv[w] == lv[u] - 1) dn++;
                else thin = false;
            }
            if (up > 2 || dn > 2) thin = false;
        }
        if (thin && max_lv >= 1) {
            used_thin_levels = true;
            std::vector<std::vector<int>> levels(max_lv + 1);
            for (int u = 0; u < n; ++u) levels[lv[u]].push_back(u);
            std::vector<int> order = levels[0];
            for (int t = 0; t < max_lv; ++t) {
                // Decompose bipartite slot graph H_t = G[L_t, L_{t+1}] into paths/cycles
                std::set<int> Lprev(levels[t].begin(), levels[t].end());
                std::set<int> Lnext(levels[t + 1].begin(), levels[t + 1].end());
                std::set<int> vis;
                struct Comp { int surplus; int min_idx; std::vector<int> next_walk; };
                std::vector<Comp> comps;
                std::vector<int> allv;
                for (int u : levels[t]) allv.push_back(u);
                for (int u : levels[t + 1]) allv.push_back(u);
                for (int u : allv) {
                    if (vis.count(u)) continue;
                    // Collect component in H_t
                    std::vector<int> cv;
                    std::queue<int> q;
                    vis.insert(u); q.push(u);
                    while (!q.empty()) {
                        int x = q.front(); q.pop(); cv.push_back(x);
                        for (auto& [y, val] : Q.quad[x]) {
                            if ((Lprev.count(x) && Lnext.count(y)) || (Lnext.count(x) && Lprev.count(y))) {
                                if (vis.insert(y).second) q.push(y);
                            }
                        }
                    }
                    int cnt_prev = 0, cnt_next = 0;
                    int min_i = 1e9;
                    std::vector<int> deg1_prev, deg1_next;
                    for (int x : cv) {
                        min_i = std::min(min_i, x);
                        int deg = 0;
                        for (auto& [y, val] : Q.quad[x])
                            if ((Lprev.count(x) && Lnext.count(y)) || (Lnext.count(x) && Lprev.count(y))) deg++;
                        if (Lprev.count(x)) { cnt_prev++; if (deg <= 1) deg1_prev.push_back(x); }
                        else { cnt_next++; if (deg <= 1) deg1_next.push_back(x); }
                    }
                    int start = !deg1_prev.empty() ? deg1_prev[0] : (!deg1_next.empty() ? deg1_next[0] : cv[0]);
                    std::vector<int> nw;
                    std::set<int> wvis;
                    int cur = start;
                    while (true) {
                        wvis.insert(cur);
                        if (Lnext.count(cur)) nw.push_back(cur);
                        int nxt = -1;
                        for (auto& [y, val] : Q.quad[cur]) {
                            if (((Lprev.count(cur) && Lnext.count(y)) || (Lnext.count(cur) && Lprev.count(y))) && !wvis.count(y)) {
                                nxt = y; break;
                            }
                        }
                        if (nxt == -1) break;
                        cur = nxt;
                    }
                    comps.push_back({cnt_next - cnt_prev, min_i, std::move(nw)});
                }
                std::sort(comps.begin(), comps.end(), [](auto& a, auto& b) {
                    if (a.surplus != b.surplus) return a.surplus < b.surplus;
                    return a.min_idx < b.min_idx;
                });
                for (auto& c : comps) for (int x : c.next_walk) order.push_back(x);
            }
            if ((int)order.size() != n) {
                std::cerr << "CHECK FAILED: thin-level ordering length mismatch\n";
                std::exit(6);
            }
            return order;
        }
    }

    // Fallback: greedy min-frontier ordering (RCM-like: repeatedly pick unplaced vertex minimizing new frontier size!)
    std::vector<int> order;
    order.reserve(n);
    std::vector<char> placed(n, 0);
    std::vector<int> unplaced_nbrs(n);
    for (int i = 0; i < n; ++i) unplaced_nbrs[i] = (int)Q.quad[i].size();
    // Pick pseudo-peripheral min-deg start
    int start = vmin[0];
    if (connected) {
        auto d1 = bfs({start});
        int far = start;
        for (int i = 0; i < n; ++i) if (d1[i] > d1[far]) far = i;
        start = far;
    }
    std::set<int> frontier;
    for (int step = 0; step < n; ++step) {
        int pick = -1;
        if (step == 0) {
            pick = start;
        } else {
            // Pick unplaced vertex minimizing delta frontier = (has_unplaced_nbr ? 1 : 0) - (# frontier nbrs whose unplaced_nbrs becomes 0)
            int best_delta = 1e9, best_deg = 1e9;
            // Prioritize neighbors of current frontier if frontier nonempty
            std::set<int> cands;
            for (int f : frontier) for (auto& [w, val] : Q.quad[f]) if (!placed[w]) cands.insert(w);
            if (cands.empty()) {
                for (int i = 0; i < n; ++i) if (!placed[i]) cands.insert(i);
            }
            for (int u : cands) {
                int freed = 0;
                for (auto& [w, val] : Q.quad[u]) {
                    if (placed[w] && unplaced_nbrs[w] == 1) freed++;
                }
                int add = (unplaced_nbrs[u] > 0) ? 1 : 0;
                int delta = add - freed;
                if (delta < best_delta || (delta == best_delta && unplaced_nbrs[u] < best_deg)) {
                    best_delta = delta; best_deg = unplaced_nbrs[u]; pick = u;
                }
            }
        }
        order.push_back(pick);
        placed[pick] = 1;
        for (auto& [w, val] : Q.quad[pick]) {
            unplaced_nbrs[w]--;
            if (placed[w] && unplaced_nbrs[w] == 0) frontier.erase(w);
        }
        if (unplaced_nbrs[pick] > 0) frontier.insert(pick);
    }
    return order;
}

// Factor for backward suffix WMB
struct SFactor {
    std::vector<int> scope; // variable IDs (sorted)
    std::vector<i128> vals; // scaled by SCALE
};

int union_sz_excl(const std::vector<int>& a, const std::vector<int>& b, int excl) {
    size_t i = 0, j = 0; int c = 0;
    while (i < a.size() || j < b.size()) {
        int x;
        if (i < a.size() && (j == b.size() || a[i] < b[j])) x = a[i++];
        else if (j < b.size() && (i == a.size() || b[j] < a[i])) x = b[j++];
        else { x = a[i++]; ++j; }
        if (x != excl) ++c;
    }
    return c;
}

std::vector<int> merge_excl(const std::vector<int>& a, const std::vector<int>& b, int excl) {
    std::vector<int> out;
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

// Precompute backward suffix lower bounds R_i(x_{A_i}) for every stage i = 0..N-1!
// Eliminates v_{N-1}, v_{N-2}, ..., v_1 using exact WMB-MM with width cap W_back!
// After eliminating v_{N-1}..v_{i+1}, the surviving constant + factors over A_i define a
// 100% CERTIFIED suffix lower bound R_i(a) <= min_{x_{>i}} F_{>i}(a, x_{>i})!
struct SuffixBound {
    i128 base_const = 0; // scaled by SCALE
    // Each factor's scope is mapped directly to bit positions in frontier A_i!
    struct FInFrontier {
        std::vector<int> frontier_bits; // bit position in A_i of each var in scope
        std::vector<i128> vals;
    };
    std::vector<FInFrontier> factors;

    // Fast evaluation at frontier bitmask `a` (returns floor(R_i(a) / SCALE) or scaled value!)
    i128 eval_scaled(u128 a) const {
        i128 tot = base_const;
        for (const auto& f : factors) {
            size_t idx = 0;
            for (int k = 0; k < (int)f.frontier_bits.size(); ++k) {
                if ((a >> f.frontier_bits[k]) & (u128)1) idx |= (1ULL << k);
            }
            tot += f.vals[idx];
        }
        return tot;
    }
};

std::vector<SuffixBound> build_backward_suffix_bounds(
    const QUBO& Q,
    const std::vector<int>& order,
    const std::vector<std::vector<int>>& frontiers,
    int W_back) {
    int n = Q.n;
    std::vector<int> pos(n);
    for (int i = 0; i < n; ++i) pos[order[i]] = i;

    // In the backward pass, we eliminate order[n-1], order[n-2], ..., order[1].
    // Terms charged at stage j (P_j) are added right BEFORE eliminating order[j]!
    // Wait: P_j contains lin[v_j] and all edges (u, v_j) with pos[u] < j.
    // Every live factor after eliminating j..n-1 ONLY contains variables with pos < j!
    // Wait: if a factor has scope S subset of {pos < j}, can it contain a variable NOT in A_{j-1}?
    // NO! Because every variable u with pos[u] <= j-1 that appeared in ANY P_k (k >= j) has an edge to some k >= j,
    // hence u IS IN FRONTIER A_{j-1}!!
    std::vector<SuffixBound> sbounds(n);
    std::vector<SFactor> live;
    i128 suffix_const = 0;

    // Stage n-1 has empty suffix (F_{>n-1} == 0)
    sbounds[n - 1].base_const = 0;

    for (int j = n - 1; j >= 1; --j) {
        int v = order[j];
        // Add terms of P_j
        if (Q.lin[v] != 0) {
            live.push_back({{v}, {0, (i128)Q.lin[v] * SCALE}});
        }
        for (auto& [u, q] : Q.quad[v]) {
            if (pos[u] < j) {
                if (u < v) live.push_back({{u, v}, {0, 0, 0, (i128)q * SCALE}});
                else live.push_back({{v, u}, {0, 0, 0, (i128)q * SCALE}});
            }
        }
        // Partition `live` into bucket (containing v) and rest
        std::vector<SFactor> bucket, rest;
        for (auto& f : live) {
            if (std::binary_search(f.scope.begin(), f.scope.end(), v)) bucket.push_back(std::move(f));
            else rest.push_back(std::move(f));
        }
        live = std::move(rest);

        if (!bucket.empty()) {
            // Sort by scope size descending
            std::sort(bucket.begin(), bucket.end(), [](const SFactor& a, const SFactor& b) {
                return a.scope.size() > b.scope.size();
            });
            // Greedy mini-bucket partition with width <= W_back
            std::vector<std::vector<const SFactor*>> mbs;
            std::vector<std::vector<int>> mb_scopes;
            for (const auto& f : bucket) {
                int best_k = -1, best_ov = -1, best_sz = 1e9;
                for (int k = 0; k < (int)mbs.size(); ++k) {
                    int usz = union_sz_excl(mb_scopes[k], f.scope, v);
                    if (usz <= W_back) {
                        int ov = (int)mb_scopes[k].size() + (int)f.scope.size() - 1 - usz;
                        if (ov > best_ov || (ov == best_ov && usz < best_sz)) {
                            best_ov = ov; best_sz = usz; best_k = k;
                        }
                    }
                }
                if (best_k == -1) {
                    mbs.push_back({&f});
                    mb_scopes.push_back(merge_excl({}, f.scope, v));
                } else {
                    mbs[best_k].push_back(&f);
                    mb_scopes[best_k] = merge_excl(mb_scopes[best_k], f.scope, v);
                }
            }
            int r = (int)mbs.size();
            std::vector<std::vector<i128>> F0(r), F1(r);
            for (int k = 0; k < r; ++k) {
                const auto& S = mb_scopes[k];
                size_t sz = 1ULL << S.size();
                F0[k].assign(sz, 0); F1[k].assign(sz, 0);
                for (const SFactor* fp : mbs[k]) {
                    int vb = -1;
                    std::vector<int> sb, db;
                    for (int t = 0; t < (int)fp->scope.size(); ++t) {
                        if (fp->scope[t] == v) vb = t;
                        else {
                            sb.push_back(t);
                            db.push_back((int)(std::lower_bound(S.begin(), S.end(), fp->scope[t]) - S.begin()));
                        }
                    }
                    int vbit = 1 << vb;
                    int ko = (int)db.size();
                    for (size_t m = 0; m < sz; ++m) {
                        size_t idx = 0;
                        for (int t = 0; t < ko; ++t) if ((m >> db[t]) & 1ULL) idx |= (1ULL << sb[t]);
                        F0[k][m] += fp->vals[idx];
                        F1[k][m] += fp->vals[idx | vbit];
                    }
                }
            }
            // Exact zero-sum unary + pairwise moment matching when r >= 2
            if (r >= 2) {
                std::vector<i128> m0(r, INF128), m1(r, INF128);
                i128 s0 = 0, s1 = 0;
                for (int k = 0; k < r; ++k) {
                    for (i128 val : F0[k]) if (val < m0[k]) m0[k] = val;
                    for (i128 val : F1[k]) if (val < m1[k]) m1[k] = val;
                    s0 += m0[k]; s1 += m1[k];
                }
                i128 a0 = s0 / r, a1 = s1 / r, c0 = 0, c1 = 0;
                for (int k = 0; k < r; ++k) {
                    i128 d0 = (k + 1 < r) ? (a0 - m0[k]) : (-c0);
                    i128 d1 = (k + 1 < r) ? (a1 - m1[k]) : (-c1);
                    c0 += d0; c1 += d1;
                    for (i128& val : F0[k]) val += d0;
                    for (i128& val : F1[k]) val += d1;
                }
                if (c0 != 0 || c1 != 0) {
                    std::cerr << "CHECK FAILED: WMB moment matching shift not zero-sum\n";
                    std::exit(6);
                }
            }
            for (int k = 0; k < r; ++k) {
                size_t sz = F0[k].size();
                if (mb_scopes[k].empty()) {
                    suffix_const += std::min(F0[k][0], F1[k][0]);
                } else {
                    SFactor nf;
                    nf.scope = std::move(mb_scopes[k]);
                    nf.vals.resize(sz);
                    i128 mn = INF128;
                    for (size_t m = 0; m < sz; ++m) {
                        i128 mv = std::min(F0[k][m], F1[k][m]);
                        nf.vals[m] = mv;
                        if (mv < mn) mn = mv;
                    }
                    suffix_const += mn;
                    bool nonzero = false;
                    for (size_t m = 0; m < sz; ++m) { nf.vals[m] -= mn; if (nf.vals[m] != 0) nonzero = true; }
                    if (nonzero) live.push_back(std::move(nf));
                }
            }
        }

        // Snapshot suffix bound for stage i = j - 1!
        // Every factor in `live` has scope subset of frontiers[j - 1]!
        const auto& Ai = frontiers[j - 1];
        SuffixBound sb;
        sb.base_const = suffix_const;
        for (const auto& f : live) {
            SuffixBound::FInFrontier fif;
            fif.vals = f.vals;
            for (int u : f.scope) {
                auto it = std::find(Ai.begin(), Ai.end(), u);
                if (it == Ai.end()) {
                    std::cerr << "CHECK FAILED: suffix factor variable missing from frontier\n";
                    std::exit(6);
                }
                fif.frontier_bits.push_back((int)(it - Ai.begin()));
            }
            sb.factors.push_back(std::move(fif));
        }
        sbounds[j - 1] = std::move(sb);
    }
    return sbounds;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: anytime_frontier_dp <qs_file | --rr N_teams | --rrw N_teams> <W_back> [enable_prune:0|1] [seed] [--ub-witness <file>] [--ub <cutoff>] [--max-states <N>]\n";
        return 1;
    }

    // Parse optional flags anywhere in argv so --ub / --ub-witness / --max-states / --seed
    // never collide with positional arguments (including --rr / --rrw)!
    bool has_unverified_ub = false;
    i64 unverified_ub_val = 0;
    std::string ub_witness_path;
    size_t max_states_cap = 8000000;
    bool has_seed_flag = false;
    int seed_flag_val = 42;
    std::vector<std::string> pos_args;
    for (int ai = 1; ai < argc; ++ai) {
        std::string a = argv[ai];
        if (a == "--ub") {
            if (ai + 1 >= argc) { std::cerr << "ERROR: --ub requires an integer argument\n"; return 1; }
            if (!parse_exact_i64(argv[++ai], unverified_ub_val)) {
                std::cerr << "ERROR: Invalid --ub value: " << argv[ai] << "\n";
                return 1;
            }
            has_unverified_ub = true;
        } else if (a == "--ub-witness") {
            if (ai + 1 >= argc) { std::cerr << "ERROR: --ub-witness requires a file path\n"; return 1; }
            ub_witness_path = argv[++ai];
        } else if (a == "--max-states") {
            if (ai + 1 >= argc || !parse_strict_size(argv[++ai], max_states_cap)) {
                std::cerr << "ERROR: --max-states requires a positive integer\n";
                return 1;
            }
        } else if (a == "--seed") {
            if (ai + 1 >= argc || !parse_strict_int(argv[++ai], seed_flag_val)) {
                std::cerr << "ERROR: --seed requires an integer\n";
                return 1;
            }
            has_seed_flag = true;
        } else {
            pos_args.push_back(a);
        }
    }

    if (pos_args.size() < 2) {
        std::cerr << "Usage: anytime_frontier_dp <qs_file | --rr N_teams | --rrw N_teams> <W_back> [enable_prune:0|1] [seed] [--ub-witness <file>] [--ub <cutoff>] [--max-states <N>]\n";
        return 1;
    }

    QUBO Q;
    std::string label;
    size_t arg_idx = 0;
    if (pos_args[0] == "--rr" || pos_args[0] == "--rrw") {
        if (pos_args.size() < 3) {
            std::cerr << "ERROR: --rr/--rrw requires <N_teams> <W_back>\n";
            return 1;
        }
        size_t max_pos = has_seed_flag ? 4 : 5;
        if (pos_args.size() > max_pos) {
            std::cerr << "ERROR: Unexpected surplus positional argument: " << pos_args[max_pos] << "\n";
            return 1;
        }
        bool weighted = (pos_args[0] == "--rrw");
        int nt = 0;
        if (!parse_strict_int(pos_args[1], nt)) {
            std::cerr << "ERROR: Invalid N_teams: " << pos_args[1] << "\n";
            return 1;
        }
        int seed = 42;
        if (has_seed_flag) {
            seed = seed_flag_val;
        } else if (pos_args.size() >= 5 && !parse_strict_int(pos_args[4], seed)) {
            std::cerr << "ERROR: Invalid seed: " << pos_args[4] << "\n";
            return 1;
        }
        Q = make_round_robin_breaks(nt, seed);
        if (weighted) {
            std::mt19937 wr(static_cast<uint32_t>(seed) + 999u);
            QUBO W;
            W.n = Q.n;
            W.lin.assign(Q.n, 0);
            W.quad.assign(Q.n, {});
            for (int i = 0; i < Q.n; ++i) {
                for (auto& [j, q] : Q.quad[i]) {
                    if (i < j) {
                        int eps = (q > 0) ? 1 : -1;
                        i64 wt = 1 + (wr() % 10);
                        W.offset += wt * (1 + eps) / 2;
                        W.lin[i] -= wt * eps;
                        W.lin[j] -= wt * eps;
                        W.quad[i][j] += 2 * wt * eps;
                        W.quad[j][i] += 2 * wt * eps;
                    }
                }
            }
            Q = std::move(W);
        }
        label = std::string(weighted ? "RRW_teams_" : "RR_teams_") + std::to_string(nt);
        arg_idx = 2;
    } else {
        if (pos_args.size() > 3) {
            std::cerr << "ERROR: Unexpected surplus positional argument: " << pos_args[3] << "\n";
            return 1;
        }
        if (!load_qs(pos_args[0], Q)) { std::cerr << "Load failed\n"; return 2; }
        label = pos_args[0];
        arg_idx = 1;
    }
    int W_back = 0;
    if (!parse_strict_int(pos_args[arg_idx], W_back) || W_back < 0 || W_back > 25) {
        std::cerr << "ERROR: Invalid W_back (expected integer in 0..25): " << pos_args[arg_idx] << "\n";
        return 1;
    }
    int enable_prune = 1;
    if (pos_args.size() > arg_idx + 1) {
        if (!parse_strict_int(pos_args[arg_idx + 1], enable_prune) || (enable_prune != 0 && enable_prune != 1)) {
            std::cerr << "ERROR: Invalid enable_prune (expected 0 or 1): " << pos_args[arg_idx + 1] << "\n";
            return 1;
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    bool used_thin = false;
    auto order = compute_frontier_order(Q, used_thin);
    int n = Q.n;
    std::vector<int> pos(n);
    for (int i = 0; i < n; ++i) pos[order[i]] = i;

    // Build frontiers A_i and stage term lists P_i
    std::vector<std::vector<int>> frontiers(n);
    std::vector<int> max_nbr_pos(n, -1);
    for (int i = 0; i < n; ++i) {
        int v = order[i];
        max_nbr_pos[i] = i;
        for (auto& [w, val] : Q.quad[v]) max_nbr_pos[i] = std::max(max_nbr_pos[i], pos[w]);
    }
    int max_fw = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) if (max_nbr_pos[j] > i) frontiers[i].push_back(order[j]);
        max_fw = std::max(max_fw, (int)frontiers[i].size());
    }

    // Verified incumbent upper bound U_verified (strictly backed by a verified binary witness!)
    std::vector<int> heur_x;
    i128 U_verified = fast_heuristic_ub(Q, heur_x, 50);
    if (!ub_witness_path.empty()) {
        std::vector<int> wx;
        if (!load_witness_file(ub_witness_path, n, wx)) {
            std::cerr << "ERROR: Failed to load valid binary witness from " << ub_witness_path << "\n";
            return 2;
        }
        i128 wval = eval_qubo(Q, wx);
        if (wval < U_verified) {
            U_verified = wval;
            heur_x = std::move(wx);
        }
    }
    // Pruning threshold prune_ub: an unverified --ub cutoff may only tighten pruning/lower-bound
    // proof (proving min F(x) >= prune_ub if all states prune), NEVER certify final_UB or solved=1!
    i128 prune_ub = U_verified;
    if (has_unverified_ub && (i128)unverified_ub_val < prune_ub) {
        prune_ub = (i128)unverified_ub_val;
    }
    double t_heur = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // Backward suffix lower bounds R_i(a)
    auto t1 = std::chrono::steady_clock::now();
    auto sbounds = build_backward_suffix_bounds(Q, order, frontiers, W_back);
    double t_back = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();

    // Forward Anytime Pruned Frontier DP!
    auto t2 = std::chrono::steady_clock::now();
    if (max_fw >= 128) {
        std::cerr << "ERROR: Frontier width " << max_fw << " exceeds 128-bit key capacity\n";
        return 3;
    }
    std::vector<std::pair<u128, i128>> cur_states = {{(u128)0, (i128)Q.offset}};
    size_t peak_states = 1;
    size_t total_unpruned_states = 0;
    size_t total_kept_states = 0;
    bool has_best_lb = false;
    i128 best_lb_int = 0;
    bool has_lb25 = false, has_lb50 = false, has_lb75 = false;
    i128 lb_at_25 = 0, lb_at_50 = 0, lb_at_75 = 0;
    size_t states_at_50 = 0;

    // Precompute exact theoretical full dense table sum for comparison
    double dense_peak = std::ldexp(1.0, max_fw);
    bool aborted = false;

    for (int i = 0; i < n; ++i) {
        int v = order[i];
        const auto& prev_A = (i > 0) ? frontiers[i - 1] : std::vector<int>{};
        const auto& next_A = frontiers[i];

        // Map each variable in prev_A to its bit in next_A (or -1 if it leaves!)
        std::vector<int> prev_to_next(prev_A.size(), -1);
        for (size_t k = 0; k < prev_A.size(); ++k) {
            auto it = std::find(next_A.begin(), next_A.end(), prev_A[k]);
            if (it != next_A.end()) prev_to_next[k] = (int)(it - next_A.begin());
        }
        int v_next_bit = -1;
        {
            auto it = std::find(next_A.begin(), next_A.end(), v);
            if (it != next_A.end()) v_next_bit = (int)(it - next_A.begin());
        }

        // Precompute edges from v to prev_A (P_i quadratic terms)
        std::vector<std::pair<int, i64>> prev_edges; // (bit_in_prev_A, q_uv)
        for (auto& [u, q] : Q.quad[v]) {
            if (pos[u] < i) {
                auto it = std::find(prev_A.begin(), prev_A.end(), u);
                if (it == prev_A.end()) {
                    std::cerr << "CHECK FAILED: incoming neighbor missing from previous frontier\n";
                    return 6;
                }
                prev_edges.push_back({(int)(it - prev_A.begin()), q});
            }
        }
        i128 lin_v = (i128)Q.lin[v];

        // Expand active states into next_states
        std::vector<std::pair<u128, i128>> next_raw;
        next_raw.reserve(cur_states.size() * 2);
        for (const auto& [pmask, pcost] : cur_states) {
            u128 base_nmask = 0;
            for (size_t k = 0; k < prev_A.size(); ++k) {
                if (prev_to_next[k] >= 0 && ((pmask >> k) & (u128)1)) base_nmask |= ((u128)1 << prev_to_next[k]);
            }
            // b = 0: no new cost!
            next_raw.push_back({base_nmask, pcost});
            // b = 1: add lin_v + sum q_uv for u=1
            i128 add1 = lin_v;
            for (auto& [bp, q] : prev_edges) if ((pmask >> bp) & (u128)1) add1 += (i128)q;
            u128 nmask1 = (v_next_bit >= 0) ? (base_nmask | ((u128)1 << v_next_bit)) : base_nmask;
            next_raw.push_back({nmask1, pcost + add1});
        }

        // Deduplicate by keeping minimum T_i(a) for each nmask
        std::sort(next_raw.begin(), next_raw.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });

        std::vector<std::pair<u128, i128>> next_kept;
        next_kept.reserve(next_raw.size());
        i128 stage_min_scaled = INF128;
        size_t unique_cnt = 0;

        for (size_t idx = 0; idx < next_raw.size(); ) {
            u128 m = next_raw[idx].first;
            i128 best_t = next_raw[idx].second;
            while (idx < next_raw.size() && next_raw[idx].first == m) ++idx;
            unique_cnt++;

            i128 tot_scaled = best_t * SCALE + sbounds[i].eval_scaled(m);
            if (tot_scaled < stage_min_scaled) stage_min_scaled = tot_scaled;

            if (!enable_prune || tot_scaled <= (prune_ub - (i128)1) * SCALE) {
                next_kept.push_back({m, best_t});
            }
        }
        total_unpruned_states += unique_cnt;
        total_kept_states += next_kept.size();
        if (next_kept.size() > peak_states) peak_states = next_kept.size();

        // Stage certified lower bound in exact i128 (relaxed WMB lower bounds can lie below INT64_MIN).
        i128 stage_lb_int;
        if (stage_min_scaled == INF128) {
            stage_lb_int = prune_ub;
        } else {
            i128 c_int = (stage_min_scaled >= 0) ? ((stage_min_scaled + SCALE - 1) / SCALE) : (stage_min_scaled / SCALE);
            stage_lb_int = enable_prune ? std::min<i128>(prune_ub, c_int) : c_int;
        }
        if (!has_best_lb || stage_lb_int > best_lb_int) {
            best_lb_int = stage_lb_int;
            has_best_lb = true;
        }

        if (i == n / 4) { lb_at_25 = best_lb_int; has_lb25 = true; }
        if (i == n / 2) { lb_at_50 = best_lb_int; has_lb50 = true; states_at_50 = next_kept.size(); }
        if (i == (3 * n) / 4) { lb_at_75 = best_lb_int; has_lb75 = true; }

        cur_states = std::move(next_kept);
        if (cur_states.empty()) {
            // Proved every x in {0,1}^n has F(x) >= prune_ub!
            // Note: this certifies global optimality ONLY when prune_ub == U_verified!
            if (!has_best_lb || prune_ub > best_lb_int) {
                best_lb_int = prune_ub;
                has_best_lb = true;
            }
            break;
        }
        if (cur_states.size() > max_states_cap) {
            aborted = true;
            break;
        }
    }

    i128 final_ub = U_verified;
    bool proved_optimal = false;
    if (!aborted) {
        if (!cur_states.empty()) {
            // Reached final layer n-1: min over surviving states is the exact minimum among all
            // solutions with F(x) < prune_ub (or all solutions if !enable_prune).
            i128 dp_min = cur_states[0].second;
            for (auto& [m, val] : cur_states) dp_min = std::min(dp_min, val);
            if (dp_min < final_ub) final_ub = dp_min;
            if (!has_best_lb || final_ub > best_lb_int) {
                best_lb_int = final_ub;
                has_best_lb = true;
            }
            proved_optimal = (best_lb_int == final_ub);
        } else {
            // Layer emptied under pruning against prune_ub: proved F(x) >= prune_ub for all x.
            // Optimal iff verified upper bound matches the proven lower bound!
            proved_optimal = (has_best_lb && best_lb_int >= final_ub);
            if (proved_optimal) best_lb_int = final_ub;
        }
    }
    // Fill any unreached checkpoint with the last certified lower bound (never an uninitialized 0!)
    if (!has_lb25) lb_at_25 = best_lb_int;
    if (!has_lb50) lb_at_50 = best_lb_int;
    if (!has_lb75) lb_at_75 = best_lb_int;

    double t_fwd = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();

    std::cout << std::fixed << std::setprecision(2)
              << label
              << " n=" << n
              << " thin=" << (used_thin ? 1 : 0)
              << " fw=" << max_fw
              << " 2^fw=" << std::scientific << std::setprecision(2) << dense_peak << std::fixed
              << " Wb=" << W_back
              << " prune=" << enable_prune
              << " U_heur=" << i128_to_string(U_verified)
              << " LB25=" << i128_to_string(lb_at_25)
              << " LB50=" << i128_to_string(lb_at_50)
              << " LB75=" << i128_to_string(lb_at_75)
              << " final_LB=" << i128_to_string(best_lb_int)
              << " final_UB=" << i128_to_string(final_ub)
              << " solved=" << (proved_optimal ? 1 : 0)
              << " peak_states=" << peak_states
              << " ratio_2^fw/peak=" << (dense_peak / std::max<size_t>(1, peak_states))
              << " back_ms=" << t_back
              << " fwd_ms=" << t_fwd
              << "\n";
    return 0;
}
