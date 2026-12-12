// Upgraded Exact Pruned Anytime Frontier DP for MIS QUBOs (07-independentset)
// Combines:
//   1. Exact DP state merging on the canonical UNBLOCKED FUTURE SUFFIX bitset U_i (up to 256 bits)
//      (strictly dominates frontier-assignment merging since different frontier assignments blocking the
//       same future vertices merge immediately!)
//   2. Fast exact bitset clique-cover suffix upper bound CC(U_i) >= alpha(G[U_i]) (greedy clique partition
//      using hardware popcount + 64-bit word ANDs)
//   3. Exact state pruning: drop U_i whenever T + CC(U_i) <= U_incumbent
//   4. Certified anytime upper bound UB_i = max(U_incumbent, max_{U in S_i} (T(U) + CC(U))) at every stage!
//   5. Independent witness verification on the raw .qs graph!
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

struct Bitset256 {
    std::array<uint64_t, 4> w{0, 0, 0, 0};
    bool operator<(const Bitset256& o) const {
        for (int i = 3; i >= 0; --i) if (w[i] != o.w[i]) return w[i] < o.w[i];
        return false;
    }
    bool operator==(const Bitset256& o) const { return w == o.w; }
    inline void set(int i) { w[i >> 6] |= (1ULL << (i & 63)); }
    inline void clear(int i) { w[i >> 6] &= ~(1ULL << (i & 63)); }
    inline bool test(int i) const { return (w[i >> 6] >> (i & 63)) & 1ULL; }
    inline bool any() const { return (w[0] | w[1] | w[2] | w[3]) != 0; }
    inline int popcount() const {
        return std::popcount(w[0]) + std::popcount(w[1]) + std::popcount(w[2]) + std::popcount(w[3]);
    }
    inline int ctz() const {
        for (int i = 0; i < 4; ++i) if (w[i]) return (i << 6) + std::countr_zero(w[i]);
        return 256;
    }
    inline Bitset256 operator&(const Bitset256& o) const {
        return {{w[0] & o.w[0], w[1] & o.w[1], w[2] & o.w[2], w[3] & o.w[3]}};
    }
    inline Bitset256 andnot(const Bitset256& o) const {
        return {{w[0] & ~o.w[0], w[1] & ~o.w[1], w[2] & ~o.w[2], w[3] & ~o.w[3]}};
    }
};

struct Graph {
    int n = 0;
    std::vector<std::vector<int>> adj;
    std::vector<Bitset256> adj_bs;
};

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

static bool parse_strict_ldouble(const std::string& tok, long double& out) {
    if (tok.empty() || tok[0] == ' ' || tok[0] == '\t') return false;
    errno = 0;
    char* end = nullptr;
    long double v = std::strtold(tok.c_str(), &end);
    if (errno == ERANGE || end == tok.c_str() || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool load_mis_qs(const std::string& path, Graph& G) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    bool got_hdr = false;
    int declared_m = 0;
    int64_t parsed_entries = 0;
    std::set<std::pair<int, int>> eset;
    while (std::getline(in, line)) {
        size_t p = line.find_first_not_of(" \t\r\n");
        if (p == std::string::npos || line[p] == '#') continue;
        std::istringstream iss(line);
        if (!got_hdr) {
            std::string ntok, mtok, extra;
            if (!(iss >> ntok >> mtok) || (iss >> extra) ||
                !parse_strict_int(ntok, G.n) || !parse_strict_int(mtok, declared_m) ||
                G.n < 0 || G.n > 256 || declared_m < 0) return false;
            G.adj.assign(G.n, {});
            G.adj_bs.assign(G.n, Bitset256{});
            got_hdr = true;
        } else {
            std::string itok, jtok, vtok, extra;
            int i = 0, j = 0;
            long double v = 0;
            if (!(iss >> itok >> jtok >> vtok) || (iss >> extra) ||
                !parse_strict_int(itok, i) || !parse_strict_int(jtok, j) || !parse_strict_ldouble(vtok, v)) return false;
            if (parsed_entries >= declared_m) return false;
            ++parsed_entries;
            if (i < 1 || i > G.n || j < 1 || j > G.n) return false;
            --i; --j;
            if (i != j && v > 0) {
                int u = std::min(i, j), w = std::max(i, j);
                if (eset.insert({u, w}).second) {
                    G.adj[u].push_back(w); G.adj[w].push_back(u);
                    G.adj_bs[u].set(w); G.adj_bs[w].set(u);
                }
            }
        }
    }
    if (!got_hdr || parsed_entries != declared_m) return false;
    return true;
}

// Fast multi-start randomized greedy + 1-2 swap local search for tight MIS incumbent
int fast_mis_heuristic(const Graph& G, std::vector<int>& best_sol, int restarts = 300) {
    int n = G.n;
    std::mt19937 rng(42);
    best_sol.assign(n, 0);
    int best_sz = 0;
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    for (int r = 0; r < restarts; ++r) {
        if (r == 0) {
            std::sort(perm.begin(), perm.end(), [&](int a, int b) { return G.adj[a].size() < G.adj[b].size(); });
        } else {
            std::shuffle(perm.begin(), perm.end(), rng);
            // Bias toward low-degree vertices
            if (r % 2 == 0) {
                std::vector<int> key(n);
                for (int i = 0; i < n; ++i) key[i] = (int)G.adj[i].size() + (int)(rng() % 5);
                std::sort(perm.begin(), perm.end(), [&](int a, int b) { return key[a] < key[b]; });
            }
        }
        Bitset256 avail;
        for (int i = 0; i < n; ++i) avail.set(i);
        std::vector<int> sol(n, 0);
        int sz = 0;
        for (int u : perm) {
            if (avail.test(u)) {
                sol[u] = 1; sz++;
                avail = avail.andnot(G.adj_bs[u]);
                avail.clear(u);
            }
        }
        // Simple (1,2)-swap polish: try dropping 1 vertex in sol to add 2 free neighbors!
        bool imp = true;
        while (imp) {
            imp = false;
            std::vector<int> deg_in_sol(n, 0);
            for (int u = 0; u < n; ++u) if (sol[u]) for (int w : G.adj[u]) deg_in_sol[w]++;
            for (int u = 0; u < n; ++u) {
                if (!sol[u]) continue;
                std::vector<int> cands;
                for (int w : G.adj[u]) if (!sol[w] && deg_in_sol[w] == 1) cands.push_back(w);
                if (cands.size() >= 2) {
                    // Find any non-adjacent pair in cands!
                    bool found = false;
                    for (size_t a = 0; a < cands.size() && !found; ++a) {
                        for (size_t b = a + 1; b < cands.size(); ++b) {
                            if (!G.adj_bs[cands[a]].test(cands[b])) {
                                sol[u] = 0; sol[cands[a]] = 1; sol[cands[b]] = 1;
                                sz++; imp = true; found = true; break;
                            }
                        }
                    }
                    if (found) break;
                }
            }
        }
        if (sz > best_sz) { best_sz = sz; best_sol = sol; }
    }
    // Always-on verification of valid independent set (must not vanish under -DNDEBUG)
    int chk = 0;
    for (int i = 0; i < n; ++i) if (best_sol[i]) {
        chk++;
        for (int j : G.adj[i]) {
            if (best_sol[j]) {
                std::cerr << "CHECK FAILED: heuristic witness contains adjacent vertices (" << i << ", " << j << ")\n";
                std::exit(6);
            }
        }
    }
    if (chk != best_sz) {
        std::cerr << "CHECK FAILED: heuristic witness size mismatch (" << chk << " != " << best_sz << ")\n";
        std::exit(6);
    }
    return best_sz;
}

// Fast certified Clique Cover upper bound on induced subgraph G[U]!
// Every clique C subset U is mutually adjacent in G, so any independent set intersects C in at most 1 vertex!
// Therefore, partitioning U into k cliques proves alpha(G[U]) <= k!
// Uses reordered bitset adjacency `adj_ord`!
static inline int clique_cover_ub(Bitset256 U, const std::vector<Bitset256>& adj_ord) {
    int cliques = 0;
    while (U.any()) {
        int u = U.ctz();
        U.clear(u);
        cliques++;
        // Greedily grow a maximal clique inside U starting from u!
        Bitset256 cands = U & adj_ord[u];
        while (cands.any()) {
            int v = cands.ctz();
            U.clear(v);
            cands.clear(v);
            cands = cands & adj_ord[v];
        }
    }
    return cliques;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: bitset_dp_mis <qs_file> [max_states=2000000] [order=deg|revdeg] [sol_out]\n";
        return 1;
    }
    auto t0 = std::chrono::steady_clock::now();
    Graph G;
    if (!load_mis_qs(argv[1], G)) { std::cerr << "Failed/too big (>256)\n"; return 2; }
    size_t max_states = (argc >= 3) ? std::stoull(argv[2]) : 2000000;
    std::string order_mode = (argc >= 4) ? argv[3] : "deg";
    std::string sol_out_path = (argc >= 5) ? argv[4] : "";

    int n = G.n;
    std::vector<int> heur_sol;
    int U_inc = fast_mis_heuristic(G, heur_sol, 400);

    // Build vertex ordering!
    // "deg": highest-degree (or max-core) FIRST so setting x_v = 1 kills huge neighborhoods early,
    //        AND remaining suffix vertices are ordered by degree so clique_cover packs large cliques!
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    if (order_mode == "deg") {
        // Greedy degeneracy-reverse (high core/degree first)
        std::vector<int> deg(n);
        for (int i = 0; i < n; ++i) deg[i] = (int)G.adj[i].size();
        std::vector<char> used(n, 0);
        std::vector<int> rev;
        for (int step = 0; step < n; ++step) {
            int pick = -1, md = 1e9;
            for (int i = 0; i < n; ++i) if (!used[i] && deg[i] < md) { md = deg[i]; pick = i; }
            used[pick] = 1;
            rev.push_back(pick);
            for (int w : G.adj[pick]) if (!used[w]) deg[w]--;
        }
        order.assign(rev.rbegin(), rev.rend());
    } else {
        // Min-frontier / low-degree first
        std::sort(order.begin(), order.end(), [&](int a, int b) { return G.adj[a].size() < G.adj[b].size(); });
    }

    // Reindex adjacency bitsets in `order`!
    std::vector<int> pos(n);
    for (int i = 0; i < n; ++i) pos[order[i]] = i;
    std::vector<Bitset256> adj_ord(n);
    for (int i = 0; i < n; ++i) {
        int u = order[i];
        for (int v : G.adj[u]) adj_ord[i].set(pos[v]);
    }

    // Forward DP over unblocked suffix bitset U_i!
    // State = (Bitset256 U, Bitset256 sol_in_orig_idx, int16_t best_prefix_size)
    struct State {
        Bitset256 U;
        Bitset256 sol;
        int16_t val;
    };
    Bitset256 all_verts;
    for (int i = 0; i < n; ++i) all_verts.set(i);

    Bitset256 best_sol_bs;
    for (int i = 0; i < n; ++i) if (heur_sol[i]) best_sol_bs.set(i);

    std::vector<State> cur = {{all_verts, Bitset256{}, 0}};
    size_t peak_states = 1;
    size_t total_expanded = 0;
    int best_ub_global = clique_cover_ub(all_verts, adj_ord);
    int ub25 = best_ub_global, ub50 = best_ub_global, ub75 = best_ub_global;
    bool aborted = false;

    for (int i = 0; i < n; ++i) {
        std::vector<State> nxt;
        nxt.reserve(cur.size() * 2);
        int stage_max_ub = U_inc;

        for (const auto& st : cur) {
            total_expanded++;
            bool can_take = st.U.test(i);
            Bitset256 U0 = st.U;
            U0.clear(i);

            // Branch b = 1 (take vertex i!) — try first to improve U_inc early!
            if (can_take) {
                int16_t v1 = st.val + 1;
                Bitset256 U1 = U0.andnot(adj_ord[i]);
                Bitset256 sol1 = st.sol;
                sol1.set(order[i]);
                if (v1 > U_inc) {
                    U_inc = v1;
                    best_sol_bs = sol1;
                }
                int cc1 = clique_cover_ub(U1, adj_ord);
                int ub1 = v1 + cc1;
                if (ub1 > stage_max_ub) stage_max_ub = ub1;
                if (ub1 > U_inc) {
                    nxt.push_back({U1, sol1, v1});
                }
            }
            // Branch b = 0 (skip vertex i)
            {
                int cc0 = clique_cover_ub(U0, adj_ord);
                int ub0 = st.val + cc0;
                if (ub0 > stage_max_ub) stage_max_ub = ub0;
                if (ub0 > U_inc) {
                    nxt.push_back({U0, st.sol, st.val});
                }
            }
        }

        if (stage_max_ub < best_ub_global) best_ub_global = stage_max_ub;
        if (i == n / 4) ub25 = best_ub_global;
        if (i == n / 2) ub50 = best_ub_global;
        if (i == (3 * n) / 4) ub75 = best_ub_global;

        // Exact DP State Merging: sort by bitset U, keep MAX val for each distinct U!
        std::sort(nxt.begin(), nxt.end(), [](const State& a, const State& b) {
            if (!(a.U == b.U)) return a.U < b.U;
            return a.val > b.val;
        });
        cur.clear();
        for (size_t k = 0; k < nxt.size(); ) {
            cur.push_back(nxt[k]);
            size_t j = k + 1;
            while (j < nxt.size() && nxt[j].U == nxt[k].U) ++j;
            k = j;
        }
        if (cur.size() > peak_states) peak_states = cur.size();
        if (cur.empty()) {
            best_ub_global = U_inc;
            if (i < n / 4) ub25 = U_inc;
            if (i < n / 2) ub50 = U_inc;
            if (i < (3 * n) / 4) ub75 = U_inc;
            break;
        }
        if (cur.size() > max_states) {
            aborted = true;
            break;
        }
    }
    if (!aborted) best_ub_global = U_inc;
    // Always-on independent set witness verification on raw graph G!
    int check_sz = 0;
    for (int u = 0; u < n; ++u) {
        if (best_sol_bs.test(u)) {
            check_sz++;
            for (int v : G.adj[u]) {
                if (best_sol_bs.test(v)) {
                    std::cerr << "CHECK FAILED: witness contains adjacent vertices (" << u << ", " << v << ")\n";
                    return 6;
                }
            }
        }
    }
    if (check_sz != U_inc) {
        std::cerr << "CHECK FAILED: witness size mismatch (" << check_sz << " != " << U_inc << ")\n";
        return 6;
    }
    if (!sol_out_path.empty()) {
        std::ofstream out(sol_out_path);
        if (!out) { std::cerr << "Failed to open " << sol_out_path << "\n"; return 4; }
        out << "# Objective value = " << U_inc << "\n";
        for (int u = 0; u < n; ++u) {
            out << "x#" << (u + 1) << " " << (best_sol_bs.test(u) ? 1 : 0) << "\n";
        }
        out.flush();
        if (!out) { std::cerr << "Failed writing " << sol_out_path << "\n"; return 4; }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::cout << std::fixed << std::setprecision(2)
              << "n=" << n
              << " solved=" << (!aborted ? 1 : 0)
              << " opt_or_best=" << U_inc
              << " UB25=" << ub25
              << " UB50=" << ub50
              << " UB75=" << ub75
              << " final_UB=" << best_ub_global
              << " peak_states=" << peak_states
              << " expanded=" << total_expanded
              << " ms=" << ms
              << "\n";
    return 0;
}
