// C++ Shared Library: Exact Chapter 38 Bounded-Treewidth DP Pricing Oracle + Clique & Odd-Hole Separators
// Designed to be called via ctypes from Python + HiGHS Master LP!
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <queue>
#include <random>
#include <set>
#include <vector>

using i64 = int64_t;

struct ElimStep {
    int var; // local id 0..nv-1
    std::vector<int> scope;
    uint32_t real_nbr_mask = 0;
    std::vector<int> child_steps;
    std::vector<int> child_v_bit;
    std::vector<std::vector<int>> child_src_bits;
    std::vector<std::vector<int>> child_dst_bits;
};

struct TWSubgraph {
    int nv = 0; // number of vertices in this subgraph (may be induced on active fractional subset!)
    int width = 0;
    std::vector<int> local_to_global;
    std::vector<std::pair<int, int>> local_edges; // verified real edges in G!
    std::vector<ElimStep> plan;
};

struct GraphCtx {
    int n = 0;
    std::vector<std::vector<int>> adj;
    std::vector<std::pair<int, int>> edges;
    std::vector<std::vector<uint8_t>> adj_mat; // bit/byte matrix if n <= 4500 (4500^2 = 20MB, instant O(1) lookup!)
    std::vector<TWSubgraph> subs;
};

template <typename T>
static T solve_sub_impl(const TWSubgraph& H, const T* local_w, int* out_local_x) {
    int nv = H.nv;
    std::vector<std::vector<T>> tables(nv);
    std::vector<std::vector<uint8_t>> choice(nv);
    T tot = 0;
    for (int s = 0; s < nv; ++s) {
        const auto& es = H.plan[s];
        int w = (int)es.scope.size();
        size_t sz = 1ULL << w;
        std::vector<T> v0(sz, 0), v1(sz, local_w[es.var]);
        for (size_t ci = 0; ci < es.child_steps.size(); ++ci) {
            const auto& ct = tables[es.child_steps[ci]];
            int vb = 1 << es.child_v_bit[ci];
            const auto& sb = es.child_src_bits[ci];
            const auto& db = es.child_dst_bits[ci];
            int ko = (int)db.size();
            if (ko == 0) {
                T c0 = ct[0], c1 = ct[vb];
                for (size_t m = 0; m < sz; ++m) { v0[m] += c0; v1[m] += c1; }
            } else if (ko == 1) {
                size_t b0 = 1ULL << db[0]; int sb0 = 1 << sb[0];
                T c00 = ct[0], c01 = ct[sb0], c10 = ct[vb], c11 = ct[vb | sb0];
                for (size_t m = 0; m < sz; ++m) {
                    if (m & b0) { v0[m] += c01; v1[m] += c11; }
                    else { v0[m] += c00; v1[m] += c10; }
                }
            } else {
                const int* dbp = db.data(); const int* sbp = sb.data();
                for (size_t m = 0; m < sz; ++m) {
                    size_t cidx = 0;
                    for (int t = 0; t < ko; ++t) if ((m >> dbp[t]) & 1ULL) cidx |= (1ULL << sbp[t]);
                    v0[m] += ct[cidx]; v1[m] += ct[cidx | vb];
                }
            }
        }
        for (int cs : es.child_steps) std::vector<T>().swap(tables[cs]);
        tables[s].resize(sz);
        choice[s].resize(sz);
        uint32_t rm = es.real_nbr_mask;
        for (size_t m = 0; m < sz; ++m) {
            if ((m & rm) == 0 && v1[m] > v0[m]) { tables[s][m] = v1[m]; choice[s][m] = 1; }
            else { tables[s][m] = v0[m]; choice[s][m] = 0; }
        }
        if (w == 0) { tot += tables[s][0]; std::vector<T>().swap(tables[s]); }
    }
    std::memset(out_local_x, 0, nv * sizeof(int));
    for (int s = nv - 1; s >= 0; --s) {
        const auto& es = H.plan[s];
        size_t m = 0;
        for (int k = 0; k < (int)es.scope.size(); ++k) if (out_local_x[es.scope[k]]) m |= (1ULL << k);
        out_local_x[es.var] = choice[s][m];
    }
    return tot;
}


extern "C" {

void* graph_create(int n, int m, const int* eu, const int* ev) {
    auto* ctx = new GraphCtx();
    ctx->n = n;
    ctx->adj.assign(n, {});
    if (n <= 4500) ctx->adj_mat.assign(n, std::vector<uint8_t>(n, 0));
    std::set<std::pair<int, int>> seen;
    for (int i = 0; i < m; ++i) {
        int u = eu[i], v = ev[i];
        if (u == v) continue;
        if (u > v) std::swap(u, v);
        if (seen.insert({u, v}).second) {
            ctx->adj[u].push_back(v);
            ctx->adj[v].push_back(u);
            ctx->edges.push_back({u, v});
            if (n <= 4500) { ctx->adj_mat[u][v] = 1; ctx->adj_mat[v][u] = 1; }
        }
    }
    for (int i = 0; i < n; ++i) std::sort(ctx->adj[i].begin(), ctx->adj[i].end());
    return ctx;
}

void graph_destroy(void* ptr) {
    delete static_cast<GraphCtx*>(ptr);
}

static inline bool has_edge(const GraphCtx* ctx, int u, int v) {
    if (!ctx->adj_mat.empty()) return ctx->adj_mat[u][v] != 0;
    return std::binary_search(ctx->adj[u].begin(), ctx->adj[u].end(), v);
}

// Find violated maximal cliques: sum_{i in C} x[i] > 1.0 + tol
// Writes packed cliques into out_verts (concatenated) and out_offsets (length = num_cliques + 1).
// Returns number of unique violated cliques found.
int find_violated_cliques(void* ptr, const double* x, double tol, int max_cliques, int seed,
                          int* out_verts, int max_out_verts, int* out_offsets) {
    auto* ctx = static_cast<GraphCtx*>(ptr);
    int n = ctx->n;
    std::mt19937 rng(seed);

    // Collect active vertices with x[i] > 1e-4
    std::vector<int> active;
    active.reserve(n);
    for (int i = 0; i < n; ++i) if (x[i] > 1e-4) active.push_back(i);
    if (active.empty()) { out_offsets[0] = 0; return 0; }

    // Sort active vertices by x[i] descending
    std::sort(active.begin(), active.end(), [&](int a, int b) { return x[a] > x[b]; });

    std::set<std::vector<int>> unique_cliques;
    int num_found = 0;
    int pos_out = 0;
    out_offsets[0] = 0;

    // 1. Deterministic + randomized greedy clique growing from top active seeds!
    int num_seeds = std::min<int>((int)active.size(), std::max(80, max_cliques * 3));
    for (int si = 0; si < num_seeds && num_found < max_cliques; ++si) {
        int s = active[si % active.size()];
        // Try 2 strategies per seed: deterministic weight-ordered & randomized-degree*weight
        for (int mode = 0; mode < 2 && num_found < max_cliques; ++mode) {
            std::vector<int> clique = {s};
            double csum = x[s];
            // Candidates: active neighbors of s
            std::vector<int> cands;
            for (int w : ctx->adj[s]) if (x[w] > 1e-4) cands.push_back(w);
            while (!cands.empty()) {
                // Score each candidate by x[w] + alpha * sum_{u in cands, (w,u) in E} x[u]
                int best_idx = -1;
                double best_sc = -1.0;
                if (mode == 0) {
                    // Pure x[w] + weighted degree inside cands (finds heaviest clique!)
                    for (size_t i = 0; i < cands.size(); ++i) {
                        int w = cands[i];
                        double sc = x[w];
                        if (cands.size() <= 150) {
                            double nbr_w = 0;
                            for (int u : cands) if (has_edge(ctx, w, u)) nbr_w += x[u];
                            sc = x[w] + 0.5 * nbr_w;
                        }
                        if (sc > best_sc) { best_sc = sc; best_idx = (int)i; }
                    }
                } else {
                    // Randomized greedy weighted by x[w] * (1 + noise)
                    std::uniform_real_distribution<double> ud(0.6, 1.4);
                    for (size_t i = 0; i < cands.size(); ++i) {
                        int w = cands[i];
                        double sc = x[w] * ud(rng);
                        if (sc > best_sc) { best_sc = sc; best_idx = (int)i; }
                    }
                }
                int pick = cands[best_idx];
                clique.push_back(pick);
                csum += x[pick];
                std::vector<int> next_cands;
                for (int u : cands) if (u != pick && has_edge(ctx, pick, u)) next_cands.push_back(u);
                cands = std::move(next_cands);
            }
            if (csum > 1.0 + tol) {
                // Extend to MAXIMAL clique over ALL vertices (even x=0) so the facet is as strong as possible!
                // Find common neighbors of clique in full graph
                int min_deg_u = clique[0];
                for (int u : clique) if (ctx->adj[u].size() < ctx->adj[min_deg_u].size()) min_deg_u = u;
                std::vector<int> ext;
                for (int w : ctx->adj[min_deg_u]) {
                    bool ok = true;
                    for (int u : clique) if (!has_edge(ctx, w, u)) { ok = false; break; }
                    if (ok) ext.push_back(w);
                }
                while (!ext.empty()) {
                    int pick = ext[0];
                    clique.push_back(pick);
                    std::vector<int> nxt;
                    for (int u : ext) if (u != pick && has_edge(ctx, pick, u)) nxt.push_back(u);
                    ext = std::move(nxt);
                }
                std::sort(clique.begin(), clique.end());
                if (unique_cliques.insert(clique).second) {
                    if (pos_out + (int)clique.size() <= max_out_verts) {
                        for (int u : clique) out_verts[pos_out++] = u;
                        out_offsets[++num_found] = pos_out;
                    }
                }
            }
        }
    }
    return num_found;
}

// Exact shortest-path Odd-Cycle separator on the fractional graph!
// For an edge (u, v) in E, an odd cycle C has sum_{i in C} x_i > (|C|-1)/2
// <=> sum_{i in C} (1 - 2 x_i) < 1 (where edge weight w(a, b) = 1 - x_a - x_b >= 0 since x_a + x_b <= 1!).
// In the bipartite double cover (u_0, u_1), a shortest path from u_0 to u_1 with weight < 1 is a violated odd cycle!
int find_violated_odd_cycles(void* ptr, const double* x, double tol, int max_cycles,
                             int* out_verts, int max_out_verts, int* out_offsets) {
    auto* ctx = static_cast<GraphCtx*>(ptr);
    int n = ctx->n;
    // Active vertices with x[i] > 1e-4
    std::vector<int> active;
    for (int i = 0; i < n; ++i) if (x[i] > 1e-4) active.push_back(i);
    if (active.empty()) { out_offsets[0] = 0; return 0; }
    std::sort(active.begin(), active.end(), [&](int a, int b) { return x[a] > x[b]; });

    // Local active graph for fast Dijkstra
    int na = (int)active.size();
    std::vector<int> g2a(n, -1);
    for (int i = 0; i < na; ++i) g2a[active[i]] = i;
    std::vector<std::vector<std::pair<int, double>>> aadj(na);
    for (int i = 0; i < na; ++i) {
        int u = active[i];
        for (int v : ctx->adj[u]) {
            int j = g2a[v];
            if (j >= 0) {
                double w = std::max(0.0, 1.0 - x[u] - x[v]);
                if (w < 0.999) aadj[i].push_back({j, w});
            }
        }
    }

    std::set<std::vector<int>> unique_cycles;
    int num_found = 0, pos_out = 0;
    out_offsets[0] = 0;

    int lim_src = std::min(na, 250);
    std::vector<double> dist(2 * na);
    std::vector<int> prev(2 * na);

    for (int src = 0; src < lim_src && num_found < max_cycles; ++src) {
        std::fill(dist.begin(), dist.end(), 1e18);
        std::fill(prev.begin(), prev.end(), -1);
        using P = std::pair<double, int>;
        std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
        dist[2 * src] = 0.0;
        pq.push({0.0, 2 * src});
        double thresh = 1.0 - 2.0 * tol;
        while (!pq.empty()) {
            auto [d, st] = pq.top(); pq.pop();
            if (d > dist[st] + 1e-12 || d >= thresh) continue;
            if (st == 2 * src + 1) break;
            int u = st >> 1, par = st & 1;
            for (auto& [v, w] : aadj[u]) {
                int nst = (v << 1) | (par ^ 1);
                double nd = d + w;
                if (nd < dist[nst] && nd < thresh) {
                    dist[nst] = nd;
                    prev[nst] = st;
                    pq.push({nd, nst});
                }
            }
        }
        if (dist[2 * src + 1] < thresh) {
            // Reconstruct closed odd walk from src_0 to src_1
            std::vector<int> walk;
            int cur = 2 * src + 1;
            while (cur != -1) {
                walk.push_back(cur >> 1);
                cur = prev[cur];
            }
            // Extract a simple odd cycle from the odd walk!
            // walk[0] == walk.back() == src, length = walk.size() - 1 (odd!)
            std::vector<int> cyc;
            std::map<int, int> first_pos;
            for (int k = 0; k < (int)walk.size(); ++k) {
                int v = walk[k];
                auto it = first_pos.find(v);
                if (it != first_pos.end()) {
                    int len = k - it->second;
                    if (len >= 3 && (len & 1)) {
                        cyc.assign(walk.begin() + it->second, walk.begin() + k);
                        break;
                    }
                    // Even sub-cycle: shortcut!
                }
                first_pos[v] = k;
            }
            if (cyc.size() >= 3 && (cyc.size() & 1)) {
                // Verify simple odd cycle in G and check true violation!
                bool ok = true;
                double sumx = 0.0;
                std::set<int> uniq_v;
                std::vector<int> gcyc;
                for (size_t k = 0; k < cyc.size(); ++k) {
                    int u = active[cyc[k]];
                    int v = active[cyc[(k + 1) % cyc.size()]];
                    if (!has_edge(ctx, u, v) || !uniq_v.insert(u).second) { ok = false; break; }
                    sumx += x[u];
                    gcyc.push_back(u);
                }
                if (ok && sumx > (double)((gcyc.size() - 1) / 2) + tol) {
                    // Canonicalize by sorting for dedup (note: store in cycle order for verification!)
                    std::vector<int> key = gcyc;
                    std::sort(key.begin(), key.end());
                    if (unique_cycles.insert(key).second) {
                        if (pos_out + (int)gcyc.size() <= max_out_verts) {
                            for (int u : gcyc) out_verts[pos_out++] = u;
                            out_offsets[++num_found] = pos_out;
                        }
                    }
                }
            }
        }
    }
    return num_found;
}

// Build a targeted Bounded-Treewidth induced subgraph H <= G (width <= W_max) concentrated on active fractional vertices!
// Maximizes sum_{(u,v) in E(H)} edge_weight(u,v) where edge_weight = x[u]*x[v] (focusing DP right on the fractional core!).
// Returns subgraph handle id >= 0.
int add_targeted_tw_subgraph(void* ptr, const double* x, int W_max, int max_verts, int seed, int* out_nverts, int* out_nedges) {
    auto* ctx = static_cast<GraphCtx*>(ptr);
    int n = ctx->n;
    std::mt19937 rng(seed);

    // Select candidate vertex pool: top active vertices with x[i] > 1e-4 (capped at max_verts for fast exact DP!)
    std::vector<int> pool;
    for (int i = 0; i < n; ++i) if (x[i] > 1e-4) pool.push_back(i);
    if (pool.size() < 4) {
        // fallback: pick random vertices
        pool.resize(std::min(n, max_verts));
        std::iota(pool.begin(), pool.end(), 0);
    }
    // Sort by x[i] * random jitter descending so multiple calls explore different parts of the fractional core!
    std::uniform_real_distribution<double> ud(0.7, 1.3);
    std::vector<std::pair<double, int>> scored;
    for (int u : pool) scored.push_back({x[u] * ud(rng), u});
    std::sort(scored.begin(), scored.end(), [](auto& a, auto& b) { return a.first > b.first; });
    if ((int)scored.size() > max_verts) scored.resize(max_verts);

    int nv = (int)scored.size();
    std::vector<int> l2g(nv);
    std::vector<int> g2l(n, -1);
    for (int i = 0; i < nv; ++i) { l2g[i] = scored[i].second; g2l[l2g[i]] = i; }

    // Induced adjacency & edge scores x[u]*x[v]
    std::vector<std::vector<int>> ladj(nv);
    for (int i = 0; i < nv; ++i) {
        int u = l2g[i];
        for (int v : ctx->adj[u]) {
            int j = g2l[v];
            if (j >= 0) ladj[i].push_back(j);
        }
    }

    auto escore = [&](int a, int b) -> double {
        return x[l2g[a]] * x[l2g[b]] + 1e-6;
    };

    // Grow a dense partial W_max-tree on these nv vertices!
    std::vector<char> in_H(nv, 0);
    std::vector<std::vector<int>> bags;
    std::vector<int> add_order;
    add_order.reserve(nv);
    std::vector<std::set<int>> h_adj(nv);
    int placed = 0;

    while (placed < nv) {
        // Seed vertex with highest weighted incident edges among unplaced
        int best_s = -1; double bsv = -1.0;
        for (int i = 0; i < nv; ++i) {
            if (in_H[i]) continue;
            double sv = x[l2g[i]];
            for (int j : ladj[i]) if (!in_H[j]) sv += escore(i, j);
            if (sv > bsv) { bsv = sv; best_s = i; }
        }
        std::vector<int> bag = {best_s};
        in_H[best_s] = 1; add_order.push_back(best_s); placed++;

        while ((int)bag.size() < W_max + 1 && placed < nv) {
            std::map<int, double> csc;
            for (int b : bag) for (int w : ladj[b]) if (!in_H[w]) csc[w] += escore(b, w);
            if (csc.empty()) break;
            int bv = -1; double bsc = -1.0;
            for (auto& [w, sc] : csc) if (sc > bsc) { bsc = sc; bv = w; }
            if (bv == -1) break;
            for (int b : bag) if (has_edge(ctx, l2g[bv], l2g[b])) { h_adj[bv].insert(b); h_adj[b].insert(bv); }
            bag.push_back(bv);
            in_H[bv] = 1; add_order.push_back(bv); placed++;
        }
        bags.push_back(bag);

        // Grow tree decomposition from recent bags
        std::vector<int> act_bags = {(int)bags.size() - 1};
        while (placed < nv) {
            std::map<int, std::pair<double, int>> best_for_v;
            int start_ai = std::max(0, (int)act_bags.size() - 20);
            for (int ai = start_ai; ai < (int)act_bags.size(); ++ai) {
                int bi = act_bags[ai];
                const auto& bg = bags[bi];
                std::map<int, std::vector<std::pair<double, int>>> hits;
                for (int u : bg) for (int w : ladj[u]) if (!in_H[w]) hits[w].push_back({escore(u, w), u});
                for (auto& [w, lst] : hits) {
                    if ((int)lst.size() > W_max) {
                        std::partial_sort(lst.begin(), lst.begin() + W_max, lst.end(),
                                          [](auto& a, auto& b) { return a.first > b.first; });
                        lst.resize(W_max);
                    }
                    double tot = 0; for (auto& pr : lst) tot += pr.first;
                    auto it = best_for_v.find(w);
                    if (it == best_for_v.end() || tot > it->second.first) best_for_v[w] = {tot, bi};
                }
            }
            if (best_for_v.empty()) break;
            int bv = -1; double bsc = -1.0; int bbi = -1;
            for (auto& [w, pr] : best_for_v) if (pr.first > bsc) { bsc = pr.first; bv = w; bbi = pr.second; }
            if (bv == -1) break;
            const auto& pbag = bags[bbi];
            std::vector<std::pair<double, int>> su;
            for (int u : pbag) su.push_back({has_edge(ctx, l2g[bv], l2g[u]) ? escore(bv, u) : 0.0, u});
            std::sort(su.begin(), su.end(), [](auto& a, auto& b) { return a.first > b.first; });
            std::vector<int> sub;
            for (int i = 0; i < std::min((int)su.size(), W_max); ++i) sub.push_back(su[i].second);
            for (int u : sub) if (has_edge(ctx, l2g[bv], l2g[u])) { h_adj[bv].insert(u); h_adj[u].insert(bv); }
            sub.push_back(bv);
            bags.push_back(std::move(sub));
            act_bags.push_back((int)bags.size() - 1);
            in_H[bv] = 1; add_order.push_back(bv); placed++;
        }
    }

    // Precompile exact elimination plan in reverse of add_order!
    TWSubgraph H;
    H.nv = nv;
    H.local_to_global = l2g;
    for (int u = 0; u < nv; ++u)
        for (int w : h_adj[u]) if (u < w) {
            if (!has_edge(ctx, l2g[u], l2g[w])) {
                std::fprintf(stderr, "CHECK FAILED: twdp_oracle added non-existent edge (%d, %d)\n", l2g[u], l2g[w]);
                return -1;
            }
            H.local_edges.push_back({u, w});
        }

    std::vector<int> elim_order(add_order.rbegin(), add_order.rend());
    std::vector<int> elim_pos(nv);
    for (int i = 0; i < nv; ++i) elim_pos[elim_order[i]] = i;
    std::vector<std::vector<int>> bchildren(nv);
    H.plan.resize(nv);
    H.width = 0;

    for (int s = 0; s < nv; ++s) {
        int v = elim_order[s];
        ElimStep es;
        es.var = v;
        es.child_steps = bchildren[s];
        std::vector<int> sc;
        for (int w : h_adj[v]) if (elim_pos[w] > s) sc.push_back(w);
        for (int cs : es.child_steps) for (int u : H.plan[cs].scope) if (u != v) sc.push_back(u);
        std::sort(sc.begin(), sc.end());
        sc.erase(std::unique(sc.begin(), sc.end()), sc.end());
        if ((int)sc.size() > W_max || (int)sc.size() >= 32) {
            std::fprintf(stderr, "CHECK FAILED: twdp_oracle scope size %zu exceeds W_max=%d\n", sc.size(), W_max);
            return -1;
        }
        if ((int)sc.size() > H.width) H.width = (int)sc.size();
        es.scope = sc;
        uint32_t rm = 0;
        for (int k = 0; k < (int)sc.size(); ++k) if (h_adj[v].count(sc[k])) rm |= (1U << k);
        es.real_nbr_mask = rm;
        for (int cs : es.child_steps) {
            const auto& csc = H.plan[cs].scope;
            int vb = -1;
            std::vector<int> sbits, dbits;
            for (int k = 0; k < (int)csc.size(); ++k) {
                if (csc[k] == v) vb = k;
                else {
                    sbits.push_back(k);
                    dbits.push_back((int)(std::lower_bound(sc.begin(), sc.end(), csc[k]) - sc.begin()));
                }
            }
            es.child_v_bit.push_back(vb);
            es.child_src_bits.push_back(std::move(sbits));
            es.child_dst_bits.push_back(std::move(dbits));
        }
        if (!sc.empty()) {
            int earliest = nv;
            for (int u : sc) earliest = std::min(earliest, elim_pos[u]);
            bchildren[earliest].push_back(s);
        }
        H.plan[s] = std::move(es);
    }

    int hid = (int)ctx->subs.size();
    *out_nverts = nv;
    *out_nedges = (int)H.local_edges.size();
    ctx->subs.push_back(std::move(H));
    return hid;
}

void get_subgraph_verts(void* ptr, int hid, int* out_gverts) {
    auto* ctx = static_cast<GraphCtx*>(ptr);
    const auto& H = ctx->subs[hid];
    for (int i = 0; i < H.nv; ++i) out_gverts[i] = H.local_to_global[i];
}

double solve_tw_subgraph_double(void* ptr, int hid, const double* local_w, int* out_local_x) {
    auto* ctx = static_cast<GraphCtx*>(ptr);
    return solve_sub_impl<double>(ctx->subs[hid], local_w, out_local_x);
}

i64 solve_tw_subgraph_int64(void* ptr, int hid, const i64* local_w, int* out_local_x) {
    auto* ctx = static_cast<GraphCtx*>(ptr);
    if (!ctx || hid < 0 || hid >= (int)ctx->subs.size()) {
        std::fprintf(stderr, "CHECK FAILED: twdp_oracle invalid subgraph handle %d\n", hid);
        std::abort();
    }
    const auto& H = ctx->subs[hid];
    i64 val = solve_sub_impl<i64>(H, local_w, out_local_x);
    // Always-on independent feasibility & objective verification (must not vanish under -DNDEBUG)
    for (auto& [u, w] : H.local_edges) {
        if (out_local_x[u] && out_local_x[w]) {
            std::fprintf(stderr, "CHECK FAILED: twdp_oracle witness violates edge (%d, %d)\n", u, w);
            std::abort();
        }
    }
    i64 chk = 0;
    for (int i = 0; i < H.nv; ++i) if (out_local_x[i]) chk += local_w[i];
    if (chk != val) {
        std::fprintf(stderr, "CHECK FAILED: twdp_oracle objective mismatch (%lld != %lld)\n",
                     (long long)chk, (long long)val);
        std::abort();
    }
    return val;
}

} // extern "C"
