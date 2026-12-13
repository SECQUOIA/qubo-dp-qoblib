// qubo_dp_unified.cpp
// Unified persistent-worker exact QUBO DP engine for Raw vs. Strong vs. Weak benchmarking:
//   - Connected-component decomposition (exact)
//   - Exact zero-field global spin-flip gauge breaking on high-degree master/hub vertices
//     (x[v*] = 0 when h_i == 0 for all i in component and deg(v*) is a hub), followed by
//     re-splitting into connected components (100% exact!)
//   - Exact graph metrics: degeneracy (dg), min-degree width (md_w), min-fill width (mf_w),
//     Ch. 38.3.4 thin-level detection & ordering, and best frontier width (fw) across
//     {thin-level, min-fill, reversed min-fill, RCM/BFS}
//   - Stage 1a: Exact Min-Fill Variable Elimination (exact int64 or double when non-integer)
//   - Stage 1b: Exact Dense Frontier DP (with flip-symmetry halving when zero-field) for
//     narrow-frontier components (effective width <= 21) where VE width > ve_max_w
//   - Stage 2: Exact Backward WMB-MM (i128-scaled) Pruned Sparse Frontier DP (__uint128_t keys,
//     up to fw <= 126, g+R beam heuristic + 1-flip polish, exact traceback + certified anytime LB)

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace std;

using i64 = int64_t;
using i128 = __int128_t;
using u128 = __uint128_t;

static constexpr i128 WMB_SCALE = 1024;
static constexpr i64 INF64 = (1LL << 60);

struct Timer {
    chrono::steady_clock::time_point t0;
    Timer() : t0(chrono::steady_clock::now()) {}
    double elapsed() const {
        return chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    }
};

static inline i128 div_floor_i128(i128 a, i128 b) {
    if (a >= 0) return a / b;
    return -(((-a) + b - 1) / b);
}

static inline i128 div_ceil_i128(i128 a, i128 b) {
    if (a >= 0) return (a + b - 1) / b;
    return -((-a) / b);
}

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

static bool parse_strict_double(const string& tok, double& out) {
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
};

static ElimPlan compute_elim_order(int n, const vector<vector<int>>& adj, bool use_minfill, int width_abort = 60, double max_sec = 2.0) {
    Timer et;
    ElimPlan plan;
    plan.order.reserve(n);
    vector<vector<int>> g = adj;
    for (auto& nb : g) {
        sort(nb.begin(), nb.end());
        nb.erase(unique(nb.begin(), nb.end()), nb.end());
    }
    vector<char> alive(n, 1);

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
    vector<char> dirty(n, 1);
    using PQItem = tuple<int, int, int>;
    priority_queue<PQItem, vector<PQItem>, greater<PQItem>> pq;

    if (!use_minfill) {
        for (int i = 0; i < n; ++i) pq.emplace((int)g[i].size(), i, i);
    } else {
        for (int i = 0; i < n; ++i) {
            fill_val[i] = ((int)g[i].size() <= width_abort + 4) ? count_fill(i) : 1000000000;
            dirty[i] = 0;
            pq.emplace(fill_val[i], (int)g[i].size(), i);
        }
    }

    int rem = n;
    int steps = 0;
    while (rem > 0) {
        if ((++steps & 255) == 0 && et.elapsed() > max_sec) {
            plan.aborted = true;
            for (int i = 0; i < n; ++i) if (alive[i]) plan.order.push_back(i);
            return plan;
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
                if (dirty[v]) {
                    fill_val[v] = ((int)g[v].size() <= width_abort + 4) ? count_fill(v) : 1000000000;
                    dirty[v] = 0;
                    pq.emplace(fill_val[v], (int)g[v].size(), v);
                    continue;
                }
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
        if (plan.width > width_abort) {
            plan.aborted = true;
            for (int i = 0; i < n; ++i) if (alive[i]) plan.order.push_back(i);
            return plan;
        }

        vector<int> nb = g[best_v];
        g[best_v].clear();
        for (int u : nb) {
            auto& nu = g[u];
            auto it = lower_bound(nu.begin(), nu.end(), best_v);
            if (it != nu.end() && *it == best_v) nu.erase(it);
        }
        vector<int> touched;
        if (use_minfill) touched.reserve(nb.size() * 4);
        for (int u : nb) {
            if (use_minfill) { dirty[u] = 1; touched.push_back(u); }
        }
        for (int i = 0; i < d; ++i) {
            int a = nb[i];
            for (int j = i + 1; j < d; ++j) {
                int b = nb[j];
                auto& na = g[a];
                auto it = lower_bound(na.begin(), na.end(), b);
                if (it == na.end() || *it != b) {
                    na.insert(it, b);
                    auto& nb_vec = g[b];
                    auto it2 = lower_bound(nb_vec.begin(), nb_vec.end(), a);
                    nb_vec.insert(it2, a);
                    if (use_minfill) {
                        for (int w : g[a]) if (alive[w]) { dirty[w] = 1; touched.push_back(w); }
                        for (int w : g[b]) if (alive[w]) { dirty[w] = 1; touched.push_back(w); }
                    }
                }
            }
        }
        if (!use_minfill) {
            for (int u : nb) pq.emplace((int)g[u].size(), u, u);
        } else {
            sort(touched.begin(), touched.end());
            touched.erase(unique(touched.begin(), touched.end()), touched.end());
            for (int u : touched) {
                if (!alive[u]) continue;
                fill_val[u] = ((int)g[u].size() <= width_abort + 4) ? count_fill(u) : 1000000000;
                dirty[u] = 0;
                pq.emplace(fill_val[u], (int)g[u].size(), u);
            }
        }
    }
    return plan;
}

static bool detect_thin_levels(int n, const vector<vector<int>>& adj, vector<int>& out_order, int& out_fw) {
    if (n <= 1) return false;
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
    int e = d, best_de = -1;
    for (int v : vmin) {
        if (dd[v] > best_de) { best_de = dd[v]; e = v; }
    }
    vector<int> de = bfs_dist({e});
    vector<int> S;
    for (int v : vmin) if (dd[v] < de[v]) S.push_back(v);
    if (S.empty()) S.push_back(d);

    vector<int> lvl = bfs_dist(S);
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

    for (int t = 0; t < max_lvl; ++t) {
        vector<int> in_slot(n, 0);
        for (int v : levels[t]) in_slot[v] = 1;
        for (int v : levels[t + 1]) in_slot[v] = 2;

        vector<char> vis(n, 0);
        struct Comp { int surplus; int min_id; vector<int> next_verts; };
        vector<Comp> comps;
        vector<int> slot_verts;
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
    }
    if ((int)out_order.size() != n) return false;
    out_fw = compute_frontier_width(n, adj, out_order);
    return true;
}

static vector<int> compute_rcm_order(int n, const vector<vector<int>>& adj) {
    int start = 0;
    for (int i = 1; i < n; ++i) if (adj[i].size() < adj[start].size()) start = i;
    for (int pass = 0; pass < 3; ++pass) {
        vector<int> dist(n, -1);
        queue<int> q;
        dist[start] = 0; q.push(start);
        int far = start;
        while (!q.empty()) {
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
    while (!q.empty()) {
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
// Stage 1a: Exact Variable Elimination (i64 or double)
// ============================================================

template <typename Val>
struct ExactVEResult {
    bool ok = false;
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
    double time_limit_s,
    const Timer& timer,
    uint64_t max_table_entries = 32000000ULL
) {
    ExactVEResult<Val> res;
    struct Factor {
        vector<int> vars;
        vector<Val> tab;
    };

    vector<Factor> factors;
    factors.reserve(n + edges.size());
    for (int i = 0; i < n; ++i) {
        if (lin[i] != 0) factors.push_back({{i}, {Val(0), lin[i]}});
    }
    for (const auto& [u, v, w] : edges) {
        if (w != 0) {
            int a = min(u, v), b = max(u, v);
            factors.push_back({{a, b}, {Val(0), Val(0), Val(0), w}});
        }
    }

    struct TraceRec {
        int v;
        vector<int> scope;
        vector<uint8_t> choice;
    };
    vector<TraceRec> trace;
    trace.reserve(n);

    vector<int> pos(n);
    for (int i = 0; i < n; ++i) pos[order[i]] = i;

    vector<vector<int>> buckets(n);
    vector<char> alive_f(factors.size(), 1);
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

    for (int step = 0; step < n; ++step) {
        if (timer.elapsed() > time_limit_s) return res;
        int v = order[step];
        vector<int> fids;
        for (int fid : buckets[step]) if (alive_f[fid]) fids.push_back(fid);
        buckets[step].clear();

        vector<int> scope;
        for (int fid : fids) {
            for (int u : factors[fid].vars) if (u != v) scope.push_back(u);
        }
        sort(scope.begin(), scope.end());
        scope.erase(unique(scope.begin(), scope.end()), scope.end());

        int k = (int)scope.size();
        if (k > 24) return res;
        uint64_t sz = 1ULL << k;
        if (sz > max_table_entries) return res;

        struct FMap {
            int fid;
            int v_bit;
            vector<int> scope_bits;
        };
        vector<FMap> fmaps;
        fmaps.reserve(fids.size());
        for (int fid : fids) {
            FMap fm;
            fm.fid = fid;
            fm.v_bit = -1;
            const auto& fv = factors[fid].vars;
            for (int j = 0; j < (int)fv.size(); ++j) {
                if (fv[j] == v) fm.v_bit = j;
                else {
                    int idx = (int)(lower_bound(scope.begin(), scope.end(), fv[j]) - scope.begin());
                    fm.scope_bits.push_back(idx);
                }
            }
            fmaps.push_back(std::move(fm));
        }

        vector<Val> s0(sz, Val(0)), s1(sz, Val(0));
        for (const auto& fm : fmaps) {
            const auto& tab = factors[fm.fid].tab;
            int d_other = (int)fm.scope_bits.size();
            int vb = fm.v_bit;
            if (d_other == 0) {
                Val c0 = tab[0], c1 = tab[1];
                for (uint64_t m = 0; m < sz; ++m) { s0[m] += c0; s1[m] += c1; }
            } else if (d_other == 1) {
                int b0 = fm.scope_bits[0];
                int i00 = 0, i01 = (vb == 0) ? 2 : 1;
                int i10 = (1 << vb), i11 = i10 | i01;
                Val t00 = tab[i00], t01 = tab[i01], t10 = tab[i10], t11 = tab[i11];
                uint64_t bit0 = (1ULL << b0);
                for (uint64_t m = 0; m < sz; ++m) {
                    if (m & bit0) { s0[m] += t01; s1[m] += t11; }
                    else          { s0[m] += t00; s1[m] += t10; }
                }
            } else {
                int fdeg = d_other + 1;
                vector<int> src_pos(d_other);
                int p = 0;
                for (int j = 0; j < fdeg; ++j) if (j != vb) src_pos[p++] = j;
                int v_mask = (1 << vb);
                vector<int> bit_contrib(k, 0);
                for (int t = 0; t < d_other; ++t) bit_contrib[fm.scope_bits[t]] = (1 << src_pos[t]);
                int fidx = 0;
                s0[0] += tab[0];
                s1[0] += tab[v_mask];
                for (uint64_t m = 1; m < sz; ++m) {
                    int lsb = __builtin_ctzll(m);
                    fidx += bit_contrib[lsb];
                    for (int b = 0; b < lsb; ++b) fidx -= bit_contrib[b];
                    s0[m] += tab[fidx];
                    s1[m] += tab[fidx | v_mask];
                }
            }
        }

        for (int fid : fids) {
            alive_f[fid] = 0;
            live_entries -= factors[fid].tab.size();
            factors[fid].tab.clear();
            factors[fid].tab.shrink_to_fit();
        }

        vector<Val> new_tab(sz);
        vector<uint8_t> ch(sz);
        for (uint64_t m = 0; m < sz; ++m) {
            if (s1[m] < s0[m]) { new_tab[m] = s1[m]; ch[m] = 1; }
            else               { new_tab[m] = s0[m]; ch[m] = 0; }
        }
        trace.push_back({v, scope, std::move(ch)});
        if (k == 0) {
            const_sum += new_tab[0];
        } else {
            int nfid = (int)factors.size();
            live_entries += sz;
            res.peak_entries = max(res.peak_entries, live_entries);
            factors.push_back({std::move(scope), std::move(new_tab)});
            alive_f.push_back(1);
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
// Stage 1b: Exact Dense Frontier DP (with optional global flip symmetry)
// Handles thin-level / narrow-frontier graphs (e.g. sporttournament22..44)
// up to effective width <= 21 (<= 2M entries, ~16 MB RAM, zero hash overhead!)
// ============================================================

static ExactVEResult<i64> run_exact_dense_frontier_dp(
    int n,
    const vector<i64>& lin_orig,
    const vector<tuple<int, int, i64>>& edges_orig,
    const vector<int>& order,
    bool zero_field_sym,
    double time_limit_s,
    const Timer& timer,
    int max_eff_w = 21
) {
    ExactVEResult<i64> res;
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

    // Build frontiers active[s] after placing p = 0..s
    vector<vector<int>> active(n);
    int max_w = 0;
    for (int s = 0; s < n; ++s) {
        for (int j = 0; j <= s; ++j) if (last_nbr[j] > s) active[s].push_back(j);
        max_w = max(max_w, (int)active[s].size());
    }
    int eff_w = zero_field_sym ? max(0, max_w - 1) : max_w;
    if (eff_w > max_eff_w) return res;

    // Check total packed traceback bytes <= 256 MB
    uint64_t total_tb_bits = 0;
    for (int s = 0; s < n; ++s) {
        int prev_w = (s > 0) ? (int)active[s - 1].size() : 0;
        int cur_w = (int)active[s].size();
        int ext_w = prev_w + 1; // extended frontier before leaving vars are eliminated
        int leave_cnt = ext_w - cur_w;
        if (leave_cnt > 0) {
            int cur_eff = (zero_field_sym && cur_w > 0) ? (cur_w - 1) : cur_w;
            total_tb_bits += (uint64_t)leave_cnt * (1ULL << cur_eff);
        }
    }
    if (total_tb_bits > (256ULL << 23)) return res; // > 256 MiB traceback

    // Bit-packed traceback per stage s: for each canonical state idx in 0..cur_sz-1,
    // store `leave_cnt` bits (packed sequentially into uint64_t words).
    struct StageTrace {
        vector<int> leave_vars;
        vector<uint64_t> bits;
    };
    vector<StageTrace> traces(n);

    // Table representation:
    // If !zero_field_sym: table of size 1 << w, index m has bit j = value of active[s][j].
    // If zero_field_sym and w > 0: canonical representative has bit 0 (active[s][0]) == 0!
    // So table has size 1 << (w - 1), index idx encodes bits 1..w-1 (full mask = idx << 1).
    // When zero_field_sym is true, run in exact integer spin form:
    //   4 * f(x) = K + sum_{(u,v)} q_{uv} * s_u * s_v,   K = 2*sum(lin) + sum(q_{uv}),  s_i = 2*x_i - 1.
    // Every individual edge term q_{uv} s_u s_v is strictly invariant under global bit flip,
    // so intermediate frontier canonicalization (bit 0 == 0) is 100% exact!
    i128 K_spin = 0;
    if (zero_field_sym) {
        for (int p = 0; p < n; ++p) K_spin += (i128)2 * lin[p];
        for (const auto& [u0, v0, w] : edges_orig) K_spin += w;
    }

    vector<i64> dp(1, 0);
    res.peak_entries = 1;

    for (int s = 0; s < n; ++s) {
        if (timer.elapsed() > time_limit_s) return res;
        const auto& prev_f = (s > 0) ? active[s - 1] : vector<int>{};
        const auto& cur_f = active[s];
        int prev_w = (int)prev_f.size();
        int cur_w = (int)cur_f.size();

        vector<pair<int, i64>> inc_bits;
        for (const auto& [u, w] : incoming[s]) {
            int ob = (int)(lower_bound(prev_f.begin(), prev_f.end(), u) - prev_f.begin());
            inc_bits.emplace_back(ob, w);
        }
        vector<int> keep_old_to_new(prev_w, -1);
        int s_new_bit = -1;
        vector<int> leave_vars;
        vector<int> leave_ext_pos;
        for (int ob = 0; ob < prev_w; ++ob) {
            auto it = lower_bound(cur_f.begin(), cur_f.end(), prev_f[ob]);
            if (it != cur_f.end() && *it == prev_f[ob]) {
                keep_old_to_new[ob] = (int)(it - cur_f.begin());
            } else {
                leave_vars.push_back(prev_f[ob]);
                leave_ext_pos.push_back(ob);
            }
        }
        {
            auto it = lower_bound(cur_f.begin(), cur_f.end(), s);
            if (it != cur_f.end() && *it == s) s_new_bit = (int)(it - cur_f.begin());
            else {
                leave_vars.push_back(s);
                leave_ext_pos.push_back(prev_w);
            }
        }
        int leave_cnt = (int)leave_vars.size();

        int prev_eff = (zero_field_sym && prev_w > 0) ? (prev_w - 1) : prev_w;
        int cur_eff = (zero_field_sym && cur_w > 0) ? (cur_w - 1) : cur_w;
        size_t prev_sz = 1ULL << prev_eff;
        size_t cur_sz = 1ULL << cur_eff;
        res.peak_entries = max<uint64_t>(res.peak_entries, cur_sz);

        vector<i64> next_dp(cur_sz, INF64);
        vector<uint64_t> tb_words;
        if (leave_cnt > 0) {
            size_t total_bits = cur_sz * (size_t)leave_cnt;
            tb_words.assign((total_bits + 63) / 64, 0ULL);
        }

        uint32_t cur_full_mask = (cur_w > 0) ? ((1U << cur_w) - 1U) : 0U;
        uint32_t leave_full_mask = (leave_cnt > 0) ? ((1U << leave_cnt) - 1U) : 0U;

        vector<pair<int, int>> keep_pairs;
        for (int ob = 0; ob < prev_w; ++ob) if (keep_old_to_new[ob] >= 0) keep_pairs.emplace_back(ob, keep_old_to_new[ob]);

        vector<pair<int, int>> leave_old_pairs;
        int s_leave_bit = -1;
        for (int li = 0; li < leave_cnt; ++li) {
            if (leave_ext_pos[li] == prev_w) s_leave_bit = li;
            else leave_old_pairs.emplace_back(leave_ext_pos[li], li);
        }

        // Precompute 11-bit split LUTs for O(1) bit permutation (pmask -> base_cur, base_leave)
        // Since prev_w <= 22, low 11 bits + high 11 bits cover all 22 bits in 2 L1-cache loads!
        const int LO_BITS = min(prev_w, 11);
        const int HI_BITS = max(0, prev_w - LO_BITS);
        const uint32_t LO_MASK = (LO_BITS > 0) ? ((1U << LO_BITS) - 1U) : 0U;
        vector<uint32_t> cur_lo(1U << LO_BITS, 0), cur_hi(1U << HI_BITS, 0);
        vector<uint32_t> lv_lo(1U << LO_BITS, 0), lv_hi(1U << HI_BITS, 0);
        for (const auto& [ob, nb] : keep_pairs) {
            if (ob < LO_BITS) {
                uint32_t bit = 1U << ob, dst = 1U << nb;
                for (uint32_t m = 0; m < (1U << LO_BITS); ++m) if (m & bit) cur_lo[m] |= dst;
            } else {
                uint32_t bit = 1U << (ob - LO_BITS), dst = 1U << nb;
                for (uint32_t m = 0; m < (1U << HI_BITS); ++m) if (m & bit) cur_hi[m] |= dst;
            }
        }
        for (const auto& [ob, li] : leave_old_pairs) {
            if (ob < LO_BITS) {
                uint32_t bit = 1U << ob, dst = 1U << li;
                for (uint32_t m = 0; m < (1U << LO_BITS); ++m) if (m & bit) lv_lo[m] |= dst;
            } else {
                uint32_t bit = 1U << (ob - LO_BITS), dst = 1U << li;
                for (uint32_t m = 0; m < (1U << HI_BITS); ++m) if (m & bit) lv_hi[m] |= dst;
            }
        }

        int b_hi = (zero_field_sym && prev_w == 0) ? 0 : 1;
        const int n_inc = (int)inc_bits.size();
        const int* inc_ob = nullptr;
        const i64* inc_w = nullptr;
        vector<int> inc_ob_v(n_inc);
        vector<i64> inc_w_v(n_inc);
        for (int k = 0; k < n_inc; ++k) { inc_ob_v[k] = inc_bits[k].first; inc_w_v[k] = inc_bits[k].second; }
        if (n_inc > 0) { inc_ob = inc_ob_v.data(); inc_w = inc_w_v.data(); }
        const i64 lin_s = lin[s];
        const uint32_t s_new_mask = (s_new_bit >= 0) ? (1U << s_new_bit) : 0U;
        const uint32_t s_lv_mask = (s_leave_bit >= 0) ? (1U << s_leave_bit) : 0U;
        const bool zf_prev = (zero_field_sym && prev_w > 0);
        const bool zf_cur = (zero_field_sym && cur_w > 0);

        for (size_t pidx = 0; pidx < prev_sz; ++pidx) {
            if ((pidx & 65535) == 0 && timer.elapsed() > time_limit_s) return res;
            i64 g0 = dp[pidx];
            if (g0 >= INF64 / 2) continue;
            uint32_t pmask = zf_prev ? ((uint32_t)pidx << 1) : (uint32_t)pidx;
            uint32_t plo = pmask & LO_MASK;
            uint32_t phi = pmask >> LO_BITS;

            uint32_t base_cur = cur_lo[plo] | cur_hi[phi];
            uint32_t base_leave = lv_lo[plo] | lv_hi[phi];

            i64 delta0 = 0, delta1 = 0;
            if (zero_field_sym) {
                for (int k = 0; k < n_inc; ++k) {
                    i64 w = inc_w[k];
                    if ((pmask >> inc_ob[k]) & 1U) { delta0 -= w; delta1 += w; }
                    else                           { delta0 += w; delta1 -= w; }
                }
            } else {
                delta1 = lin_s;
                for (int k = 0; k < n_inc; ++k)
                    if ((pmask >> inc_ob[k]) & 1U) delta1 += inc_w[k];
            }

            for (int b = 0; b <= b_hi; ++b) {
                i64 ng = g0 + (b ? delta1 : delta0);
                uint32_t cmask = base_cur | (b ? s_new_mask : 0U);
                uint32_t lbits = base_leave | (b ? s_lv_mask : 0U);

                size_t cidx;
                if (zf_cur) {
                    if (cmask & 1U) {
                        cmask ^= cur_full_mask;
                        lbits ^= leave_full_mask;
                    }
                    cidx = (size_t)(cmask >> 1);
                } else {
                    cidx = (size_t)cmask;
                }

                if (ng < next_dp[cidx]) {
                    next_dp[cidx] = ng;
                    if (leave_cnt == 1) {
                        if (lbits & 1U) tb_words[cidx >> 6] |= (1ULL << (cidx & 63));
                        else            tb_words[cidx >> 6] &= ~(1ULL << (cidx & 63));
                    } else if (leave_cnt > 1) {
                        size_t bit_off = cidx * (size_t)leave_cnt;
                        for (int li = 0; li < leave_cnt; ++li) {
                            size_t bp = bit_off + (size_t)li;
                            if ((lbits >> li) & 1U) tb_words[bp >> 6] |= (1ULL << (bp & 63));
                            else                    tb_words[bp >> 6] &= ~(1ULL << (bp & 63));
                        }
                    }
                }
            }
        }

        traces[s] = {std::move(leave_vars), std::move(tb_words)};
        dp = std::move(next_dp);
    }

    vector<int> xp(n, 0);
    for (int s = n - 1; s >= 0; --s) {
        const auto& tr = traces[s];
        int leave_cnt = (int)tr.leave_vars.size();
        if (leave_cnt == 0) continue;
        const auto& cur_f = active[s];
        int cur_w = (int)cur_f.size();
        uint32_t cmask = 0;
        for (int j = 0; j < cur_w; ++j) if (xp[cur_f[j]]) cmask |= (1U << j);
        bool flipped = false;
        size_t cidx = 0;
        if (zero_field_sym && cur_w > 0) {
            if (cmask & 1U) {
                flipped = true;
                cmask ^= ((1U << cur_w) - 1U);
            }
            cidx = (size_t)(cmask >> 1);
        } else {
            cidx = (size_t)cmask;
        }
        size_t bit_off = cidx * (size_t)leave_cnt;
        for (int li = 0; li < leave_cnt; ++li) {
            size_t bp = bit_off + (size_t)li;
            int bit = (int)((tr.bits[bp >> 6] >> (bp & 63)) & 1ULL);
            if (flipped) bit ^= 1;
            xp[tr.leave_vars[li]] = bit;
        }
    }

    res.x.assign(n, 0);
    for (int p = 0; p < n; ++p) res.x[order[p]] = xp[p];
    if (zero_field_sym) {
        i128 num = K_spin + (i128)dp[0];
        if (num % 4 != 0) return res;
        res.opt = (i64)(num / 4);
    } else {
        res.opt = dp[0];
    }
    res.ok = true;
    return res;
}

// ============================================================
// Stage 2: Exact-Scaled Backward WMB-MM + Pruned Sparse Frontier DP
// ============================================================

struct WmbFactor {
    vector<int> vars;
    vector<i128> vals;
};

struct SuffixStage {
    vector<pair<vector<int>, vector<i128>>> terms;
    i128 const_term = 0;
};

struct PrunedDPResult {
    bool solved = false;
    bool ran_wmb = false;
    bool aborted = false;
    i64 ub = INF64;
    i64 lb = -INF64;
    vector<int> best_x;
    uint64_t peak_states = 0;
    double wmb_s = 0.0;
};

static inline i64 eval_qubo_int(int n, const vector<i64>& lin, const vector<tuple<int, int, i64>>& edges, const vector<int>& x) {
    i128 acc = 0;
    for (int i = 0; i < n; ++i) if (x[i]) acc += lin[i];
    for (const auto& [u, v, w] : edges) if (x[u] && x[v]) acc += w;
    return (i64)acc;
}

static void local_polish_1flip(
    int n,
    const vector<i64>& lin,
    const vector<vector<pair<int, i64>>>& wadj,
    vector<int>& x,
    i64& obj,
    int fixed_v = -1
) {
    bool improved = true;
    int passes = 0;
    while (improved && passes < 64) {
        improved = false;
        ++passes;
        for (int v = 0; v < n; ++v) {
            if (v == fixed_v) continue;
            i64 delta = lin[v];
            for (const auto& [u, w] : wadj[v]) if (x[u]) delta += w;
            if (x[v] == 0) {
                if (delta < 0) { x[v] = 1; obj += delta; improved = true; }
            } else {
                if (-delta < 0) { x[v] = 0; obj -= delta; improved = true; }
            }
        }
    }
}

static PrunedDPResult run_wmb_pruned_frontier_dp(
    int n,
    const vector<i64>& lin_orig,
    const vector<tuple<int, int, i64>>& edges_orig,
    const vector<int>& order,
    int w_b,
    uint64_t max_states,
    double time_limit_s,
    const Timer& timer,
    bool zero_field_sym,
    bool run_forward_dp
) {
    PrunedDPResult res;
    Timer t_wmb;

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

    vector<int> last_nbr(n, 0);
    for (int p = 0; p < n; ++p) last_nbr[p] = p;
    for (const auto& [pu, pv, w] : edges) last_nbr[pu] = max(last_nbr[pu], pv);

    vector<vector<int>> active_at(n);
    int max_fw = 0;
    for (int s = 0; s < n; ++s) {
        for (int j = 0; j <= s; ++j) if (last_nbr[j] > s) active_at[s].push_back(j);
        max_fw = max(max_fw, (int)active_at[s].size());
    }
    if (run_forward_dp && max_fw > 126) run_forward_dp = false;

    int fixed_p = zero_field_sym ? 0 : -1;

    vector<WmbFactor> active_factors;
    active_factors.reserve(n + edges.size());
    vector<char> fact_alive;
    i128 c_const = 0;
    vector<SuffixStage> suffixes(n);

    auto add_factor = [&](vector<int> vs, vector<i128> vals) {
        if (vs.empty()) { c_const += vals[0]; return; }
        active_factors.push_back({std::move(vs), std::move(vals)});
        fact_alive.push_back(1);
    };

    vector<vector<int>> bkt(n);
    auto place_wmb = [&](int fid) {
        int mx = active_factors[fid].vars.back();
        bkt[mx].push_back(fid);
    };

    for (int p = n - 1; p >= 0; --p) {
        if (timer.elapsed() > time_limit_s) { res.aborted = true; return res; }
        if (run_forward_dp) {
            SuffixStage& st = suffixes[p];
            st.const_term = c_const;
            const auto& front = active_at[p];
            for (int fid = 0; fid < (int)active_factors.size(); ++fid) {
                if (!fact_alive[fid]) continue;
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
            int fid = (int)active_factors.size();
            add_factor({p}, {0, (i128)lin[p] * WMB_SCALE});
            place_wmb(fid);
        }
        for (const auto& [u, w] : incoming[p]) {
            int fid = (int)active_factors.size();
            add_factor({u, p}, {0, 0, 0, (i128)w * WMB_SCALE});
            place_wmb(fid);
        }

        vector<int> fids;
        for (int fid : bkt[p]) if (fact_alive[fid]) fids.push_back(fid);
        bkt[p].clear();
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
                int pmask = (1 << pb);
                if (d_other == 0) {
                    i128 v0 = fvals[0], v1 = fvals[1];
                    for (size_t m = 0; m < half; ++m) { tabs[k][m] += v0; tabs[k][m + half] += v1; }
                } else if (d_other == 1) {
                    int sb = map_bit[0];
                    size_t smask = 1ULL << sb;
                    i128 a00 = fvals[0], a01 = fvals[1], a10 = fvals[2], a11 = fvals[3];
                    for (size_t m = 0; m < half; ++m) {
                        if (m & smask) { tabs[k][m] += a01; tabs[k][m + half] += a11; }
                        else           { tabs[k][m] += a00; tabs[k][m + half] += a10; }
                    }
                } else {
                    vector<int> contrib(d, 0);
                    for (int j = 0; j < d_other; ++j) contrib[map_bit[j]] = (1 << j);
                    int fidx = 0;
                    tabs[k][0] += fvals[0];
                    tabs[k][half] += fvals[pmask];
                    for (size_t m = 1; m < half; ++m) {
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
            fact_alive[fid] = 0;
            active_factors[fid].vals.clear();
            active_factors[fid].vals.shrink_to_fit();
        }

        if (r >= 2 && p != fixed_p) {
            vector<i128> m0(r, 0), m1(r, 0);
            i128 sum0 = 0, sum1 = 0;
            for (int k = 0; k < r; ++k) {
                size_t half = tabs[k].size() / 2;
                i128 mn0 = tabs[k][0], mn1 = tabs[k][half];
                for (size_t m = 1; m < half; ++m) {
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
                for (size_t m = 0; m < half; ++m) { tabs[k][m] += d0; tabs[k][m + half] += d1; }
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
            if (p == fixed_p) {
                for (size_t m = 0; m < half; ++m) out[m] = tabs[k][m];
            } else {
                for (size_t m = 0; m < half; ++m) out[m] = min(tabs[k][m], tabs[k][m + half]);
            }
            if (mbs[k].scope.empty()) c_const += out[0];
            else {
                int nfid = (int)active_factors.size();
                add_factor(std::move(mbs[k].scope), std::move(out));
                place_wmb(nfid);
            }
        }
    }

    i64 lb0 = (i64)div_ceil_i128(c_const, WMB_SCALE);
    res.lb = lb0;
    res.ran_wmb = true;
    res.wmb_s = t_wmb.elapsed();

    auto eval_suffix = [&](int s, u128 mask) -> i64 {
        const auto& st = suffixes[s];
        i128 tot = st.const_term;
        for (const auto& [fbits, vals] : st.terms) {
            size_t fidx = 0;
            for (size_t j = 0; j < fbits.size(); ++j)
                if ((mask >> fbits[j]) & 1) fidx |= (1ULL << j);
            tot += vals[fidx];
        }
        return (i64)div_ceil_i128(tot, WMB_SCALE);
    };

    auto eval_pos = [&](const vector<int>& xp) -> i64 {
        i128 acc = 0;
        for (int p = 0; p < n; ++p) if (xp[p]) acc += lin[p];
        for (const auto& [pu, pv, w] : edges) if (xp[pu] && xp[pv]) acc += w;
        return (i64)acc;
    };

    vector<int> best_xp(n, 0);
    i64 best_ub = eval_pos(best_xp);
    local_polish_1flip(n, lin, wadj, best_xp, best_ub, fixed_p);

    {
        vector<int> cand(n, 1);
        if (fixed_p >= 0) cand[fixed_p] = 0;
        i64 cobj = eval_pos(cand);
        local_polish_1flip(n, lin, wadj, cand, cobj, fixed_p);
        if (cobj < best_ub) { best_ub = cobj; best_xp = cand; }

        uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (uint64_t)n;
        auto next_u64 = [&]() {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            return rng * 0x2545F4914F6CDD1DULL;
        };
        int n_starts = min(24, max(8, 2000 / max(1, n)));
        for (int r = 0; r < n_starts; ++r) {
            for (int p = 0; p < n; ++p) cand[p] = (p == fixed_p) ? 0 : (int)(next_u64() & 1);
            cobj = eval_pos(cand);
            local_polish_1flip(n, lin, wadj, cand, cobj, fixed_p);
            if (cobj < best_ub) { best_ub = cobj; best_xp = cand; }
        }
    }

    if (run_forward_dp) {
        vector<vector<pair<int, i64>>> inc_bit(n);
        vector<vector<pair<int, int>>> keep_map(n);
        vector<int> s_new_bit(n, -1);
        for (int s = 0; s < n; ++s) {
            const auto& prev_f = (s > 0) ? active_at[s - 1] : vector<int>{};
            const auto& cur_f = active_at[s];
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

        const int BEAM = 256;
        struct BeamNode { i64 f_est; i64 g; u128 mask; vector<uint8_t> bits; };
        vector<BeamNode> beam;
        beam.push_back({lb0, 0, 0, {}});
        for (int s = 0; s < n && !beam.empty(); ++s) {
            if (timer.elapsed() > time_limit_s) break;
            vector<BeamNode> nxt;
            nxt.reserve(beam.size() * 2);
            int b_lo = 0, b_hi = (s == fixed_p) ? 0 : 1;
            for (const auto& nd : beam) {
                u128 base_mask = 0;
                for (const auto& [ob, nb] : keep_map[s])
                    if ((nd.mask >> ob) & 1) base_mask |= (u128(1) << nb);
                i64 delta1 = lin[s];
                for (const auto& [ob, w] : inc_bit[s])
                    if ((nd.mask >> ob) & 1) delta1 += w;
                for (int b = b_lo; b <= b_hi; ++b) {
                    i64 ng = nd.g + (b ? delta1 : 0);
                    u128 nm = base_mask;
                    if (b && s_new_bit[s] >= 0) nm |= (u128(1) << s_new_bit[s]);
                    i64 R = eval_suffix(s, nm);
                    if (ng + R >= best_ub) continue;
                    vector<uint8_t> nbits = nd.bits;
                    nbits.push_back((uint8_t)b);
                    nxt.push_back({ng + R, ng, nm, std::move(nbits)});
                }
            }
            if (nxt.empty()) break;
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
            beam = std::move(uniq);
        }
        for (const auto& nd : beam) {
            if ((int)nd.bits.size() == n) {
                vector<int> cand(n);
                for (int p = 0; p < n; ++p) cand[p] = nd.bits[p];
                i64 cobj = nd.g;
                local_polish_1flip(n, lin, wadj, cand, cobj, fixed_p);
                if (cobj < best_ub) { best_ub = cobj; best_xp = cand; }
            }
        }

        if (lb0 >= best_ub) {
            res.solved = true;
            res.ub = best_ub;
            res.lb = best_ub;
            res.best_x.assign(n, 0);
            for (int p = 0; p < n; ++p) res.best_x[order[p]] = best_xp[p];
            res.peak_states = 1;
            return res;
        }

        struct StateRec { u128 mask; i64 g; i64 r_val; };
        struct TraceLink { int32_t parent; uint8_t bit; };
        vector<vector<TraceLink>> tb(n);
        vector<StateRec> cur_layer;
        cur_layer.push_back({0, 0, lb0});

        bool capped = false;
        i64 certified_lb = lb0;

        for (int s = 0; s < n; ++s) {
            if (timer.elapsed() > time_limit_s) { capped = true; break; }
            unordered_map<u128, int, U128Hash> next_idx;
            next_idx.reserve(min<size_t>(cur_layer.size() * 2 + 16, max_states + 16));
            vector<StateRec> next_layer;
            next_layer.reserve(min<size_t>(cur_layer.size() * 2 + 16, max_states + 16));
            vector<TraceLink> next_tb;
            next_tb.reserve(min<size_t>(cur_layer.size() * 2 + 16, max_states + 16));

            int b_lo = 0, b_hi = (s == fixed_p) ? 0 : 1;

            for (int idx = 0; idx < (int)cur_layer.size(); ++idx) {
                if ((idx & 4095) == 0 && timer.elapsed() > time_limit_s) { capped = true; break; }
                const auto& st = cur_layer[idx];
                u128 base_mask = 0;
                for (const auto& [ob, nb] : keep_map[s])
                    if ((st.mask >> ob) & 1) base_mask |= (u128(1) << nb);
                i64 delta1 = lin[s];
                for (const auto& [ob, w] : inc_bit[s])
                    if ((st.mask >> ob) & 1) delta1 += w;
                for (int b = b_lo; b <= b_hi; ++b) {
                    i64 ng = st.g + (b ? delta1 : 0);
                    u128 nm = base_mask;
                    if (b && s_new_bit[s] >= 0) nm |= (u128(1) << s_new_bit[s]);

                    auto it = next_idx.find(nm);
                    if (it != next_idx.end()) {
                        StateRec& existing = next_layer[it->second];
                        if (ng < existing.g) {
                            existing.g = ng;
                            next_tb[it->second] = {idx, (uint8_t)b};
                        }
                    } else {
                        i64 R = eval_suffix(s, nm);
                        if (ng + R >= best_ub) continue;
                        if ((uint64_t)next_layer.size() >= max_states) { capped = true; break; }
                        int nid = (int)next_layer.size();
                        next_idx.emplace(nm, nid);
                        next_layer.push_back({nm, ng, R});
                        next_tb.push_back({idx, (uint8_t)b});
                    }
                }
                if (capped) break;
            }
            if (capped) break;

            i64 stage_min_lb = best_ub;
            for (const auto& st : next_layer)
                if (st.g + st.r_val < stage_min_lb) stage_min_lb = st.g + st.r_val;
            if (stage_min_lb > certified_lb) certified_lb = stage_min_lb;

            res.peak_states = max<uint64_t>(res.peak_states, next_layer.size());
            tb[s] = std::move(next_tb);
            cur_layer = std::move(next_layer);

            if (cur_layer.empty()) {
                res.solved = true;
                res.ub = best_ub;
                res.lb = best_ub;
                res.best_x.assign(n, 0);
                for (int p = 0; p < n; ++p) res.best_x[order[p]] = best_xp[p];
                return res;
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
            res.best_x.assign(n, 0);
            for (int p = 0; p < n; ++p) res.best_x[order[p]] = best_xp[p];
            return res;
        } else {
            res.solved = false;
            res.ub = best_ub;
            res.lb = max(lb0, certified_lb);
            res.best_x.assign(n, 0);
            for (int p = 0; p < n; ++p) res.best_x[order[p]] = best_xp[p];
            return res;
        }
    }

    res.ub = best_ub;
    res.lb = lb0;
    res.solved = (lb0 >= best_ub);
    res.best_x.assign(n, 0);
    for (int p = 0; p < n; ++p) res.best_x[order[p]] = best_xp[p];
    return res;
}

// ============================================================
// Main Persistent Worker Loop
// ============================================================

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    string tok;
    while (cin >> tok) {
        if (tok == "QUIT") break;
        if (tok != "PROBLEM") continue;

        int n = 0, m = 0, is_exact_int = 1, ve_max_w = 22, pruned_max_fw = 48, wmb_wb = 10;
        uint64_t max_states = 1000000;
        double time_limit_s = 5.0;
        if (!(cin >> n >> m >> is_exact_int >> ve_max_w >> pruned_max_fw >> wmb_wb >> max_states >> time_limit_s) ||
            n < 0 || m < 0) {
            cerr << "ERROR: Malformed PROBLEM header\n";
            return 1;
        }

        vector<i64> lin_i(n, 0);
        vector<double> lin_d(n, 0.0);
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
                if (!parse_strict_i64(wtok, lin_i[i])) {
                    input_error = true;
                }
            }
        } else {
            vertex_terms.resize(n);
            for (int i = 0; i < n; ++i) {
                string wtok;
                if (!(cin >> wtok)) {
                    cerr << "ERROR: Unexpected EOF reading linear term " << i << "\n";
                    return 1;
                }
                if (!parse_strict_double(wtok, lin_d[i])) {
                    input_error = true;
                } else if (!isfinite(lin_d[i])) {
                    float_overflow = true;
                } else if (lin_d[i] != 0.0) {
                    vertex_terms[i].push_back(lin_d[i]);
                }
            }
        }

        vector<tuple<int, int, i64>> edges_i;
        vector<tuple<int, int, double>> edges_d;
        vector<vector<int>> adj(n);
        bool int_overflow = false;
        if (is_exact_int) {
            vector<i128> lin128(n);
            for (int i = 0; i < n; ++i) lin128[i] = lin_i[i];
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
            constexpr i128 SAFE_LIM = (i128)INF64 / 4;
            i128 total_abs = 0;
            for (int i = 0; i < n; ++i) {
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
            if (total_abs >= (i128)INF64 / 2) int_overflow = true;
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
                if (!parse_strict_int(utok, u) || !parse_strict_int(vtok, v) || !parse_strict_double(wtok, w) ||
                    u < 0 || u >= n || v < 0 || v >= n) {
                    input_error = true;
                    continue;
                }
                if (!isfinite(w)) {
                    float_overflow = true;
                    continue;
                }
                if (input_error || float_overflow || w == 0.0) continue;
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
            for (int i = 0; i < n && !float_overflow; ++i) {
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

        Timer total_timer;

        if (n == 0) {
            cout << "{\"status\":\"OPTIMAL_EMPTY\",\"n\":0,\"m\":0,\"n_comp\":0,\"n_iso\":0,\"max_comp_n\":0,"
                 << "\"dg\":0,\"md_w\":0,\"mf_w\":0,\"fw\":0,\"is_thin\":false,\"any_thin\":false,\"zero_field\":true,"
                 << "\"hub_fixed\":0,\"ve_comps\":0,\"dense_comps\":0,\"pruned_comps\":0,\"bound_comps\":0,\"skip_comps\":0,"
                 << "\"peak_states\":0,\"dp_s\":0.0,\"wmb_s\":0.0,\"exact_int\":" << (is_exact_int ? "true" : "false")
                 << ",\"obj\":0,\"lb\":0,\"x\":\"\"}\n" << flush;
            continue;
        }

        // Exact zero-field master-node / hub gauge breaking BEFORE component decomposition!
        // On any connected component with exact zero Ising field (2*a_i + sum_j q_ij == 0 for all i),
        // f(x) == f(1-x) identically. If the component has a master/hub vertex v* (deg >= 8 and
        // deg >= 2 * avg_deg, and not a thin-level graph), fixing x[v*] = 0 is 100% exact and
        // deletes all edges incident to v* (splitting disconnected subgraphs apart!).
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
                // Find max-degree vertex & average degree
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

        vertex_terms.clear();

        // Rebuild edges/adj excluding hub_fixed_v (since x[v*] = 0 zeroes all incident terms!)
        vector<tuple<int, int, i64>> rem_edges_i;
        vector<tuple<int, int, double>> rem_edges_d;
        vector<vector<int>> radj(n);
        if (is_exact_int) {
            rem_edges_i.reserve(edges_i.size());
            for (const auto& [u, v, w] : edges_i) {
                if (hub_fixed_v[u] || hub_fixed_v[v]) continue;
                rem_edges_i.emplace_back(u, v, w);
                radj[u].push_back(v);
                radj[v].push_back(u);
            }
        } else {
            rem_edges_d.reserve(edges_d.size());
            for (const auto& [u, v, w] : edges_d) {
                if (hub_fixed_v[u] || hub_fixed_v[v]) continue;
                rem_edges_d.emplace_back(u, v, w);
                radj[u].push_back(v);
                radj[v].push_back(u);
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
            if (radj[i].empty()) {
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
                for (int v : radj[u]) if (comp_id[v] == -1) { comp_id[v] = cid; q.push(v); }
            }
            sort(comps[cid].begin(), comps[cid].end());
        }

        int C = (int)comps.size();
        vector<int> local_idx(n, -1);
        for (int c = 0; c < C; ++c)
            for (int j = 0; j < (int)comps[c].size(); ++j) local_idx[comps[c][j]] = j;

        vector<vector<tuple<int, int, i64>>> comp_edges_i(C);
        vector<vector<tuple<int, int, double>>> comp_edges_d(C);
        if (is_exact_int) {
            for (const auto& [u, v, w] : rem_edges_i) {
                int c = comp_id[u];
                comp_edges_i[c].emplace_back(local_idx[u], local_idx[v], w);
            }
        } else {
            for (const auto& [u, v, w] : rem_edges_d) {
                int c = comp_id[u];
                comp_edges_d[c].emplace_back(local_idx[u], local_idx[v], w);
            }
        }

        int max_comp_n = 0, max_dg = 0, max_md_w = 0, max_mf_w = 0, max_fw = 0;
        bool any_thin = false, all_thin = (C > 0), all_zero_field = true;
        int ve_comps = 0, dense_comps = 0, pruned_comps = 0, bound_comps = 0, skip_comps = 0;
        uint64_t peak_states = 0;
        double total_wmb_s = 0.0;

        bool all_optimal = true;
        bool all_have_lb = true;
        i128 total_obj_i = obj_iso_i, total_lb_i = obj_iso_i;
        double total_obj_d = obj_iso_d, total_lb_d = obj_iso_d;

        vector<int> comp_order(C);
        iota(comp_order.begin(), comp_order.end(), 0);
        sort(comp_order.begin(), comp_order.end(), [&](int a, int b) {
            return comps[a].size() < comps[b].size();
        });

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
            if (is_exact_int) {
                comp_zf = true;
                vector<i128> h(nc, 0);
                for (int j = 0; j < nc; ++j) h[j] = (i128)2 * lin_i[comps[c][j]];
                for (const auto& [u, v, w] : comp_edges_i[c]) { h[u] += w; h[v] += w; }
                for (int j = 0; j < nc; ++j) if (h[j] != 0) { comp_zf = false; break; }
            }
            if (!comp_zf) all_zero_field = false;

            int dg = compute_degeneracy(nc, cadj);
            max_dg = max(max_dg, dg);

            vector<int> tl_order;
            int tl_fw = nc;
            bool is_thin = detect_thin_levels(nc, cadj, tl_order, tl_fw);
            if (is_thin) any_thin = true;
            else all_thin = false;

            int md_w = dg, mf_w = dg;
            ElimPlan mf_plan;
            if (dg <= 50) {
                auto md_plan = compute_elim_order(nc, cadj, false, 52, 1.5);
                md_w = md_plan.aborted ? max(md_plan.width, 53) : md_plan.width;
                if (!md_plan.aborted || md_plan.width <= 52 || nc <= 600) {
                    mf_plan = compute_elim_order(nc, cadj, true, 52, 2.0);
                    mf_w = mf_plan.aborted ? max(mf_plan.width, 53) : mf_plan.width;
                    // If min-fill timed out/aborted but min-degree succeeded with lower width, keep min-degree!
                    if (mf_plan.aborted && !md_plan.aborted) {
                        mf_plan = std::move(md_plan);
                        mf_w = md_w;
                    }
                } else {
                    mf_plan = std::move(md_plan);
                    mf_w = md_w;
                }
            } else {
                md_w = dg; mf_w = dg;
                mf_plan.aborted = true;
                mf_plan.width = dg;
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
            if (nc <= 4000) {
                auto rcm = compute_rcm_order(nc, cadj);
                int fw3 = compute_frontier_width(nc, cadj, rcm);
                if (fw3 < best_fw) { best_fw = fw3; best_forder = std::move(rcm); }
            }
            max_fw = max(max_fw, best_fw);

            // Stage 1a: Exact Min-Fill Variable Elimination
            bool comp_done = false;
            if (!mf_plan.aborted && mf_w <= ve_max_w && mf_plan.total_entries <= 32000000ULL &&
                total_timer.elapsed() < time_limit_s) {
                if (is_exact_int) {
                    vector<i64> clin(nc);
                    for (int j = 0; j < nc; ++j) clin[j] = lin_i[comps[c][j]];
                    auto ve = run_exact_ve<i64>(nc, clin, comp_edges_i[c], mf_plan.order, time_limit_s, total_timer);
                    if (ve.ok && eval_qubo_int(nc, clin, comp_edges_i[c], ve.x) == ve.opt) {
                        for (int j = 0; j < nc; ++j) x_sol[comps[c][j]] = ve.x[j];
                        total_obj_i += ve.opt; total_lb_i += ve.opt;
                        peak_states = max(peak_states, ve.peak_entries);
                        ++ve_comps; comp_done = true;
                    }
                } else {
                    vector<double> clin(nc);
                    for (int j = 0; j < nc; ++j) clin[j] = lin_d[comps[c][j]];
                    auto ve = run_exact_ve<double>(nc, clin, comp_edges_d[c], mf_plan.order, time_limit_s, total_timer);
                    if (ve.ok) {
                        for (int j = 0; j < nc; ++j) x_sol[comps[c][j]] = ve.x[j];
                        total_obj_d += ve.opt; total_lb_d += ve.opt;
                        peak_states = max(peak_states, ve.peak_entries);
                        ++ve_comps; comp_done = true;
                    }
                }
            }
            if (comp_done) continue;

            // Stage 1b: Exact Dense Frontier DP (when effective frontier width <= 21)
            if (is_exact_int && !best_forder.empty() &&
                (comp_zf ? best_fw - 1 : best_fw) <= 21 &&
                total_timer.elapsed() < time_limit_s) {
                vector<i64> clin(nc);
                for (int j = 0; j < nc; ++j) clin[j] = lin_i[comps[c][j]];
                auto df = run_exact_dense_frontier_dp(nc, clin, comp_edges_i[c], best_forder, comp_zf, time_limit_s, total_timer, 21);
                if (df.ok && eval_qubo_int(nc, clin, comp_edges_i[c], df.x) == df.opt) {
                    for (int j = 0; j < nc; ++j) x_sol[comps[c][j]] = df.x[j];
                    total_obj_i += df.opt; total_lb_i += df.opt;
                    peak_states = max(peak_states, df.peak_entries);
                    ++dense_comps; comp_done = true;
                }
            }
            if (comp_done) continue;

            // Stage 2: Exact Backward WMB-MM + Pruned Sparse Frontier DP
            if (is_exact_int && !best_forder.empty() && best_fw <= pruned_max_fw && nc <= 2500 &&
                total_timer.elapsed() < time_limit_s) {
                vector<i64> clin(nc);
                for (int j = 0; j < nc; ++j) clin[j] = lin_i[comps[c][j]];
                int wb_use = wmb_wb;
                if (best_fw >= 24 && wb_use < 12) wb_use = 12;
                auto pr = run_wmb_pruned_frontier_dp(
                    nc, clin, comp_edges_i[c], best_forder, wb_use, max_states,
                    time_limit_s, total_timer, comp_zf, true
                );
                total_wmb_s += pr.wmb_s;
                peak_states = max(peak_states, pr.peak_states);
                if (pr.solved && eval_qubo_int(nc, clin, comp_edges_i[c], pr.best_x) == pr.ub) {
                    for (int j = 0; j < nc; ++j) x_sol[comps[c][j]] = pr.best_x[j];
                    total_obj_i += pr.ub; total_lb_i += pr.lb;
                    ++pruned_comps; comp_done = true;
                } else if (pr.ran_wmb) {
                    for (int j = 0; j < nc; ++j) x_sol[comps[c][j]] = pr.best_x[j];
                    total_obj_i += pr.ub; total_lb_i += pr.lb;
                    ++bound_comps; all_optimal = false; comp_done = true;
                }
            }

            if (!comp_done) {
                ++skip_comps;
                all_optimal = false;
                all_have_lb = false;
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
             << ",\"dp_s\":" << fixed << setprecision(6) << dp_s
             << ",\"wmb_s\":" << fixed << setprecision(6) << total_wmb_s
             << ",\"exact_int\":" << (is_exact_int ? "true" : "false");

        if (all_optimal || all_have_lb) {
            if (status == "NUMERICAL") {
                cout << defaultfloat << setprecision(17) << ",\"obj\":" << total_obj_d << ",\"lb\":null";
            } else if (is_exact_int) cout << ",\"obj\":" << (i64)total_obj_i << ",\"lb\":" << (i64)total_lb_i;
            else cout << defaultfloat << setprecision(17) << ",\"obj\":" << total_obj_d << ",\"lb\":" << total_lb_d;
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
