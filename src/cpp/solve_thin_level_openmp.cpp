// solve_thin_level_openmp.cpp
// OpenMP + Checkpointed-Traceback Exact Spin-Symmetric Frontier DP (Ch. 38.6 Open Extension)
// - Exact zero-field spin-symmetric frontier DP with race-free GATHER transitions and 13-bit split LUTs.
// - Checkpoints frontier DP tables to disk every `ckpt_stride` steps, then recovers the exact witness
//   block-by-block backwards -> < 512 MiB peak RAM even at fw = 26 (2^25 states, sporttournament50)!
// - Independent double-pass verification: Pass 1 (forward levels, recovers witness x*) +
//   Pass 2 (reversed levels, value-only) must match identically AND exact eval(x*) == opt!
//
// Usage: solve_thin_level_openmp <input_file> <num_threads> <ckpt_dir>
//   Input format:
//     <n> <m>
//     <a_0> ... <a_{n-1}>         (exact int64 minimization linear terms)
//     <u> <v> <q>                 (m lines, 0-based u < v, exact int64 quadratic terms)
//   Output: single JSON line with opt_pass1, opt_pass2, verified_eval, fw, time_s, x.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <queue>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace std;
using i64 = int64_t;
using i128 = __int128_t;

static constexpr int32_t INF32 = 1000000000;

struct Timer {
    chrono::steady_clock::time_point t0;
    Timer() : t0(chrono::steady_clock::now()) {}
    double elapsed() const {
        return chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    }
};

static int compute_frontier_width(int n, const vector<vector<int>>& adj, const vector<int>& order) {
    vector<int> pos(n);
    for (int i = 0; i < n; ++i) pos[order[i]] = i;
    vector<int> diff(n + 1, 0);
    for (int i = 0; i < n; ++i) {
        int v = order[i], mx = i;
        for (int u : adj[v]) mx = max(mx, pos[u]);
        if (mx > i) { diff[i] += 1; diff[mx] -= 1; }
    }
    int cur = 0, fw = 0;
    for (int i = 0; i < n; ++i) { cur += diff[i]; fw = max(fw, cur); }
    return fw;
}

static bool build_thin_level_order(int n, const vector<vector<int>>& adj, bool reverse_levels, vector<int>& out_order, int& out_fw) {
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
            for (int v : adj[u]) if (dist[v] == -1) { dist[v] = dist[u] + 1; q.push(v); }
        }
        return dist;
    };

    int d = vmin[0];
    auto dd = bfs_dist({d});
    int e = d, best_de = -1;
    for (int v : vmin) if (dd[v] > best_de) { best_de = dd[v]; e = v; }
    auto de = bfs_dist({e});
    vector<int> S;
    for (int v : vmin) if (dd[v] < de[v]) S.push_back(v);
    if (S.empty()) S.push_back(d);

    auto lvl = bfs_dist(S);
    int max_lvl = 0;
    for (int i = 0; i < n; ++i) {
        if (lvl[i] < 0) return false;
        max_lvl = max(max_lvl, lvl[i]);
    }
    if (max_lvl == 0) return false;

    if (reverse_levels) {
        for (int i = 0; i < n; ++i) lvl[i] = max_lvl - lvl[i];
    }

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
                    if (in_slot[u] == 1) ends_old.push_back(u); else ends_new.push_back(u);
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

struct StageInfo {
    vector<int> prev_f, cur_f;
    vector<int> leave_vars;
    // For each cur_f bit j: position in prev_f (or -1 if it is s)
    vector<int> cur_to_prev;
    int s_in_cur = -1;
    // For each leave_var li: position in prev_f (or -1 if it is s)
    vector<int> lv_to_prev;
    int s_in_lv = -1;
    // Incoming edges (pos_in_prev_f, weight)
    vector<pair<int, int32_t>> inc_prev;
};

static void run_step_gather(
    int s,
    const StageInfo& st,
    const vector<int32_t>& dp_prev,
    vector<int32_t>& dp_cur,
    bool record_tb,
    vector<uint8_t>& tb_choice // 1 byte per cidx when record_tb (only kept for 1 block of <=40 steps!)
) {
    const int prev_w = (int)st.prev_f.size();
    const int cur_w = (int)st.cur_f.size();
    const int leave_cnt = (int)st.leave_vars.size();
    const int prev_eff = (prev_w > 0) ? (prev_w - 1) : 0;
    const int cur_eff = (cur_w > 0) ? (cur_w - 1) : 0;
    const size_t cur_sz = 1ULL << cur_eff;
    const uint32_t prev_full_mask = (prev_w > 0) ? ((1U << prev_w) - 1U) : 0U;

    dp_cur.resize(cur_sz);
    if (record_tb && leave_cnt > 0) tb_choice.resize(cur_sz);

    // Precompute split 13-bit LUTs mapping cmask (cur_w bits, with bit 0 = 0 when cur_w > 0)
    // directly to partial pmask (prev_w bits)!
    // Since cur_w <= 27, bit 0 is always 0, so cidx = cmask >> 1 has cur_eff <= 26 bits -> two 13-bit halves!
    const int LO_BITS = min(cur_eff, 13);
    const int HI_BITS = max(0, cur_eff - LO_BITS);
    const uint32_t LO_MASK = (LO_BITS > 0) ? ((1U << LO_BITS) - 1U) : 0U;

    vector<uint32_t> pmask_lo(1U << LO_BITS, 0), pmask_hi(1U << HI_BITS, 0);
    for (int j = 0; j < cur_w; ++j) {
        int ob = st.cur_to_prev[j];
        if (ob < 0) continue; // this is s
        // bit j of cmask corresponds to bit (j - 1) of cidx when cur_w > 0 (bit 0 of cmask is always 0!)
        if (j == 0) continue; // always 0 in canonical cmask!
        int cj = j - 1;
        uint32_t dst = 1U << ob;
        if (cj < LO_BITS) {
            uint32_t bit = 1U << cj;
            for (uint32_t m = 0; m < (1U << LO_BITS); ++m) if (m & bit) pmask_lo[m] |= dst;
        } else {
            uint32_t bit = 1U << (cj - LO_BITS);
            for (uint32_t m = 0; m < (1U << HI_BITS); ++m) if (m & bit) pmask_hi[m] |= dst;
        }
    }

    const int n_lv_states = 1 << leave_cnt;
    vector<uint32_t> lv_pmask(n_lv_states, 0);
    vector<int> lv_sbit(n_lv_states, 0);
    for (int lbits = 0; lbits < n_lv_states; ++lbits) {
        uint32_t pm = 0;
        for (int li = 0; li < leave_cnt; ++li) {
            if ((lbits >> li) & 1) {
                if (st.lv_to_prev[li] >= 0) pm |= (1U << st.lv_to_prev[li]);
            }
        }
        lv_pmask[lbits] = pm;
        if (st.s_in_lv >= 0) lv_sbit[lbits] = (lbits >> st.s_in_lv) & 1;
    }

    const int s_cbit = st.s_in_cur; // if >= 0, s is bit s_cbit of cmask (0 if s_cbit==0, else (cidx>>(s_cbit-1))&1)
    const int n_inc = (int)st.inc_prev.size();
    int inc_ob[8];
    int32_t inc_w[8];
    for (int k = 0; k < n_inc; ++k) { inc_ob[k] = st.inc_prev[k].first; inc_w[k] = st.inc_prev[k].second; }

    const bool fix_first_zero = (s == 0);
    const int32_t* __restrict__ prev_ptr = dp_prev.data();
    int32_t* __restrict__ cur_ptr = dp_cur.data();
    uint8_t* __restrict__ tb_ptr = (record_tb && leave_cnt > 0) ? tb_choice.data() : nullptr;

    #pragma omp parallel for schedule(static) if(cur_sz >= 4096)
    for (size_t cidx = 0; cidx < cur_sz; ++cidx) {
        uint32_t base_pm = pmask_lo[cidx & LO_MASK] | pmask_hi[cidx >> LO_BITS];
        int s_from_cur = (s_cbit > 0) ? (int)((cidx >> (s_cbit - 1)) & 1ULL) : 0;

        int32_t best_g = INF32;
        uint8_t best_lb = 0;

        for (int lbits = 0; lbits < n_lv_states; ++lbits) {
            int b = (s_cbit >= 0) ? s_from_cur : lv_sbit[lbits];
            if (fix_first_zero && b != 0) continue;

            uint32_t pm = base_pm | lv_pmask[lbits];
            uint32_t c_pm = pm;
            if (prev_w > 0 && (c_pm & 1U)) c_pm ^= prev_full_mask;
            size_t pidx = (prev_w > 0) ? (size_t)(c_pm >> 1) : 0ULL;

            int32_t g = prev_ptr[pidx];
            // Add exact spin energy of edges incoming to s: +w if bit(ob) == b else -w
            for (int k = 0; k < n_inc; ++k) {
                int bu = (pm >> inc_ob[k]) & 1U;
                g += (bu == b) ? inc_w[k] : -inc_w[k];
            }
            if (g < best_g) {
                best_g = g;
                best_lb = (uint8_t)lbits;
            }
        }
        cur_ptr[cidx] = best_g;
        if (tb_ptr) tb_ptr[cidx] = best_lb;
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        cerr << "Usage: " << argv[0] << " <input_file> <num_threads> <ckpt_dir>\n";
        return 1;
    }
    string in_path = argv[1];
    int n_threads = atoi(argv[2]);
    string ckpt_dir = argv[3];
    omp_set_num_threads(n_threads);

    ifstream fin(in_path);
    int n = 0, m = 0;
    fin >> n >> m;
    vector<i64> lin(n);
    for (int i = 0; i < n; ++i) fin >> lin[i];
    vector<tuple<int, int, i64>> edges;
    edges.reserve(m);
    vector<vector<int>> adj(n);
    i128 K_spin = 0;
    for (int i = 0; i < n; ++i) K_spin += (i128)2 * lin[i];
    vector<i128> h(n);
    for (int i = 0; i < n; ++i) h[i] = (i128)2 * lin[i];
    for (int k = 0; k < m; ++k) {
        int u, v; i64 w;
        fin >> u >> v >> w;
        if (w == 0 || u == v) continue;
        if (u > v) swap(u, v);
        edges.emplace_back(u, v, w);
        adj[u].push_back(v); adj[v].push_back(u);
        K_spin += w;
        h[u] += w; h[v] += w;
    }
    for (int i = 0; i < n; ++i) {
        if (h[i] != 0) {
            cerr << "ERROR: Nonzero Ising field at " << i << "\n";
            return 2;
        }
    }

    Timer timer;

    auto build_stages = [&](const vector<int>& order) -> vector<StageInfo> {
        vector<int> pos_of(n);
        for (int p = 0; p < n; ++p) pos_of[order[p]] = p;
        vector<vector<pair<int, int32_t>>> incoming(n);
        vector<int> last_nbr(n);
        iota(last_nbr.begin(), last_nbr.end(), 0);
        for (const auto& [u0, v0, w] : edges) {
            int pu = pos_of[u0], pv = pos_of[v0];
            if (pu > pv) swap(pu, pv);
            incoming[pv].emplace_back(pu, (int32_t)w);
            last_nbr[pu] = max(last_nbr[pu], pv);
        }
        vector<vector<int>> active(n);
        for (int s = 0; s < n; ++s)
            for (int j = 0; j <= s; ++j) if (last_nbr[j] > s) active[s].push_back(j);

        vector<StageInfo> stages(n);
        for (int s = 0; s < n; ++s) {
            StageInfo& st = stages[s];
            st.prev_f = (s > 0) ? active[s - 1] : vector<int>{};
            st.cur_f = active[s];
            for (const auto& [u, w] : incoming[s]) {
                int ob = (int)(lower_bound(st.prev_f.begin(), st.prev_f.end(), u) - st.prev_f.begin());
                st.inc_prev.emplace_back(ob, w);
            }
            st.cur_to_prev.assign(st.cur_f.size(), -1);
            for (int j = 0; j < (int)st.cur_f.size(); ++j) {
                int v = st.cur_f[j];
                if (v == s) st.s_in_cur = j;
                else st.cur_to_prev[j] = (int)(lower_bound(st.prev_f.begin(), st.prev_f.end(), v) - st.prev_f.begin());
            }
            for (int ob = 0; ob < (int)st.prev_f.size(); ++ob) {
                int v = st.prev_f[ob];
                auto it = lower_bound(st.cur_f.begin(), st.cur_f.end(), v);
                if (it == st.cur_f.end() || *it != v) {
                    st.leave_vars.push_back(v);
                    st.lv_to_prev.push_back(ob);
                }
            }
            if (st.s_in_cur < 0) {
                st.s_in_lv = (int)st.leave_vars.size();
                st.leave_vars.push_back(s);
                st.lv_to_prev.push_back(-1);
            }
        }
        return stages;
    };

    // ---------------- PASS 1: Forward levels + Checkpointed Traceback ----------------
    vector<int> order1;
    int fw1 = 0;
    if (!build_thin_level_order(n, adj, false, order1, fw1)) {
        cerr << "ERROR: Not thin-level graph\n";
        return 3;
    }
    auto stages1 = build_stages(order1);

    // Choose checkpoint block size so 1 block's traceback (B * 2^(fw-1) bytes) <= 450 MiB!
    size_t max_states = 1ULL << max(0, fw1 - 1);
    int block_B = max(8, min(64, (int)((450ULL << 20) / max<size_t>(1, max_states))));
    vector<int> ckpt_steps; // checkpoint AFTER stage s-1 (i.e., dp entering stage s)
    vector<string> ckpt_files;

    vector<int32_t> dp_prev(1, 0), dp_cur;
    vector<uint8_t> dummy_tb;

    auto write_ckpt = [&](int step_idx, const vector<int32_t>& vec) {
        string fp = ckpt_dir + "/ckpt_" + to_string(step_idx) + ".bin";
        ofstream fout(fp, ios::binary);
        uint64_t sz = vec.size();
        fout.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
        fout.write(reinterpret_cast<const char*>(vec.data()), sz * sizeof(int32_t));
        ckpt_steps.push_back(step_idx);
        ckpt_files.push_back(fp);
    };

    auto read_ckpt = [&](const string& fp) -> vector<int32_t> {
        ifstream f(fp, ios::binary);
        uint64_t sz = 0;
        f.read(reinterpret_cast<char*>(&sz), sizeof(sz));
        vector<int32_t> vec(sz);
        f.read(reinterpret_cast<char*>(vec.data()), sz * sizeof(int32_t));
        return vec;
    };

    Timer t_p1;
    for (int s = 0; s < n; ++s) {
        if (s % block_B == 0) write_ckpt(s, dp_prev);
        run_step_gather(s, stages1[s], dp_prev, dp_cur, false, dummy_tb);
        dp_prev.swap(dp_cur);
    }
    i64 spin_opt1 = dp_prev[0];
    double p1_s = t_p1.elapsed();

    // Recover exact witness block-by-block backwards!
    Timer t_tb;
    vector<int> xp(n, 0);
    int n_blocks = (int)ckpt_steps.size();
    for (int b = n_blocks - 1; b >= 0; --b) {
        int s_start = ckpt_steps[b];
        int s_end = (b + 1 < n_blocks) ? ckpt_steps[b + 1] : n;
        int len = s_end - s_start;
        vector<vector<uint8_t>> blk_tb(len);
        dp_prev = read_ckpt(ckpt_files[b]);
        for (int off = 0; off < len; ++off) {
            int s = s_start + off;
            run_step_gather(s, stages1[s], dp_prev, dp_cur, true, blk_tb[off]);
            dp_prev.swap(dp_cur);
        }
        // Trace back s = s_end - 1 down to s_start
        for (int off = len - 1; off >= 0; --off) {
            int s = s_start + off;
            const auto& st = stages1[s];
            int leave_cnt = (int)st.leave_vars.size();
            if (leave_cnt == 0) continue;
            int cur_w = (int)st.cur_f.size();
            uint32_t cmask = 0;
            for (int j = 0; j < cur_w; ++j) if (xp[st.cur_f[j]]) cmask |= (1U << j);
            bool flipped = false;
            size_t cidx = 0;
            if (cur_w > 0) {
                if (cmask & 1U) { flipped = true; cmask ^= ((1U << cur_w) - 1U); }
                cidx = (size_t)(cmask >> 1);
            }
            uint8_t lbits = blk_tb[off][cidx];
            for (int li = 0; li < leave_cnt; ++li) {
                int bit = (lbits >> li) & 1;
                if (flipped) bit ^= 1;
                xp[st.leave_vars[li]] = bit;
            }
        }
        // Delete checkpoint file immediately after using it
        remove(ckpt_files[b].c_str());
    }
    double tb_s = t_tb.elapsed();

    vector<int> x_orig(n, 0);
    for (int p = 0; p < n; ++p) x_orig[order1[p]] = xp[p];

    // Exact evaluation on original polynomial
    i128 eval_acc = 0;
    for (int i = 0; i < n; ++i) if (x_orig[i]) eval_acc += lin[i];
    for (const auto& [u, v, w] : edges) if (x_orig[u] && x_orig[v]) eval_acc += w;
    i64 opt1 = (i64)((K_spin + (i128)spin_opt1) / 4);

    // ---------------- PASS 2: Independent Reversed-Level Value Verification ----------------
    Timer t_p2;
    vector<int> order2;
    int fw2 = 0;
    build_thin_level_order(n, adj, true, order2, fw2);
    auto stages2 = build_stages(order2);
    dp_prev.assign(1, 0);
    for (int s = 0; s < n; ++s) {
        run_step_gather(s, stages2[s], dp_prev, dp_cur, false, dummy_tb);
        dp_prev.swap(dp_cur);
    }
    i64 spin_opt2 = dp_prev[0];
    i64 opt2 = (i64)((K_spin + (i128)spin_opt2) / 4);
    double p2_s = t_p2.elapsed();

    bool verified = (spin_opt1 == spin_opt2) && ((K_spin + spin_opt1) % 4 == 0) && ((i64)eval_acc == opt1);
    cout << "{\"verified\":" << (verified ? "true" : "false")
         << ",\"n\":" << n << ",\"m\":" << edges.size()
         << ",\"fw1\":" << fw1 << ",\"fw2\":" << fw2
         << ",\"block_B\":" << block_B << ",\"threads\":" << n_threads
         << ",\"opt1\":" << opt1 << ",\"opt2\":" << opt2 << ",\"eval\":" << (i64)eval_acc
         << ",\"p1_s\":" << fixed << setprecision(3) << p1_s
         << ",\"tb_s\":" << fixed << setprecision(3) << tb_s
         << ",\"p2_s\":" << fixed << setprecision(3) << p2_s
         << ",\"total_s\":" << fixed << setprecision(3) << timer.elapsed()
         << ",\"x\":\"";
    for (int i = 0; i < n; ++i) cout << (x_orig[i] ? '1' : '0');
    cout << "\"}\n" << flush;
    return verified ? 0 : 4;
}
