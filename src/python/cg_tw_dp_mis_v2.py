#!/usr/bin/env python3
"""
Two-phase Certified Master LP for Maximum Independent Set (QOBLIB 07-independentset):
  - Phase 1A/1B: Maximal clique and odd-cycle cutting planes (HiGHS LP)
  - Phase 2: Stabilized bounded-treewidth (W in {8, 10}) exact DP column generation
  - Exact int64 dual certification (D = 100000) with replayable dual certificate JSON
    and standalone exact integer certificate replay verification.
"""
import argparse
import csv
import ctypes
import glob
import json
import lzma
import os
from pathlib import Path
import tempfile
import time
import numpy as np
import highspy

REPO_ROOT = Path(__file__).resolve().parents[2]
_LIB_CACHE: dict[str, ctypes.CDLL] = {}


def load_twdp_lib(lib_path: str | Path | None = None) -> ctypes.CDLL:
    """Lazily load and configure `build/libtwdp.so` (never loaded at import time)."""
    resolved = str(
        Path(lib_path)
        if lib_path is not None
        else Path(os.environ.get("TWDP_LIB", str(REPO_ROOT / "build" / "libtwdp.so")))
    )
    if resolved in _LIB_CACHE:
        return _LIB_CACHE[resolved]
    if not os.path.isfile(resolved):
        raise FileNotFoundError(
            f"Missing shared library {resolved}. Build it first with `make build/libtwdp.so`."
        )
    lib = ctypes.CDLL(resolved)
    lib.graph_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    lib.graph_create.restype = ctypes.c_void_p
    lib.graph_destroy.argtypes = [ctypes.c_void_p]
    lib.find_violated_cliques.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ]
    lib.find_violated_cliques.restype = ctypes.c_int
    lib.find_violated_odd_cycles.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ]
    lib.find_violated_odd_cycles.restype = ctypes.c_int
    lib.add_targeted_tw_subgraph.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.add_targeted_tw_subgraph.restype = ctypes.c_int
    lib.get_subgraph_verts.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.solve_tw_subgraph_double.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
    ]
    lib.solve_tw_subgraph_double.restype = ctypes.c_double
    lib.solve_tw_subgraph_int64.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int),
    ]
    lib.solve_tw_subgraph_int64.restype = ctypes.c_int64
    _LIB_CACHE[resolved] = lib
    return lib


def verify_clique_certificate(vs, adj):
    if len(set(vs)) != len(vs):
        raise ValueError(f"Duplicate vertex in clique certificate: {vs}")
    n = len(adj)
    for v in vs:
        if v < 0 or v >= n:
            raise ValueError(f"Out-of-range vertex {v} in clique certificate")
    for a in range(len(vs)):
        va = vs[a]
        for b in range(a + 1, len(vs)):
            if vs[b] not in adj[va]:
                raise ValueError(f"Non-edge ({va}, {vs[b]}) in clique certificate")


def verify_odd_cycle_certificate(vs, adj):
    if len(vs) < 3 or (len(vs) % 2 != 1) or len(set(vs)) != len(vs):
        raise ValueError(f"Invalid odd-cycle vertex sequence: {vs}")
    n = len(adj)
    for v in vs:
        if v < 0 or v >= n:
            raise ValueError(f"Out-of-range vertex {v} in odd-cycle certificate")
    for k in range(len(vs)):
        if vs[(k + 1) % len(vs)] not in adj[vs[k]]:
            raise ValueError(f"Missing odd-cycle edge ({vs[k]}, {vs[(k + 1) % len(vs)]})")


def _min_fill_order(cm: int, c_adj: list[int]) -> tuple[list[int], int]:
    """Compute a greedy min-fill elimination ordering and its induced elimination width."""
    fill_adj = list(c_adj)
    alive = (1 << cm) - 1
    order: list[int] = []
    max_width = 0
    for _ in range(cm):
        best_v = -1
        best_key = (1 << 30, 1 << 30, 1 << 30)
        rem = alive
        while rem:
            lsb = rem & -rem
            v = lsb.bit_length() - 1
            rem ^= lsb
            nb = fill_adj[v] & alive
            deg = nb.bit_count()
            # Count missing edges among neighbors of v
            fill = 0
            t = nb
            while t:
                u_lsb = t & -t
                u = u_lsb.bit_length() - 1
                t ^= u_lsb
                fill += (t & ~fill_adj[u]).bit_count()
            key = (fill, deg, v)
            if key < best_key:
                best_key = key
                best_v = v
                if fill == 0 and deg <= 1:
                    break
        order.append(best_v)
        nb = fill_adj[best_v] & alive
        deg = nb.bit_count()
        if deg > max_width:
            max_width = deg
        alive ^= 1 << best_v
        # Clique-fill remaining neighbors of best_v
        t = nb
        while t:
            u_lsb = t & -t
            u = u_lsb.bit_length() - 1
            t ^= u_lsb
            fill_adj[u] |= nb ^ u_lsb
    return order, max_width


def _exact_mwis_ve_component(cm: int, cw: list[int], c_adj: list[int], order: list[int]) -> int:
    """Exact arbitrary-precision Python-int variable elimination for MWIS along `order`."""
    remaining_mask = (1 << cm) - 1
    # Active factor tables: list of (scope_tuple, dense_values_list)
    tables: list[tuple[tuple[int, ...], list[int]]] = []
    total_opt = 0

    for v in order:
        remaining_mask ^= 1 << v
        v_tables: list[tuple[tuple[int, ...], list[int]]] = []
        keep_tables: list[tuple[tuple[int, ...], list[int]]] = []
        u_set: set[int] = set()
        for scope, vals in tables:
            if v in scope:
                v_tables.append((scope, vals))
                for u in scope:
                    if u != v:
                        u_set.add(u)
            else:
                keep_tables.append((scope, vals))

        # Include all remaining original neighbors of v
        orig_rem_nb = c_adj[v] & remaining_mask
        t = orig_rem_nb
        while t:
            lsb = t & -t
            u_set.add(lsb.bit_length() - 1)
            t ^= lsb

        u_scope = tuple(sorted(u_set))
        k = len(u_scope)
        wv = cw[v]

        if k == 0:
            val0 = 0
            val1 = wv
            for scope, vals in v_tables:
                # Only v is in scope -> len(scope) == 1
                val0 += vals[0]
                val1 += vals[1]
            total_opt += val1 if val1 > val0 else val0
            tables = keep_tables
            continue

        n_states = 1 << k
        # Mask of bits in u_scope that are original neighbors of v (forbid x_v = 1 when any is 1)
        orig_nb_mask = 0
        for bit_pos, u in enumerate(u_scope):
            if (orig_rem_nb >> u) & 1:
                orig_nb_mask |= 1 << bit_pos

        if not v_tables:
            new_vals = [wv if (mask & orig_nb_mask) == 0 else 0 for mask in range(n_states)]
            keep_tables.append((u_scope, new_vals))
            tables = keep_tables
            continue

        # Accumulate sum of v_tables for x_v = 0 and x_v = 1 via O(2^k) bit-doubling index projection
        acc0 = [0] * n_states
        acc1 = [wv] * n_states
        for scope, vals in v_tables:
            pos_in_scope = {u: idx for idx, u in enumerate(scope)}
            v_bit = 1 << pos_in_scope[v]
            idx_map = [0]
            for u in u_scope:
                p = pos_in_scope.get(u)
                bv = (1 << p) if p is not None else 0
                idx_map.extend([x | bv for x in idx_map])
            for mask in range(n_states):
                base_idx = idx_map[mask]
                acc0[mask] += vals[base_idx]
                acc1[mask] += vals[base_idx | v_bit]

        new_vals = [
            (acc1[m] if acc1[m] > acc0[m] else acc0[m]) if (m & orig_nb_mask) == 0 else acc0[m]
            for m in range(n_states)
        ]
        keep_tables.append((u_scope, new_vals))
        tables = keep_tables

    return total_opt


def _exact_mwis_bnb_component(cm: int, cw: list[int], c_adj: list[int]) -> int:
    """Fallback exact MWIS solver with dynamic component splitting and upper-bound pruning."""
    memo: dict[int, int] = {}

    def solve_sub(avail: int) -> int:
        if avail == 0:
            return 0
        cached = memo.get(avail)
        if cached is not None:
            return cached

        # Peel isolated (degree-0) vertices immediately
        base_w = 0
        cur = avail
        t = cur
        while t:
            lsb = t & -t
            u = lsb.bit_length() - 1
            t ^= lsb
            if (c_adj[u] & cur) == 0:
                base_w += cw[u]
                cur ^= lsb
        if cur == 0:
            memo[avail] = base_w
            return base_w

        # Split dynamically into connected components
        comp_masks: list[int] = []
        unseen = cur
        while unseen:
            seed = unseen & -unseen
            comp = seed
            frontier = seed
            unseen ^= seed
            while frontier:
                lsb = frontier & -frontier
                u = lsb.bit_length() - 1
                frontier ^= lsb
                nbrs = c_adj[u] & unseen
                if nbrs:
                    comp |= nbrs
                    frontier |= nbrs
                    unseen ^= nbrs
            comp_masks.append(comp)

        if len(comp_masks) > 1:
            ans = base_w + sum(solve_sub(cmask) for cmask in comp_masks)
            memo[avail] = ans
            return ans

        # Single connected component: branch on highest-degree vertex (tie-break by weight)
        best_u = -1
        best_key = (-1, -1)
        t = cur
        while t:
            lsb = t & -t
            u = lsb.bit_length() - 1
            t ^= lsb
            key = ((c_adj[u] & cur).bit_count(), cw[u])
            if key > best_key:
                best_key = key
                best_u = u
        u_bit = 1 << best_u
        rest = cur ^ u_bit
        v1 = cw[best_u] + solve_sub(rest & ~c_adj[best_u])
        v2 = solve_sub(rest)
        ans = base_w + (v1 if v1 >= v2 else v2)
        memo[avail] = ans
        return ans

    return solve_sub((1 << cm) - 1)


def exact_mwis_branch_and_bound(sub_verts: list[int], adj: list[set[int]], weights: list[int]) -> int:
    """Exact arbitrary-precision Python-int MWIS evaluator on an induced subgraph.

    Uses exact min-fill variable elimination whenever a component's elimination width is <= 14
    (covering all bounded-treewidth W_tw in {8, 10} subgraphs up to nv <= 90 in milliseconds),
    falling back to dynamic-component branch-and-bound for higher-width subgraphs.
    """
    k = len(sub_verts)
    if k == 0:
        return 0
    pos = {v: i for i, v in enumerate(sub_verts)}
    # Keep only positively weighted vertices
    keep = [i for i in range(k) if weights[i] > 0]
    if not keep:
        return 0
    keep_idx = {old: new for new, old in enumerate(keep)}
    m = len(keep)
    w_loc = [int(weights[old]) for old in keep]
    adj_mask = [0] * m
    for new_i, old_i in enumerate(keep):
        v_orig = sub_verts[old_i]
        mask = 0
        for nb in adj[v_orig]:
            if nb in pos and pos[nb] in keep_idx:
                mask |= 1 << keep_idx[pos[nb]]
        adj_mask[new_i] = mask

    # Connected components decomposition
    best_total = 0
    visited = 0
    for start in range(m):
        if (visited >> start) & 1:
            continue
        comp = []
        stack = [start]
        visited |= 1 << start
        while stack:
            u = stack.pop()
            comp.append(u)
            nbrs = adj_mask[u] & ~visited
            while nbrs:
                lsb = nbrs & -nbrs
                nxt = lsb.bit_length() - 1
                visited |= lsb
                stack.append(nxt)
                nbrs ^= lsb
        cm = len(comp)
        if cm == 1:
            best_total += w_loc[comp[0]]
            continue
        cw = [w_loc[u] for u in comp]
        c_pos = {u: idx for idx, u in enumerate(comp)}
        c_adj = [0] * cm
        for idx, u in enumerate(comp):
            am = 0
            nbrs = adj_mask[u]
            while nbrs:
                lsb = nbrs & -nbrs
                v = lsb.bit_length() - 1
                if v in c_pos:
                    am |= 1 << c_pos[v]
                nbrs ^= lsb
            c_adj[idx] = am

        order, ew = _min_fill_order(cm, c_adj)
        if ew <= 14:
            best_total += _exact_mwis_ve_component(cm, cw, c_adj, order)
        else:
            best_total += _exact_mwis_bnb_component(cm, cw, c_adj)
    return best_total


def verify_mis_dual_certificate(n: int, adj: list[set[int]], cert: dict, *, verify_tw_exact: bool = True) -> int:
    """Independently replay an exact integer MIS dual certificate in arbitrary-precision Python int.

    Verifies:
      - Every clique is a genuine clique in `adj` with non-negative integer multiplier `y`.
      - Every odd cycle is a genuine simple odd cycle in `adj` with non-negative integer multiplier `y`.
      - Every bounded-treewidth subgraph multiplier vector `mu` is non-negative integer and its claimed
        `val_int` equals (or upper-bounds) the exact induced MWIS under weights `mu`.
      - Every vertex `v` satisfies `cov[v] + deficit[v] >= D` with `deficit[v] >= 0`.
      - `cert_num == sum(y_C) + sum(y_O * (|O|-1)//2) + sum(val_tw) + sum(deficit)` and `cert_int == cert_num // D`.
    Returns the verified integer upper bound `cert_int`.
    """
    D = int(cert["D"])
    if D <= 0:
        raise ValueError(f"Invalid certificate scale D={D}")
    if int(cert["n"]) != n:
        raise ValueError(f"Certificate n={cert['n']} != graph n={n}")

    cov = [0] * n
    total_num = 0

    for item in cert.get("cliques", []):
        vs = [int(v) for v in item["verts"]]
        y = int(item["y"])
        if y < 0:
            raise ValueError(f"Negative clique multiplier y={y}")
        if y == 0:
            continue
        verify_clique_certificate(vs, adj)
        for v in vs:
            cov[v] += y
        total_num += y

    for item in cert.get("odd_cycles", []):
        vs = [int(v) for v in item["verts"]]
        y = int(item["y"])
        if y < 0:
            raise ValueError(f"Negative odd-cycle multiplier y={y}")
        if y == 0:
            continue
        verify_odd_cycle_certificate(vs, adj)
        for v in vs:
            cov[v] += y
        total_num += y * ((len(vs) - 1) // 2)

    for item in cert.get("tw_subgraphs", []):
        verts = [int(v) for v in item["verts"]]
        mu = [int(m) for m in item["mu"]]
        val_int = int(item["val_int"])
        if len(verts) != len(mu) or len(set(verts)) != len(verts):
            raise ValueError("Malformed tw_subgraph certificate entry")
        for v, mv in zip(verts, mu):
            if v < 0 or v >= n or mv < 0:
                raise ValueError(f"Invalid tw_subgraph vertex/weight ({v}, {mv})")
            cov[v] += mv
        if verify_tw_exact:
            exact_val = exact_mwis_branch_and_bound(verts, adj, mu)
            if val_int < exact_val:
                raise ValueError(
                    f"Invalid tw_subgraph MWIS bound: claimed {val_int} < exact {exact_val}"
                )
        total_num += val_int

    deficits = [int(d) for d in cert.get("deficits", [])]
    if len(deficits) != n:
        raise ValueError(f"Certificate deficits length {len(deficits)} != n={n}")
    for v, dv in enumerate(deficits):
        if dv < 0:
            raise ValueError(f"Negative deficit {dv} at vertex {v}")
        if cov[v] + dv < D:
            raise ValueError(f"Dual feasibility violated at vertex {v}: cov={cov[v]} + deficit={dv} < D={D}")
        total_num += dv

    if int(cert["cert_num"]) != total_num:
        raise ValueError(f"Certificate cert_num mismatch: claimed {cert['cert_num']} != replayed {total_num}")
    cert_int = total_num // D
    if int(cert["cert_int"]) != cert_int:
        raise ValueError(f"Certificate cert_int mismatch: claimed {cert['cert_int']} != replayed {cert_int}")
    return cert_int


_get_lib = load_twdp_lib

def load_mis_qs(path):
    with lzma.open(path, "rt", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]
    n = int(lines[0].split()[0])
    eu, ev = [], []
    adj = [set() for _ in range(n)]
    for l in lines[1:]:
        p = l.split()
        if len(p) < 3:
            continue
        i, j = int(p[0]) - 1, int(p[1]) - 1
        v = float(p[2])
        if i != j and v > 0:
            u, w = (i, j) if i < j else (j, i)
            if w not in adj[u]:
                adj[u].add(w)
                adj[w].add(u)
                eu.append(u)
                ev.append(w)
    return n, np.array(eu, dtype=np.int32), np.array(ev, dtype=np.int32), adj

def _certify_dual_snapshot(n, adj, cliques, odd_cycles, tw_meta, ctx, rd_best, n_clq_b, n_odd_b, n_tw_b, D=100000, lib=None):
    cov = np.zeros(n, dtype=np.int64)
    cert_num = 0

    for idx_c in range(n_clq_b):
        ridx, vs = cliques[idx_c]
        y = int(round(max(0.0, float(rd_best[ridx])) * D))
        if y <= 0:
            continue
        verify_clique_certificate(vs, adj)
        for v in vs:
            cov[v] += y
        cert_num += y

    for idx_o in range(n_odd_b):
        ridx, vs = odd_cycles[idx_o]
        y = int(round(max(0.0, float(rd_best[ridx])) * D))
        if y <= 0:
            continue
        verify_odd_cycle_certificate(vs, adj)
        for v in vs:
            cov[v] += y
        cert_num += y * ((len(vs) - 1) // 2)

    tw_act = 0
    for idx_t in range(n_tw_b):
        tm = tw_meta[idx_t]
        nv = tm["nv"]
        gv = tm["gv"]
        imu = np.array([int(round(max(0.0, float(rd_best[r])) * D)) for r in tm["coup_rows"]], dtype=np.int64)
        if np.sum(imu) == 0:
            continue
        tw_act += 1
        lx = np.empty(nv, dtype=np.int32)
        active_lib = lib if lib is not None else load_twdp_lib()
        val_i = int(active_lib.solve_tw_subgraph_int64(ctx, tm["hid"], imu.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), lx.ctypes.data_as(ctypes.POINTER(ctypes.c_int))))
        for lv in range(nv):
            cov[int(gv[lv])] += int(imu[lv])
        cert_num += val_i

    deficit = np.maximum(0, D - cov)
    cert_num += int(np.sum(deficit))
    return cert_num, tw_act


def solve_mis_master(
    path,
    W_tw=10,
    num_tw_subs=4,
    tw_max_verts=90,
    clique_rounds=35,
    odd_rounds=12,
    cg_iters=200,
    time_budget=35.0,
    lib_path=None,
    *,
    return_certificate: bool = True,
):
    lib = load_twdp_lib(lib_path)
    t0 = time.time()
    n, eu, ev, adj = load_mis_qs(path)
    ctx = lib.graph_create(n, len(eu), eu.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), ev.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))

    try:
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.changeObjectiveSense(highspy.ObjSense.kMaximize)

        for _ in range(n):
            h.addCol(1.0, 0.0, 1.0, 0, np.array([], dtype=np.int32), np.array([], dtype=np.float64))

        cliques = []
        clique_set = set()
        odd_cycles = []
        odd_set = set()

        max_buf = 300000
        out_v = np.empty(max_buf, dtype=np.int32)
        out_off = np.empty(3005, dtype=np.int32)

        def add_cliques_for(x_vec, max_c, seed, tol=1e-3):
            cnt = lib.find_violated_cliques(
                ctx, x_vec.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                tol, max_c, seed,
                out_v.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), max_buf,
                out_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            )
            added = 0
            for k in range(cnt):
                vs = tuple(int(v) for v in out_v[out_off[k] : out_off[k + 1]])
                if vs in clique_set:
                    continue
                clique_set.add(vs)
                ridx = h.getNumRow()
                idx = np.array(vs, dtype=np.int32)
                val = np.ones(len(vs), dtype=np.float64)
                h.addRow(-highspy.kHighsInf, 1.0, len(vs), idx, val)
                cliques.append((ridx, vs))
                added += 1
            return added

        def add_odd_cycles_for(x_vec, max_c, tol=2e-3):
            cnt = lib.find_violated_odd_cycles(
                ctx, x_vec.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                tol, max_c,
                out_v.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), max_buf,
                out_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            )
            added = 0
            for k in range(cnt):
                vs = tuple(int(v) for v in out_v[out_off[k] : out_off[k + 1]])
                key = tuple(sorted(vs))
                if key in odd_set:
                    continue
                odd_set.add(key)
                rhs = float((len(vs) - 1) // 2)
                ridx = h.getNumRow()
                idx = np.array(vs, dtype=np.int32)
                val = np.ones(len(vs), dtype=np.float64)
                h.addRow(-highspy.kHighsInf, rhs, len(vs), idx, val)
                odd_cycles.append((ridx, vs))
                added += 1
            return added

        x_init = np.ones(n, dtype=np.float64)
        add_cliques_for(x_init, max_c=min(500, n), seed=1, tol=0.0)

        # Phase 1A: Clique cutting planes
        clique_ub = float(n)
        for rd in range(clique_rounds):
            if time.time() - t0 > time_budget * 0.45:
                break
            h.run()
            sol = h.getSolution()
            x = np.array(sol.col_value[:n], dtype=np.float64)
            clique_ub = h.getInfo().objective_function_value
            added = add_cliques_for(x, max_c=300, seed=100 + rd, tol=1e-3)
            if added == 0:
                added = add_cliques_for(x, max_c=400, seed=500 + rd, tol=3e-4)
                if added == 0:
                    break

        h.run()
        clique_ub = h.getInfo().objective_function_value

        # Phase 1B: Odd-Cycle + Clique interleaved separation
        odd_ub = clique_ub
        for rd in range(odd_rounds):
            if time.time() - t0 > time_budget * 0.60:
                break
            sol = h.getSolution()
            x = np.array(sol.col_value[:n], dtype=np.float64)
            a1 = add_odd_cycles_for(x, max_c=150, tol=2e-3)
            a2 = add_cliques_for(x, max_c=150, seed=900 + rd, tol=1e-3)
            if a1 + a2 == 0:
                break
            h.run()
            odd_ub = h.getInfo().objective_function_value

        def get_pos_duals():
            sol = h.getSolution()
            rd = np.array(sol.row_dual, dtype=np.float64)
            clq_d = [rd[r] for r, _ in cliques]
            sgn = -1.0 if (clq_d and np.mean(clq_d) < -1e-6) else 1.0
            return sgn * rd

        h.run()
        best_lag_ub = h.getInfo().objective_function_value
        best_dual_snapshot = (get_pos_duals().copy(), len(cliques), len(odd_cycles), 0)

        # Phase 2: Sequential Targeted Bounded-Treewidth Exact DP Column Generation
        tw_meta = []
        cg_conv = True

        if num_tw_subs > 0 and (time.time() - t0) < time_budget * 0.90:
            for sub_idx in range(num_tw_subs):
                if time.time() - t0 > time_budget * 0.85:
                    break
                sol = h.getSolution()
                x = np.array(sol.col_value[:n], dtype=np.float64)
                active_cnt = int(np.sum(x > 1e-3))
                if active_cnt < 5:
                    break

                nv_c = ctypes.c_int(0)
                ne_c = ctypes.c_int(0)
                hid = lib.add_targeted_tw_subgraph(
                    ctx, x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    W_tw, min(tw_max_verts, active_cnt), 2000 + sub_idx * 97,
                    ctypes.byref(nv_c), ctypes.byref(ne_c),
                )
                if hid < 0:
                    raise RuntimeError(f"add_targeted_tw_subgraph failed (hid={hid})")
                nv = nv_c.value
                gv = np.empty(nv, dtype=np.int32)
                lib.get_subgraph_verts(ctx, hid, gv.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))

                coup_rows = []
                for lv in range(nv):
                    ridx = h.getNumRow()
                    h.addRow(-highspy.kHighsInf, 0.0, 1, np.array([int(gv[lv])], dtype=np.int32), np.array([1.0], dtype=np.float64))
                    coup_rows.append(ridx)
                conv_row = h.getNumRow()
                h.addRow(1.0, 1.0, 0, np.array([], dtype=np.int32), np.array([], dtype=np.float64))

                seen_cols = set()
                h.addCol(0.0, 0.0, 1.0, 1, np.array([conv_row], dtype=np.int32), np.array([1.0], dtype=np.float64))
                rng_s = np.random.default_rng(777 + sub_idx)
                lx = np.empty(nv, dtype=np.int32)
                for si in range(8):
                    if si == 0:
                        w_init = x[gv].astype(np.float64)
                    elif si == 1:
                        w_init = np.ones(nv, dtype=np.float64)
                    else:
                        w_init = (x[gv] + 0.05) * rng_s.uniform(0.2, 2.0, size=nv)
                    lib.solve_tw_subgraph_double(ctx, hid, w_init.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), lx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
                    ones = tuple(int(lv) for lv in np.where(lx == 1)[0])
                    if ones and ones not in seen_cols:
                        seen_cols.add(ones)
                        r_ids = np.array([coup_rows[lv] for lv in ones] + [conv_row], dtype=np.int32)
                        r_vals = np.array([-1.0] * len(ones) + [1.0], dtype=np.float64)
                        h.addCol(0.0, 0.0, 1.0, len(r_ids), r_ids, r_vals)

                tw_meta.append({"hid": hid, "nv": nv, "ne": ne_c.value, "gv": gv, "coup_rows": coup_rows, "conv_row": conv_row, "seen_cols": seen_cols})

                smooth_rd = None
                sub_conv = False
                for _it in range(cg_iters):
                    if time.time() - t0 > time_budget:
                        break
                    h.run()
                    rmp_obj = h.getInfo().objective_function_value
                    rd = get_pos_duals()
                    excess = 0.0
                    added_cols = 0
                    for tm in tw_meta:
                        nv_k = tm["nv"]
                        mu_raw = np.maximum(0.0, rd[tm["coup_rows"]])
                        eta_raw = float(rd[tm["conv_row"]])
                        lx_k = np.empty(nv_k, dtype=np.int32)
                        val_raw = lib.solve_tw_subgraph_double(ctx, tm["hid"], mu_raw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), lx_k.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
                        excess += max(0.0, val_raw - eta_raw)
                        if val_raw > eta_raw + 1e-4:
                            ones = tuple(int(lv) for lv in np.where(lx_k == 1)[0])
                            if ones not in tm["seen_cols"]:
                                tm["seen_cols"].add(ones)
                                r_ids = np.array([tm["coup_rows"][lv] for lv in ones] + [tm["conv_row"]], dtype=np.int32)
                                r_vals = np.array([-1.0] * len(ones) + [1.0], dtype=np.float64)
                                h.addCol(0.0, 0.0, 1.0, len(r_ids), r_ids, r_vals)
                                added_cols += 1
                        if smooth_rd is not None and len(smooth_rd) == len(rd):
                            mu_sm = 0.5 * mu_raw + 0.5 * np.maximum(0.0, smooth_rd[tm["coup_rows"]])
                            lib.solve_tw_subgraph_double(ctx, tm["hid"], mu_sm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), lx_k.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
                            ones_sm = tuple(int(lv) for lv in np.where(lx_k == 1)[0])
                            if ones_sm and ones_sm not in tm["seen_cols"]:
                                rc_raw = sum(float(mu_raw[lv]) for lv in ones_sm) - eta_raw
                                if rc_raw > 1e-4:
                                    tm["seen_cols"].add(ones_sm)
                                    r_ids = np.array([tm["coup_rows"][lv] for lv in ones_sm] + [tm["conv_row"]], dtype=np.int32)
                                    r_vals = np.array([-1.0] * len(ones_sm) + [1.0], dtype=np.float64)
                                    h.addCol(0.0, 0.0, 1.0, len(r_ids), r_ids, r_vals)
                                    added_cols += 1

                    lag_ub = rmp_obj + excess
                    if lag_ub < best_lag_ub - 1e-6:
                        best_lag_ub = lag_ub
                        best_dual_snapshot = (rd.copy(), len(cliques), len(odd_cycles), len(tw_meta))
                        smooth_rd = rd.copy()
                    elif smooth_rd is None:
                        smooth_rd = rd.copy()

                    if added_cols == 0 or (lag_ub - rmp_obj) < 1e-3:
                        sub_conv = True
                        break
                if not sub_conv:
                    cg_conv = False
                    break

        # Independent exact integer dual certification + replayable certificate construction
        rd_best, n_clq_b, n_odd_b, n_tw_b = best_dual_snapshot
        D = 100000
        cov = np.zeros(n, dtype=np.int64)
        cert_num = 0
        cert_cliques = []
        cert_odd_cycles = []
        cert_tw_subgraphs = []

        for idx_c in range(n_clq_b):
            ridx, vs = cliques[idx_c]
            y = int(round(max(0.0, float(rd_best[ridx])) * D))
            if y <= 0:
                continue
            verify_clique_certificate(vs, adj)
            for v in vs:
                cov[v] += y
            cert_num += y
            cert_cliques.append({"verts": list(vs), "y": y})

        for idx_o in range(n_odd_b):
            ridx, vs = odd_cycles[idx_o]
            y = int(round(max(0.0, float(rd_best[ridx])) * D))
            if y <= 0:
                continue
            verify_odd_cycle_certificate(vs, adj)
            for v in vs:
                cov[v] += y
            cert_num += y * ((len(vs) - 1) // 2)
            cert_odd_cycles.append({"verts": list(vs), "y": y})

        tw_act = 0
        for idx_t in range(n_tw_b):
            tm = tw_meta[idx_t]
            nv = tm["nv"]
            gv = tm["gv"]
            imu = np.array([int(round(max(0.0, float(rd_best[r])) * D)) for r in tm["coup_rows"]], dtype=np.int64)
            if np.sum(imu) == 0:
                continue
            tw_act += 1
            lx = np.empty(nv, dtype=np.int32)
            val_i = int(lib.solve_tw_subgraph_int64(ctx, tm["hid"], imu.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), lx.ctypes.data_as(ctypes.POINTER(ctypes.c_int))))
            for lv in range(nv):
                cov[int(gv[lv])] += int(imu[lv])
            cert_num += val_i
            cert_tw_subgraphs.append({
                "verts": [int(gv[lv]) for lv in range(nv)],
                "mu": [int(imu[lv]) for lv in range(nv)],
                "val_int": val_i,
            })

        deficit = np.maximum(0, D - cov)
        cert_num += int(np.sum(deficit))
        cert_frac = cert_num / float(D)
        cert_int = cert_num // D

        certificate = {
            "instance": os.path.basename(path).replace(".qs.xz", ""),
            "n": n,
            "E": int(len(eu)),
            "D": D,
            "W_tw": W_tw,
            "cliques": cert_cliques,
            "odd_cycles": cert_odd_cycles,
            "tw_subgraphs": cert_tw_subgraphs,
            "deficits": [int(d) for d in deficit],
            "cert_num": int(cert_num),
            "cert_int": int(cert_int),
            "cert_frac": cert_frac,
        }
        # Independently replay the entire integer dual certificate (including exact integer VE on TW subgraphs)
        verify_mis_dual_certificate(n, adj, certificate, verify_tw_exact=True)
    finally:
        lib.graph_destroy(ctx)
    total_ms = (time.time() - t0) * 1000.0
    out = {
        "n": n,
        "E": int(len(eu)),
        "n_clq": len(cliques),
        "n_odd": len(odd_cycles),
        "n_tw": len(tw_meta),
        "tw_act": tw_act,
        "clq_ub": clique_ub,
        "odd_ub": odd_ub,
        "best_lag": best_lag_ub,
        "cert_frac": cert_frac,
        "cert_int": cert_int,
        "cg_conv": cg_conv,
        "total_ms": total_ms,
    }
    if return_certificate:
        out["certificate"] = certificate
    return out

DEFAULT_HARD_CLOSED_6 = [
    ("sloane_1dc_64", 10, 10, 4, 64, 15.0),
    ("C125-9", 34, 10, 6, 80, 25.0),
    ("keller4", 11, 10, 4, 80, 25.0),
    ("brock200-2", 12, 10, 4, 80, 25.0),
    ("frb45-21-3", 45, 10, 3, 80, 25.0),
    ("socfb-haverford76", 282, 10, 4, 90, 30.0),
]

DEFAULT_OPEN_11 = [
    ("frb53-24-1", 52, 53, 10, 3, 90, 40.0),
    ("frb59-26-2", 58, 59, 10, 3, 90, 40.0),
    ("frb100-40", 94, 100, 8, 2, 80, 45.0),
    ("keller6", 59, None, 8, 2, 80, 45.0),
    ("C4000-5", 18, None, 8, 0, 80, 45.0),
    ("sorrell7", 198, None, 10, 4, 90, 35.0),
    ("socfb-trinity100", 499, None, 10, 3, 90, 40.0),
    ("hamming10-4", 40, None, 10, 4, 90, 40.0),
    ("C500-9", 57, None, 10, 5, 90, 35.0),
    ("R_500_005_1", 91, None, 10, 5, 90, 35.0),
    ("R_1000_005_1", 117, None, 10, 4, 90, 35.0),
]


def load_mis_gurobi_baselines(qoblib_dir: str) -> dict[str, tuple[int | None, float | None]]:
    out: dict[str, tuple[int | None, float | None]] = {}
    for sub in ("20250715_MIP_Schicker", "20250715_Gurobi_Schicker"):
        for p in glob.glob(os.path.join(qoblib_dir, "07-independentset", "submissions", sub, "*", "*_summary.csv")):
            with open(p, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    prob = row["Problem"].strip()
                    ub = int(round(float(row["Optimality Bound"]))) if row.get("Optimality Bound") else None
                    rt = float(row["Total Runtime"]) if row.get("Total Runtime") else None
                    out[prob] = (ub, rt)
        if out:
            break
    return out


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        pending = Path(staging) / path.name
        pending.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(path)


def main():
    ap = argparse.ArgumentParser(description="Run Certified Master LP on QOBLIB 07-independentset instances.")
    ap.add_argument("--qoblib-dir", default=os.environ.get("QOBLIB_DIR"), required=not bool(os.environ.get("QOBLIB_DIR")), help="Path to local QOBLIB checkout")
    ap.add_argument("--lib-path", default=os.environ.get("TWDP_LIB", str(REPO_ROOT / "build" / "libtwdp.so")), help="Path to compiled build/libtwdp.so")
    ap.add_argument("--out-json", help="Output JSON summary path (defaults to build/)")
    ap.add_argument("--cert-dir", default=None, help="Optional directory to write replayable integer dual certificate JSON files")
    ap.add_argument("--instances", nargs="+", choices=[r[0] for r in DEFAULT_HARD_CLOSED_6 + DEFAULT_OPEN_11],
                    help="Optional subset of instance names (without .qs.xz) to run")
    args = ap.parse_args()
    if args.out_json is None:
        name = "mis_subset_certified_lp.json" if args.instances else "mis_open11_certified_lp.json"
        args.out_json = REPO_ROOT / "build" / name

    qs_root = os.path.join(args.qoblib_dir, "07-independentset", "models", "binary_unconstrained", "qs_files")
    if os.path.isdir(qs_root):
        file_map = {os.path.basename(p): p for p in glob.glob(os.path.join(qs_root, "*.qs.xz"))}
    else:
        file_map = {
            os.path.basename(p): p
            for p in glob.glob(os.path.join(args.qoblib_dir, "07-independentset", "**", "*.qs.xz"), recursive=True)
        }
    gur = load_mis_gurobi_baselines(args.qoblib_dir)
    filter_set = set(args.instances) if args.instances else None

    print("=== Certified Master LP: Cliques (Ch.50) + Odd Cycles (Ch.25) + Stabilized TW-DP CG (Ch.38) ===")
    hard_closed_rows = []
    open_11_rows = []

    for inst, opt, W, ntw, mv, tb in DEFAULT_HARD_CLOSED_6:
        if filter_set is not None and inst not in filter_set:
            continue
        r = solve_mis_master(file_map[f"{inst}.qs.xz"], W_tw=W, num_tw_subs=ntw, tw_max_verts=mv, time_budget=tb, lib_path=args.lib_path)
        g_ub, g_s = gur.get(inst, (opt, None))
        row = {
            "instance": inst,
            "n": r["n"],
            "opt": opt,
            "fortet_lp": r["n"] / 2.0,
            "gur_ub": g_ub,
            "gur_s": g_s,
            "phase1_clq": round(r["clq_ub"], 2),
            "phase1_odd": round(r["odd_ub"], 2),
            "phase2_twdp": round(r["best_lag"], 2),
            "cert_int64": r["cert_int"],
            "sec": round(r["total_ms"] / 1000.0, 2),
        }
        hard_closed_rows.append(row)
        if args.cert_dir:
            _write_json(Path(args.cert_dir) / f"{inst}_dual_cert.json", r["certificate"])
        print(f"  {inst:22s} (opt={opt:3d}) | n={r['n']:4d} | Clq={r['clq_ub']:7.2f} -> +Odd={r['odd_ub']:7.2f} -> +TWDP={r['best_lag']:7.2f} | CERT={r['cert_int']:4d} | {r['total_ms']/1000:.2f}s")

    for inst, bkv, lit_alpha, W, ntw, mv, tb in DEFAULT_OPEN_11:
        if filter_set is not None and inst not in filter_set:
            continue
        r = solve_mis_master(file_map[f"{inst}.qs.xz"], W_tw=W, num_tw_subs=ntw, tw_max_verts=mv, time_budget=tb, lib_path=args.lib_path)
        g_ub, g_s = gur.get(inst, (None, None))
        row = {
            "instance": inst,
            "n": r["n"],
            "bkv": bkv,
            "lit_alpha": lit_alpha,
            "fortet_lp": r["n"] / 2.0,
            "gur_ub": g_ub,
            "gur_s": g_s,
            "phase1_clq": round(r["clq_ub"], 2),
            "phase1_odd": round(r["odd_ub"], 2),
            "phase2_twdp": round(r["best_lag"], 2),
            "cert_int64": r["cert_int"],
            "sec": round(r["total_ms"] / 1000.0, 2),
        }
        open_11_rows.append(row)
        if args.cert_dir:
            _write_json(Path(args.cert_dir) / f"{inst}_dual_cert.json", r["certificate"])
        print(f"  {inst:22s} (OPEN bkv={bkv:3d}) | n={r['n']:4d} | Clq={r['clq_ub']:7.2f} -> +Odd={r['odd_ub']:7.2f} -> +TWDP={r['best_lag']:7.2f} | CERT={r['cert_int']:4d} | {r['total_ms']/1000:.2f}s")

    payload = {
        "method": "Two-phase Certified Master LP (maximal cliques + odd cycles + bounded-treewidth W in {8, 10} DP pricing oracle, scaled int64 certification D=100000)",
        "hardware_note": "Archived 2-hour Gurobi 12.0.1 bounds from QOBLIB 07-independentset/submissions/20250715_MIP_Schicker (run on separate ZIB Xeon Gold 6338 hardware).",
        "hard_closed_6": hard_closed_rows,
        "open_11": open_11_rows,
    }
    if args.out_json:
        _write_json(Path(args.out_json), payload)
        print(f"Saved certified MIS LP summary to {args.out_json}")


if __name__ == "__main__":
    main()
