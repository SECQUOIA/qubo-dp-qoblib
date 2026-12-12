import ctypes, glob, lzma, os, time
import numpy as np
import highspy

SCRATCH = "/home/bernalde/.gemini/antigravity/brain/d0e3815c-3791-4c5f-8bb4-654ab12b2349/scratch"
QOBLIB = "/home/bernalde/repos/QOBLIB"
LIB = None


def _get_lib(lib_path=None):
    global LIB
    if LIB is not None and lib_path is None:
        return LIB
    path = lib_path or os.path.join(SCRATCH, "libtwdp.so")
    lib = ctypes.CDLL(path)
    lib.graph_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    lib.graph_create.restype = ctypes.c_void_p
    lib.graph_destroy.argtypes = [ctypes.c_void_p]
    lib.find_violated_cliques.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int)
    ]
    lib.find_violated_cliques.restype = ctypes.c_int
    lib.find_violated_odd_cycles.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int)
    ]
    lib.find_violated_odd_cycles.restype = ctypes.c_int
    lib.add_targeted_tw_subgraph.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)
    ]
    lib.add_targeted_tw_subgraph.restype = ctypes.c_int
    lib.get_subgraph_verts.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.solve_tw_subgraph_double.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
    lib.solve_tw_subgraph_double.restype = ctypes.c_double
    lib.solve_tw_subgraph_int64.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int)]
    lib.solve_tw_subgraph_int64.restype = ctypes.c_int64
    if lib_path is None:
        LIB = lib
    return lib

def load_mis_qs(path):
    with lzma.open(path, "rt") as f:
        lines = [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]
    n = int(lines[0].split()[0])
    eu, ev = [], []
    adj = [set() for _ in range(n)]
    for l in lines[1:]:
        p = l.split()
        if len(p) < 3: continue
        i, j = int(p[0]) - 1, int(p[1]) - 1
        v = float(p[2])
        if i != j and v > 0:
            u, w = (i, j) if i < j else (j, i)
            if w not in adj[u]:
                adj[u].add(w); adj[w].add(u)
                eu.append(u); ev.append(w)
    return n, np.array(eu, dtype=np.int32), np.array(ev, dtype=np.int32), adj

def verify_clique_certificate(vs, adj):
    """Always-on verification (independent of python -O) that `vs` is a clique in `adj`."""
    for a in range(len(vs)):
        va = vs[a]
        for b in range(a + 1, len(vs)):
            if vs[b] not in adj[va]:
                raise ValueError(f"Invalid clique certificate: missing edge ({va}, {vs[b]})")


def verify_odd_cycle_certificate(vs, adj):
    """Always-on verification (independent of python -O) that `vs` is a simple odd cycle in `adj`."""
    if len(vs) < 3 or (len(vs) % 2 != 1) or len(set(vs)) != len(vs):
        raise ValueError(f"Invalid odd-cycle certificate structure: {vs}")
    for k in range(len(vs)):
        u = vs[k]
        v = vs[(k + 1) % len(vs)]
        if v not in adj[u]:
            raise ValueError(f"Invalid odd-cycle certificate: missing edge ({u}, {v})")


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
        active_lib = lib if lib is not None else _get_lib()
        val_i = int(active_lib.solve_tw_subgraph_int64(ctx, tm["hid"], imu.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), lx.ctypes.data_as(ctypes.POINTER(ctypes.c_int))))
        for lv in range(nv):
            cov[int(gv[lv])] += int(imu[lv])
        cert_num += val_i

    deficit = np.maximum(0, D - cov)
    cert_num += int(np.sum(deficit))
    return cert_num, tw_act


def solve_mis_master(path, W_tw=10, num_tw_subs=4, tw_max_verts=90, clique_rounds=35, odd_rounds=12, cg_iters=200, time_budget=35.0, lib_path=None):
    lib = _get_lib(lib_path)
    t0 = time.time()
    n, eu, ev, adj = load_mis_qs(path)
    ctx = lib.graph_create(n, len(eu), eu.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), ev.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)

    for i in range(n):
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
            out_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        )
        added = 0
        for k in range(cnt):
            vs = tuple(int(v) for v in out_v[out_off[k]:out_off[k+1]])
            if vs in clique_set: continue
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
            out_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        )
        added = 0
        for k in range(cnt):
            vs = tuple(int(v) for v in out_v[out_off[k]:out_off[k+1]])
            key = tuple(sorted(vs))
            if key in odd_set: continue
            odd_set.add(key)
            rhs = float((len(vs) - 1) // 2)
            ridx = h.getNumRow()
            idx = np.array(vs, dtype=np.int32)
            val = np.ones(len(vs), dtype=np.float64)
            h.addRow(-highspy.kHighsInf, rhs, len(vs), idx, val)
            odd_cycles.append((ridx, vs))
            added += 1
        return added

    # Seed with diverse initial cliques (x = 1.0, plus several randomized passes)
    x_init = np.ones(n, dtype=np.float64)
    add_cliques_for(x_init, max_c=min(500, n), seed=1, tol=0.0)

    # Phase 1A: Clique cutting planes
    clique_ub = float(n)
    for rd in range(clique_rounds):
        if time.time() - t0 > time_budget * 0.45: break
        h.run()
        sol = h.getSolution()
        x = np.array(sol.col_value[:n], dtype=np.float64)
        clique_ub = h.getInfo().objective_function_value
        added = add_cliques_for(x, max_c=300, seed=100 + rd, tol=1e-3)
        if added == 0:
            added = add_cliques_for(x, max_c=400, seed=500 + rd, tol=3e-4)
            if added == 0: break

    h.run()
    clique_ub = h.getInfo().objective_function_value
    t_clq = (time.time() - t0) * 1000.0

    # Phase 1B: Odd-Cycle (Ch. 25) + Clique interleaved separation
    odd_ub = clique_ub
    for rd in range(odd_rounds):
        if time.time() - t0 > time_budget * 0.60: break
        sol = h.getSolution()
        x = np.array(sol.col_value[:n], dtype=np.float64)
        a1 = add_odd_cycles_for(x, max_c=150, tol=2e-3)
        a2 = add_cliques_for(x, max_c=150, seed=900 + rd, tol=1e-3)
        if a1 + a2 == 0: break
        h.run()
        odd_ub = h.getInfo().objective_function_value
    t_odd = (time.time() - t0) * 1000.0

    # Helper: extract properly signed nonnegative row duals from current LP solve
    def get_pos_duals():
        sol = h.getSolution()
        rd = np.array(sol.row_dual, dtype=np.float64)
        clq_d = [rd[r] for r, _ in cliques]
        sgn = -1.0 if (clq_d and np.mean(clq_d) < -1e-6) else 1.0
        return sgn * rd

    # Save best valid duals from Phase 1 (guaranteed valid upper bound = odd_ub!)
    h.run()
    best_lag_ub = h.getInfo().objective_function_value
    best_dual_snapshot = (get_pos_duals().copy(), len(cliques), len(odd_cycles), 0)

    # Phase 2: Sequential Targeted Bounded-Treewidth Exact DP Column Generation (Ch. 38 Pricing Oracle)
    # Add subgraphs ONE AT A TIME (or in small batches) and converge CG with Wentges dual smoothing!
    tw_meta = []
    tw_rmp_ub = odd_ub
    cg_conv = True

    if num_tw_subs > 0 and (time.time() - t0) < time_budget * 0.90:
        for sub_idx in range(num_tw_subs):
            if time.time() - t0 > time_budget * 0.85: break
            sol = h.getSolution()
            x = np.array(sol.col_value[:n], dtype=np.float64)
            active_cnt = int(np.sum(x > 1e-3))
            if active_cnt < 5: break

            nv_c = ctypes.c_int(0); ne_c = ctypes.c_int(0)
            hid = lib.add_targeted_tw_subgraph(
                ctx, x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                W_tw, min(tw_max_verts, active_cnt), 2000 + sub_idx * 97,
                ctypes.byref(nv_c), ctypes.byref(ne_c)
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
            # Seed with empty set + 8 diverse DP columns (warm-starts CG dramatically!)
            h.addCol(0.0, 0.0, 1.0, 1, np.array([conv_row], dtype=np.int32), np.array([1.0], dtype=np.float64))
            rng_s = np.random.default_rng(777 + sub_idx)
            lx = np.empty(nv, dtype=np.int32)
            for si in range(8):
                if si == 0: w_init = x[gv].astype(np.float64)
                elif si == 1: w_init = np.ones(nv, dtype=np.float64)
                else: w_init = (x[gv] + 0.05) * rng_s.uniform(0.2, 2.0, size=nv)
                lib.solve_tw_subgraph_double(ctx, hid, w_init.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), lx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
                ones = tuple(int(lv) for lv in np.where(lx == 1)[0])
                if ones and ones not in seen_cols:
                    seen_cols.add(ones)
                    r_ids = np.array([coup_rows[lv] for lv in ones] + [conv_row], dtype=np.int32)
                    r_vals = np.array([-1.0] * len(ones) + [1.0], dtype=np.float64)
                    h.addCol(0.0, 0.0, 1.0, len(r_ids), r_ids, r_vals)

            tw_meta.append({"hid": hid, "nv": nv, "ne": ne_c.value, "gv": gv, "coup_rows": coup_rows, "conv_row": conv_row, "seen_cols": seen_cols})

            # Converge CG on current tw_meta with dual smoothing & exact Lagrangian UB tracking!
            smooth_rd = None
            sub_conv = False
            for it in range(cg_iters):
                if time.time() - t0 > time_budget: break
                h.run()
                rmp_obj = h.getInfo().objective_function_value
                rd = get_pos_duals()
                # Evaluate TRUE Lagrangian dual bound at raw LP duals `rd`!
                # L(rd) = sum_C y_C + sum_O y_O*(|O|-1)/2 + sum_k alpha_{mu_k}(H_k) + sum_i max(0, 1 - cov_i)
                # Note: by LP dual feasibility of x_i, sum_C y_C + sum_O y_O + sum_k mu_k >= 1,
                # so L(rd) = rmp_obj + sum_k (alpha_{mu_k}(H_k) - eta_k) (up to tiny LP tol)!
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

                    # Wentges stabilized pricing column (mix with smooth_rd) for faster convergence!
                    if smooth_rd is not None and len(smooth_rd) == len(rd):
                        mu_sm = 0.5 * mu_raw + 0.5 * np.maximum(0.0, smooth_rd[tm["coup_rows"]])
                        val_sm = lib.solve_tw_subgraph_double(ctx, tm["hid"], mu_sm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), lx_k.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
                        # Check reduced cost wrt mu_raw!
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
                    tw_rmp_ub = rmp_obj
                    break
            if not sub_conv:
                cg_conv = False
                break

    # =========================================================================
    # INDEPENDENT EXACT INTEGER DUAL CERTIFICATION ON best_dual_snapshot!
    # =========================================================================
    rd_best, n_clq_b, n_odd_b, n_tw_b = best_dual_snapshot
    D = 100000
    cert_num, tw_act = _certify_dual_snapshot(
        n, adj, cliques, odd_cycles, tw_meta, ctx, rd_best, n_clq_b, n_odd_b, n_tw_b, D=D, lib=lib
    )
    cert_frac = cert_num / float(D)
    cert_int = cert_num // D

    lib.graph_destroy(ctx)
    total_ms = (time.time() - t0) * 1000.0
    return {
        "n": n, "E": len(eu),
        "n_clq": len(cliques), "n_odd": len(odd_cycles), "n_tw": len(tw_meta), "tw_act": tw_act,
        "clq_ub": clique_ub, "odd_ub": odd_ub, "best_lag": best_lag_ub,
        "cert_frac": cert_frac, "cert_int": cert_int,
        "cg_conv": cg_conv, "total_ms": total_ms,
    }

if __name__ == "__main__":
    file_map = {os.path.basename(p): p for p in glob.glob(os.path.join(QOBLIB, "07-independentset", "**", "*.qs.xz"), recursive=True)}

    targets = [
        ("sloane_1dc_64.qs.xz", "opt=10", 10, 4, 64, 15),
        ("C125-9.qs.xz", "opt=34", 10, 6, 80, 25),
        ("keller4.qs.xz", "opt=11", 10, 4, 80, 25),
        ("brock200-2.qs.xz", "opt=12", 10, 4, 80, 25),
        ("frb45-21-3.qs.xz", "opt=45", 10, 3, 80, 25),
        ("socfb-haverford76.qs.xz", "opt=282", 10, 4, 90, 30),
        # ALL 11 TRULY OPEN 07-independentset QOBLIB instances!
        ("R_500_005_1.qs.xz", "OPEN best=91", 10, 5, 90, 35),
        ("C500-9.qs.xz", "OPEN best=57", 10, 5, 90, 35),
        ("R_1000_005_1.qs.xz", "OPEN best=117", 10, 4, 90, 35),
        ("sorrell7.qs.xz", "OPEN best=198", 10, 4, 90, 35),
        ("frb53-24-1.qs.xz", "OPEN best=52/53", 10, 3, 90, 40),
        ("frb59-26-2.qs.xz", "OPEN best=58/59", 10, 3, 90, 40),
        ("hamming10-4.qs.xz", "OPEN best=40", 10, 4, 90, 40),
        ("socfb-trinity100.qs.xz", "OPEN best=499", 10, 3, 90, 40),
        ("frb100-40.qs.xz", "OPEN best=94/100", 8, 2, 80, 45),
        ("keller6.qs.xz", "OPEN best=59", 8, 2, 80, 45),
        ("C4000-5.qs.xz", "OPEN best=18", 8, 0, 80, 45),
    ]

    print("=== Certified Master LP: Cliques (Ch.50) + Odd Cycles (Ch.25) + Stabilized TW-DP CG (Ch.38) ===")
    for name, tag, W, ntw, mv, tb in targets:
        r = solve_mis_master(file_map[name], W_tw=W, num_tw_subs=ntw, tw_max_verts=mv, time_budget=tb)
        print(f"  {name:26s} ({tag:16s}) | n={r['n']:4d} | LP={r['n']/2:6.1f} -> Clq={r['clq_ub']:7.2f} -> +Odd={r['odd_ub']:7.2f} -> +TWDP={r['best_lag']:7.2f} | CERT={r['cert_int']:4d} ({r['cert_frac']:7.2f}) | clq={r['n_clq']:4d} odd={r['n_odd']:3d} tw={r['tw_act']}/{r['n_tw']} | {r['total_ms']/1000:.2f}s")
