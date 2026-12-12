import argparse, lzma, os, time, glob
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh
import highspy

QOBLIB = os.environ.get("QOBLIB_DIR", "")


def _resolve_qs_file(qoblib_root: str, rel: str) -> str:
    qs_root = os.path.join(qoblib_root, "06-portfolio/models/unconstrained_quadratic_optimization/qs_files")
    p = os.path.join(qs_root, rel)
    if os.path.isfile(p):
        return p
    for a, b in (
        ("_l0.000001.qs.xz", "_l1e-6.qs.xz"),
        ("_l0.00001.qs.xz", "_l1e-5.qs.xz"),
        ("_l0.00005.qs.xz", "_l5e-5.qs.xz"),
        ("_l0.0001.qs.xz", "_l1e-4.qs.xz"),
        ("_l0.0005.qs.xz", "_l5e-4.qs.xz"),
        ("_l0.001.qs.xz", "_l1e-3.qs.xz"),
        ("_l0.01.qs.xz", "_l1e-2.qs.xz"),
    ):
        if rel.endswith(a):
            cand = os.path.join(qs_root, rel[: -len(a)] + b)
            if os.path.isfile(cand):
                return cand
        elif rel.endswith(b):
            cand = os.path.join(qs_root, rel[: -len(b)] + a)
            if os.path.isfile(cand):
                return cand
    raise FileNotFoundError(f"Could not locate {rel} under {qs_root}")

def solve_a050_exact_oa(path, time_lim_total=30.0, threads=4, verbose=False):
    """
    Exact Twin-Count + Exact Spectral-Shift (k^2 = b1 + 3*b2 + 5*b3) Outer-Approximation MILP.
    Zero relaxation gap at every feasible integer point k in {0,1,2,3}^{T*G}.
    Proves global optimality over the ENTIRE unconstrained {0,1}^n QUBO hypercube by:
      1. Exact spectral hypercube infeasibility exclusion: min_{x in {0,1}^n} F_nonpen(x) + P7 > UB.
      2. Exact integer objective verification on raw .qs file.
      3. Since true F(x) is an exact integer, ceil(CERT_LB - 1e-6) == VERIFIED_RAW_UB proves OPTIMAL!
    """
    t0 = time.perf_counter()
    offset = 0
    with lzma.open(path, "rt") as f:
        lines = []
        for l in f:
            s = l.strip()
            if not s: continue
            if s.startswith("#"):
                if "ObjectiveOffset" in s: offset = int(round(float(s.split()[-1])))
                continue
            lines.append(s)
    n = int(lines[0].split()[0])
    lin = np.zeros(n, dtype=np.int64)
    edges = []; adj_big = [[] for _ in range(n)]
    for l in lines[1:]:
        toks = l.split()
        if len(toks) < 3: continue
        i, j, v = int(toks[0]) - 1, int(toks[1]) - 1, int(toks[2])
        if i == j: lin[i] += v
        else:
            q = 2 * v; edges.append((i, j, q))
            if abs(q) > 10**6: adj_big[i].append(j); adj_big[j].append(i)

    vis = [False] * n; blocks = []
    for i in range(n):
        if vis[i]: continue
        comp = []; st = [i]; vis[i] = True
        while st:
            u = st.pop(); comp.append(u)
            for w in adj_big[u]:
                if not vis[w]: vis[w] = True; st.append(w)
        blocks.append(sorted(comp))
    blocks.sort(key=lambda b: b[0])
    T = len(blocks); bsz = len(blocks[0])
    blk_of = np.full(n, -1, dtype=int); slot_of = np.full(n, -1, dtype=int)
    for t, blk in enumerate(blocks):
        for s, u in enumerate(blk): blk_of[u] = t; slot_of[u] = s

    Q_blk = [np.zeros((bsz, bsz), dtype=np.int64) for _ in range(T)]
    lin_blk = [lin[blk].copy() for blk in blocks]
    cross_q = np.zeros((T - 1, 100), dtype=np.int64)
    cross_neg_sum = 0
    for i, j, q in edges:
        ti, tj = blk_of[i], blk_of[j]
        if ti == tj:
            si, sj = slot_of[i], slot_of[j]
            Q_blk[ti][si, sj] += q; Q_blk[ti][sj, si] += q
        else:
            t1 = min(ti, tj); si = slot_of[i]
            cross_q[t1, 2*(si // 6) + (si % 2)] = q
            if q < 0: cross_neg_sum += q

    P7 = 10_000_000
    y_slots = []; s2_slots = []
    for s in range(300, bsz):
        q0 = Q_blk[0][0, s]; q1 = Q_blk[0][1, s]
        if q0 > 0 and q1 < 0: y_slots.append((s, int(round(q0 / (2 * P7)))))
        elif q0 > 0 and q1 > 0: s2_slots.append((s, int(round(q0 / (2 * P7)))))
    C_CASH = int(round((1 - round(lin_blk[0][y_slots[0][0]] / P7)) / 2))
    B_MAX = int(round((1 - round(lin_blk[0][s2_slots[0][0]] / P7)) / 2))

    ac2 = np.zeros(bsz, dtype=np.int64); ac3 = np.zeros(bsz, dtype=np.int64)
    for a in range(50):
        for m in range(3):
            ac2[6*a + 2*m] = 1; ac2[6*a + 2*m + 1] = -1
            ac3[6*a + 2*m] = 1; ac3[6*a + 2*m + 1] = 1
    for s, w in y_slots: ac2[s] = w
    for s, w in s2_slots: ac3[s] = w
    pen_lin_b = P7 * (ac2**2 - 2*C_CASH*ac2 + ac3**2 - 2*B_MAX*ac3)
    pen_Q_b = 2 * P7 * (np.outer(ac2, ac2) + np.outer(ac3, ac3))
    np.fill_diagonal(pen_Q_b, 0)
    np_off = offset - T * P7 * (C_CASH**2 + B_MAX**2)

    # Full-hypercube spectral infeasibility-exclusion certificate!
    G = 100
    M_list = []; c_list = []; delta_list = []; y_rate = []
    nonpen_lb = float(np_off) + float(cross_neg_sum)
    for t in range(T):
        nl = (lin_blk[t] - pen_lin_b).astype(np.float64)
        nQ = (Q_blk[t] - pen_Q_b).astype(np.float64)
        # Global cube spectral LB on block t
        H = 0.5 * nQ.copy(); d_blk = np.zeros(bsz, dtype=np.float64)
        for a in range(50):
            for par in (0, 1):
                qself = nQ[6*a + par, 6*a + 2 + par]
                for m in range(3): d_blk[6*a + 2*m + par] = 0.5 * qself
        np.fill_diagonal(H, d_blk)
        me_H = float(eigvalsh(H)[0])
        nonpen_lb += min(0.0, me_H) * bsz + float(np.sum(np.minimum(0.0, nl - d_blk)))

        yr = float(nl[y_slots[0][0]]); y_rate.append(yr)
        M = np.zeros((G, G), dtype=np.float64); ct = np.zeros(G, dtype=np.float64)
        for g in range(G):
            a, par = g // 2, g % 2
            u0 = 6*a + par; u1 = 6*a + 2 + par
            qself = float(nQ[u0, u1])
            M[g, g] = qself
            ct[g] = float(nl[u0]) - 0.5 * qself + yr * (-1.0 if par == 0 else +1.0)
            if t > 0: ct[g] += 0.5 * float(cross_q[t - 1, g])
            if t + 1 < T: ct[g] += 0.5 * float(cross_q[t, g])
            for h_idx in range(g + 1, G):
                ah, parh = h_idx // 2, h_idx % 2
                qgh = float(nQ[u0, 6*ah + parh])
                M[g, h_idx] = qgh; M[h_idx, g] = qgh
        ev = float(eigvalsh(M)[0])
        delta = (-ev + 1e-3) if ev < 0.0 else 0.0
        if delta > 0.0:
            M = M + delta * np.eye(G)
        M_list.append(M); c_list.append(ct); delta_list.append(delta)
    infeas_lb = nonpen_lb + P7
    const_term = float(np_off) + sum(yr * C_CASH for yr in y_rate)

    def eval_raw_from_k(k_int):
        x = np.zeros(n, dtype=np.int8)
        for t in range(T):
            blk = blocks[t]
            sum_k = 0; net_pos = 0
            for g in range(G):
                kg = int(k_int[t, g])
                sum_k += kg; net_pos += kg if (g % 2 == 0) else -kg
                a, par = g // 2, g % 2
                for m in range(kg): x[blk[6*a + 2*m + par]] = 1
            yv = C_CASH - net_pos
            s2v = B_MAX - sum_k
            assert 0 <= yv <= sum(w for _, w in y_slots) and 0 <= s2v <= sum(w for _, w in s2_slots)
            for s, w in y_slots:
                if (yv & w): x[blk[s]] = 1
            for s, w in s2_slots:
                if (s2v & w): x[blk[s]] = 1
        val = int(offset) + int(np.dot(lin, x))
        for i, j, q in edges:
            if x[i] and x[j]: val += int(q)
        return val

    # Variables:
    #   b[t, g, m] in {0,1} for m in {0,1,2} with b[t,g,0] >= b[t,g,1] >= b[t,g,2]  (size 3*T*G)
    #   Wait: k[t,g] = b0 + b1 + b2, k[t,g]^2 = b0 + 3*b1 + 5*b2 EXACTLY!
    #   Let's ALSO keep explicit k[t,g] continuous (linked by k = b0+b1+b2) ONLY for cleaner cuts,
    #   OR express cuts directly on b! Even better: keeping k[t,g] = b0+b1+b2 (continuous!) means
    #   dense Kelley cuts only have 101 nonzeros instead of 301 nonzeros!!
    #   Layout:
    #     [0 .. num_k):             k[t,g] in [0, 3] (continuous, equal to b0+b1+b2)
    #     [num_k .. num_k+num_d):   d[t,g] in [0, 3] (continuous, |k_{t+1,g} - k_{t,g}|)
    #     [num_k+num_d .. +T):      theta[t] >= 0 (continuous, >= 0.5 k_t^T M_t k_t)
    #     [base_b .. +3*T*G):       b[t,g,0..2] in {0,1} (ONLY added for periods with delta_t > 0, or all T!)
    #   Wait: even better! If delta_t == 0, we don't need b for period t (just integer k[t,g])!
    #   And if delta_t > 0, b0 >= b1 >= b2 makes k^2 = b0 + 3*b1 + 5*b2 EXACT with ZERO symmetry!
    num_k = T * G
    num_d = (T - 1) * G
    num_th = T
    need_b = [t for t in range(T) if delta_list[t] > 0.0]
    b_offset = {}
    cur_col = num_k + num_d + num_th
    for t in need_b:
        b_offset[t] = cur_col
        cur_col += 3 * G
    ncols = cur_col

    col_cost = np.zeros(ncols, dtype=np.float64)
    col_lo = np.zeros(ncols, dtype=np.float64)
    col_hi = np.ones(ncols, dtype=np.float64)
    col_hi[:num_k] = 3.0
    col_hi[num_k:num_k+num_d] = 3.0
    for t in range(T):
        col_cost[t*G:(t+1)*G] = c_list[t]
        col_cost[num_k + num_d + t] = 1.0
        col_lo[num_k + num_d + t] = 0.0
        col_hi[num_k + num_d + t] = highspy.kHighsInf
        if t in b_offset:
            dt = delta_list[t]
            bo = b_offset[t]
            for g in range(G):
                # -0.5 * delta_t * k^2 = -0.5 * dt * (b0 + 3*b1 + 5*b2)
                col_cost[bo + 3*g + 0] = -0.5 * dt * 1.0
                col_cost[bo + 3*g + 1] = -0.5 * dt * 3.0
                col_cost[bo + 3*g + 2] = -0.5 * dt * 5.0
    for t in range(T - 1):
        for g in range(G):
            col_cost[num_k + t*G + g] = -0.5 * float(cross_q[t, g])

    y_max = sum(w for _, w in y_slots)
    row_lo = []; row_hi = []; r_starts = [0]; r_idx = []; r_val = []
    for t in range(T):
        # Cardinality budget
        row_lo.append(0.0); row_hi.append(float(B_MAX))
        for g in range(G): r_idx.append(t*G + g); r_val.append(1.0)
        r_starts.append(len(r_idx))
        # Cash balance
        row_lo.append(float(C_CASH - y_max)); row_hi.append(float(C_CASH))
        for a in range(50):
            r_idx.append(t*G + 2*a); r_val.append(1.0)
            r_idx.append(t*G + 2*a + 1); r_val.append(-1.0)
        r_starts.append(len(r_idx))
        # Link k[t,g] = b0 + b1 + b2 and b0 >= b1 >= b2
        if t in b_offset:
            bo = b_offset[t]
            for g in range(G):
                row_lo.append(0.0); row_hi.append(0.0)
                r_idx.extend([t*G + g, bo + 3*g, bo + 3*g + 1, bo + 3*g + 2])
                r_val.extend([1.0, -1.0, -1.0, -1.0])
                r_starts.append(len(r_idx))
                row_lo.append(-highspy.kHighsInf); row_hi.append(0.0)
                r_idx.extend([bo + 3*g + 1, bo + 3*g]); r_val.extend([1.0, -1.0])
                r_starts.append(len(r_idx))
                row_lo.append(-highspy.kHighsInf); row_hi.append(0.0)
                r_idx.extend([bo + 3*g + 2, bo + 3*g + 1]); r_val.extend([1.0, -1.0])
                r_starts.append(len(r_idx))
    for t in range(T - 1):
        for g in range(G):
            if cross_q[t, g] == 0: continue
            dcol = num_k + t*G + g
            row_lo.append(-highspy.kHighsInf); row_hi.append(0.0)
            r_idx.extend([(t+1)*G + g, t*G + g, dcol]); r_val.extend([1.0, -1.0, -1.0])
            r_starts.append(len(r_idx))
            row_lo.append(-highspy.kHighsInf); row_hi.append(0.0)
            r_idx.extend([t*G + g, (t+1)*G + g, dcol]); r_val.extend([1.0, -1.0, -1.0])
            r_starts.append(len(r_idx))

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", threads)
    lp = highspy.HighsLp()
    lp.num_col_ = ncols; lp.num_row_ = len(row_lo)
    lp.col_cost_ = col_cost; lp.col_lower_ = col_lo; lp.col_upper_ = col_hi
    lp.row_lower_ = np.array(row_lo); lp.row_upper_ = np.array(row_hi)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.array(r_starts, dtype=np.int64)
    lp.a_matrix_.index_ = np.array(r_idx, dtype=np.int32)
    lp.a_matrix_.value_ = np.array(r_val, dtype=np.float64)
    h.passModel(lp)

    # Phase 1: Fast LP Kelley warm-start
    k_smooth = None; best_qp = 1e30; lp_lb = -1e30
    for it in range(60):
        h.run()
        lp_lb = h.getInfo().objective_function_value + const_term
        sol = np.array(h.getSolution().col_value, dtype=np.float64)
        k_vec = sol[:num_k].reshape(T, G); th_vec = sol[num_k+num_d:num_k+num_d+T]
        true_q = np.array([0.5 * float(k_vec[t] @ M_list[t] @ k_vec[t]) for t in range(T)])
        # True relaxed objective (incl b costs)
        qp_val = float(np.dot(col_cost, sol)) - float(np.sum(th_vec)) + const_term + float(np.sum(true_q))
        if qp_val < best_qp: best_qp = qp_val; k_smooth = k_vec.copy()
        else: k_smooth = 0.7 * k_smooth + 0.3 * k_vec
        if float(np.max(true_q - th_vec)) < 0.25: break
        for pt in (k_vec, k_smooth):
            for t in range(T):
                kt = pt[t]; qt = 0.5 * float(kt @ M_list[t] @ kt); grad = M_list[t] @ kt
                if float(np.dot(grad, k_vec[t])) - qt - th_vec[t] > 0.1:
                    idx = np.append(np.arange(t*G, (t+1)*G, dtype=np.int32), np.int32(num_k + num_d + t))
                    h.addRow(-highspy.kHighsInf, qt, len(idx), idx, np.append(grad, -1.0))

    # Phase 2: Flip integrality (b columns binary where delta_t > 0, else k columns integer!)
    for t in range(T):
        if t in b_offset:
            bo = b_offset[t]
            for j in range(3 * G):
                h.changeColIntegrality(bo + j, highspy.HighsVarType.kInteger)
        else:
            for g in range(G):
                h.changeColIntegrality(t*G + g, highspy.HighsVarType.kInteger)

    best_int_ub = 10**18
    best_milp_lb = lp_lb
    best_k = None
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("mip_abs_gap", 0.9) # exact integer objective -> gap < 1 proves OPTIMAL!

    rounds = 0
    while time.perf_counter() - t0 < time_lim_total:
        rem = max(0.5, time_lim_total - (time.perf_counter() - t0))
        h.setOptionValue("time_limit", min(rem, max(4.0, rem * 0.6)))
        h.run()
        rounds += 1
        info = h.getInfo()
        status = h.getModelStatus()
        cur_lb = info.mip_dual_bound + const_term
        if np.isfinite(cur_lb) and cur_lb > best_milp_lb:
            best_milp_lb = cur_lb
        sol = np.array(h.getSolution().col_value, dtype=np.float64)
        if len(sol) == ncols:
            k_int = np.rint(sol[:num_k]).astype(int).reshape(T, G)
            th_vec = sol[num_k+num_d:num_k+num_d+T]
            raw_val = eval_raw_from_k(k_int)
            if raw_val < best_int_ub:
                best_int_ub = raw_val
                best_k = k_int.copy()
            # Check exact termination: ceil(best_milp_lb - 1e-6) >= best_int_ub!
            if int(np.ceil(best_milp_lb - 1e-5)) >= best_int_ub:
                break
            added = 0
            max_viol = 0.0
            for t in range(T):
                kt = k_int[t].astype(np.float64)
                qt = 0.5 * float(kt @ M_list[t] @ kt)
                grad = M_list[t] @ kt
                viol = qt - th_vec[t]
                if viol > max_viol: max_viol = viol
                if viol > 0.05:
                    idx = np.append(np.arange(t*G, (t+1)*G, dtype=np.int32), np.int32(num_k + num_d + t))
                    h.addRow(-highspy.kHighsInf, qt, len(idx), idx, np.append(grad, -1.0))
                    added += 1
            if verbose:
                print(f"    rd={rounds} st={status} lb={best_milp_lb:.2f} ub={best_int_ub} max_viol={max_viol:.2f} added={added} t={time.perf_counter()-t0:.2f}s", flush=True)
            if added == 0 and status == highspy.HighsModelStatus.kOptimal:
                break
            if status != highspy.HighsModelStatus.kOptimal and added == 0:
                break
        else:
            break

    sec = time.perf_counter() - t0
    ceil_lb = int(np.ceil(best_milp_lb - 1e-5))
    closed = (ceil_lb >= best_int_ub) and (infeas_lb > best_int_ub)
    return {
        "n": n, "T": T, "lp_lb": lp_lb, "cert_lb": best_milp_lb, "ceil_lb": ceil_lb,
        "raw_ub": best_int_ub, "infeas_lb": infeas_lb, "closed": closed, "rounds": rounds, "sec": sec
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Single-instance prototype Spectral-Shift OA-MILP for 06-portfolio a050.")
    ap.add_argument("--qoblib-dir", default=os.environ.get("QOBLIB_DIR"), required=not bool(os.environ.get("QOBLIB_DIR")), help="Path to local QOBLIB checkout")
    ap.add_argument("--time-limit", type=float, default=25.0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    QOBLIB = args.qoblib_dir
    tests = [
        ("a050_t10_orig_b020/uqo_a050_t10_orig_b020_l1e-5.qs.xz", -478956, -486617.2),
        ("a050_t10_orig_b020/uqo_a050_t10_orig_b020_l5e-5.qs.xz", -417218, -443163.4),
        ("a050_t10_orig_b020/uqo_a050_t10_orig_b020_l1e-4.qs.xz", -370869, -378750.5),
        ("a050_t15_orig_b020/uqo_a050_t15_orig_b020_l1e-5.qs.xz", -736833, -736919.0),
    ]
    for rel, qob, gur in tests:
        p = _resolve_qs_file(QOBLIB, rel)
        r = solve_a050_exact_oa(p, time_lim_total=args.time_limit, threads=args.threads, verbose=True)
        gap = 100.0 * max(0.0, r["raw_ub"] - r["cert_lb"]) / max(1.0, abs(r["raw_ub"]))
        tag = " *** CLOSED PROVED OPTIMAL!! ***" if r["closed"] else ""
        print(f"RESULT {os.path.basename(rel):40s} | LP={r['lp_lb']:10.1f} | CERT_LB={r['cert_lb']:10.1f} (ceil={r['ceil_lb']:8d}) | RAW_UB={r['raw_ub']:8d} (QOB={qob:8d}, Gur1h={gur:10.1f}) | gap={gap:5.2f}% | rd={r['rounds']} | {r['sec']:.2f}s{tag}", flush=True)
