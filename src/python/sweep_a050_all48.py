import argparse, lzma, os, glob, csv, json, re, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh
import highspy

REPO_ROOT = Path(__file__).resolve().parents[2]
QOBLIB = os.environ.get("QOBLIB_DIR", "")
SCR = os.environ.get("RESULTS_DIR", str(REPO_ROOT / "results"))

_LAMBDA_PAIRS = (
    ("_l0.000001.qs.xz", "_l1e-6.qs.xz"),
    ("_l0.00001.qs.xz", "_l1e-5.qs.xz"),
    ("_l0.00005.qs.xz", "_l5e-5.qs.xz"),
    ("_l0.0001.qs.xz", "_l1e-4.qs.xz"),
    ("_l0.0005.qs.xz", "_l5e-4.qs.xz"),
    ("_l0.001.qs.xz", "_l1e-3.qs.xz"),
    ("_l0.01.qs.xz", "_l1e-2.qs.xz"),
)


def resolve_portfolio_qs_path(qoblib_root: str, rel: str) -> str:
    qs_root = os.path.join(qoblib_root, "06-portfolio/models/unconstrained_quadratic_optimization/qs_files")
    p = os.path.join(qs_root, rel)
    if os.path.isfile(p):
        return p
    for dec_sfx, sci_sfx in _LAMBDA_PAIRS:
        if rel.endswith(dec_sfx):
            cand = os.path.join(qs_root, rel[: -len(dec_sfx)] + sci_sfx)
            if os.path.isfile(cand):
                return cand
        elif rel.endswith(sci_sfx):
            cand = os.path.join(qs_root, rel[: -len(sci_sfx)] + dec_sfx)
            if os.path.isfile(cand):
                return cand
    raise FileNotFoundError(f"Could not locate portfolio QUBO {rel} under {qs_root}")


def load_portfolio_baselines(qoblib_root: str):
    """Load BKV/status from QOBLIB 06-portfolio/solutions/README.md (55384509a6) and 20250819_MIP_Schicker."""
    gur = {}
    gur_status = {}
    for sub in ("20250819_MIP_Schicker", "20250819_Gurobi_Schicker"):
        for c in sorted(glob.glob(os.path.join(qoblib_root, f"06-portfolio/submissions/{sub}/*/*/*_summary.csv"))):
            with open(c, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    prob = r["Problem"].strip()
                    if prob.startswith("po_"):
                        prob = prob[3:]
                    m_p = re.match(r"^a(\d+)_t(\d+)_(orig|s\d+)_b(\d+)_l(.+)$", prob)
                    if not m_p:
                        continue
                    a_i, t_i, s_raw, b_i, l_raw = (
                        int(m_p.group(1)),
                        int(m_p.group(2)),
                        m_p.group(3),
                        int(m_p.group(4)),
                        float(m_p.group(5)),
                    )
                    s_key = "orig" if s_raw == "orig" else f"{int(s_raw[1:])}.0"
                    key = (a_i, t_i, s_key, b_i, l_raw)
                    succ = int(float(r.get("# Successful Runs", 0) or 0))
                    gur_status[key] = "OPTIMAL" if succ > 0 else "TIME_LIMIT"
                    if a_i == 50:
                        gur[key] = float(r["Optimality Bound"])
        if gur or gur_status:
            break

    bqp = {}
    uqo = {}
    live_readme = os.path.join(qoblib_root, "06-portfolio/solutions/README.md")
    legacy_bqp = os.path.join(qoblib_root, "06-portfolio/solutions/bqp/README.md")
    if os.path.isfile(live_readme):
        with open(live_readme, encoding="utf-8") as f:
            for line in f:
                if not line.startswith("|") or "---" in line or "Instance" in line:
                    continue
                p = [x.strip() for x in line.strip().strip("|").split("|")]
                if len(p) < 3:
                    continue
                m = re.match(r"^(?:po_)?a(\d+)_t(\d+)_(orig|s\d+)_b(\d+)_l(.+)$", p[0])
                if not m:
                    continue
                a_i, t_i, s_raw, b_i, l_raw = int(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4)), float(m.group(5))
                s_key = "orig" if s_raw == "orig" else f"{int(s_raw[1:])}.0"
                key = (a_i, t_i, s_key, b_i, l_raw)
                st = gur_status.get(key, "OPTIMAL" if p[2].lower() == "optimal" else "TIME_LIMIT")
                bqp[key] = (int(round(float(p[1]))), st)
    elif os.path.isfile(legacy_bqp):
        with open(legacy_bqp, encoding="utf-8") as f:
            for line in f:
                if not line.startswith("|") or "---" in line or "ObjVal" in line:
                    continue
                p = [x.strip() for x in line.strip().strip("|").split("|")]
                if len(p) >= 7:
                    bqp[(int(p[0]), int(p[1]), p[2], int(p[3]), float(p[4]))] = (int(p[5]), p[6])
    legacy_uqo = os.path.join(qoblib_root, "06-portfolio/solutions/uqo/README.md")
    if os.path.isfile(legacy_uqo):
        with open(legacy_uqo, encoding="utf-8") as f:
            for line in f:
                if not line.startswith("|") or "---" in line or "Best" in line:
                    continue
                p = [x.strip() for x in line.strip().strip("|").split("|")]
                if len(p) >= 6:
                    uqo[(int(p[0]), int(p[1]), p[2], int(p[3]), float(p[4]))] = int(p[5])

    return bqp, uqo, gur


def solve_one(args):
    if len(args) == 8:
        rel, bqp_obj, bqp_st, gur_lb, uqo_best, tlim_total, threads, qoblib_root = args
    else:
        rel, bqp_obj, bqp_st, gur_lb, uqo_best, tlim_total, threads = args
        qoblib_root = QOBLIB or os.environ.get("QOBLIB_DIR", "")
    path = resolve_portfolio_qs_path(qoblib_root, rel)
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

    G = 100
    M_list = []; c_list = []; delta_list = []; y_rate = []
    nonpen_lb = float(np_off) + float(cross_neg_sum)
    for t in range(T):
        nl = (lin_blk[t] - pen_lin_b).astype(np.float64)
        nQ = (Q_blk[t] - pen_Q_b).astype(np.float64)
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
        if delta > 0.0: M = M + delta * np.eye(G)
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
            if not (0 <= yv <= sum(w for _, w in y_slots) and 0 <= s2v <= sum(w for _, w in s2_slots)):
                return 10**18
            for s, w in y_slots:
                if (yv & w): x[blk[s]] = 1
            for s, w in s2_slots:
                if (s2v & w): x[blk[s]] = 1
        # Exact arbitrary-precision Python int evaluation!
        val = int(offset)
        for i in range(n):
            if x[i]: val += int(lin[i])
        for i, j, q in edges:
            if x[i] and x[j]: val += int(q)
        return val

    num_k = T * G; num_d = (T - 1) * G; num_th = T
    need_b = [t for t in range(T) if delta_list[t] > 0.0]
    b_offset = {}
    cur_col = num_k + num_d + num_th
    for t in need_b: b_offset[t] = cur_col; cur_col += 3 * G
    ncols = cur_col

    col_cost = np.zeros(ncols, dtype=np.float64)
    col_lo = np.zeros(ncols, dtype=np.float64)
    col_hi = np.ones(ncols, dtype=np.float64)
    col_hi[:num_k] = 3.0; col_hi[num_k:num_k+num_d] = 3.0
    for t in range(T):
        col_cost[t*G:(t+1)*G] = c_list[t]
        col_cost[num_k + num_d + t] = 1.0
        col_hi[num_k + num_d + t] = highspy.kHighsInf
        if t in b_offset:
            dt = delta_list[t]; bo = b_offset[t]
            for g in range(G):
                col_cost[bo + 3*g + 0] = -0.5 * dt * 1.0
                col_cost[bo + 3*g + 1] = -0.5 * dt * 3.0
                col_cost[bo + 3*g + 2] = -0.5 * dt * 5.0
    for t in range(T - 1):
        for g in range(G): col_cost[num_k + t*G + g] = -0.5 * float(cross_q[t, g])

    y_max = sum(w for _, w in y_slots)
    row_lo = []; row_hi = []; r_starts = [0]; r_idx = []; r_val = []
    for t in range(T):
        row_lo.append(0.0); row_hi.append(float(B_MAX))
        for g in range(G): r_idx.append(t*G + g); r_val.append(1.0)
        r_starts.append(len(r_idx))
        row_lo.append(float(C_CASH - y_max)); row_hi.append(float(C_CASH))
        for a in range(50):
            r_idx.append(t*G + 2*a); r_val.append(1.0)
            r_idx.append(t*G + 2*a + 1); r_val.append(-1.0)
        r_starts.append(len(r_idx))
        if t in b_offset:
            bo = b_offset[t]
            for g in range(G):
                row_lo.append(0.0); row_hi.append(0.0)
                r_idx.extend([t*G + g, bo + 3*g, bo + 3*g + 1, bo + 3*g + 2]); r_val.extend([1.0, -1.0, -1.0, -1.0])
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

    # Phase 1: Kelley LP cuts (up to 150 iters, max 12s after model setup)
    t_solve = time.perf_counter()
    k_smooth = None; best_qp = 1e30; lp_lb = -1e30
    lp_budget = min(12.0, tlim_total * 0.30)
    for it in range(150):
        if it > 0 and time.perf_counter() - t_solve > lp_budget: break
        h.run()
        lp_lb = h.getInfo().objective_function_value + const_term
        sol = np.array(h.getSolution().col_value, dtype=np.float64)
        k_vec = sol[:num_k].reshape(T, G); th_vec = sol[num_k+num_d:num_k+num_d+T]
        true_q = np.array([0.5 * float(k_vec[t] @ M_list[t] @ k_vec[t]) for t in range(T)])
        qp_val = float(np.dot(col_cost, sol)) - float(np.sum(th_vec)) + const_term + float(np.sum(true_q))
        if qp_val < best_qp: best_qp = qp_val; k_smooth = k_vec.copy()
        else: k_smooth = 0.7 * k_smooth + 0.3 * k_vec
        if best_qp - lp_lb < 1.0 or float(np.max(true_q - th_vec)) < 0.2: break
        for pt in (k_vec, k_smooth):
            for t in range(T):
                kt = pt[t]; qt = 0.5 * float(kt @ M_list[t] @ kt); grad = M_list[t] @ kt
                if float(np.dot(grad, k_vec[t])) - qt - th_vec[t] > 0.1:
                    idx = np.append(np.arange(t*G, (t+1)*G, dtype=np.int32), np.int32(num_k + num_d + t))
                    h.addRow(-highspy.kHighsInf, qt, len(idx), idx, np.append(grad, -1.0))

    # Phase 2: Exact OA-MILP with progressive gap harvesting -> exact proof!
    for t in range(T):
        if t in b_offset:
            bo = b_offset[t]
            for j in range(3 * G): h.changeColIntegrality(bo + j, highspy.HighsVarType.kInteger)
        else:
            for g in range(G): h.changeColIntegrality(t*G + g, highspy.HighsVarType.kInteger)

    best_k = np.zeros((T, G), dtype=int)
    best_int_ub = eval_raw_from_k(best_k)
    best_milp_lb = lp_lb
    rounds = 0
    # Warm-up cut harvesting rounds (fast 3s / 0.15% gap) then exact closing rounds!
    schedule = [(0.002, 3.5), (0.001, 4.5), (0.0005, 6.0)]
    while time.perf_counter() - t_solve < tlim_total - 0.5:
        rem = tlim_total - (time.perf_counter() - t_solve)
        if rounds < len(schedule):
            rgap, rlim = schedule[rounds]
            h.setOptionValue("mip_rel_gap", rgap)
            h.setOptionValue("mip_abs_gap", 0.95)
            h.setOptionValue("time_limit", min(rem, rlim))
        else:
            h.setOptionValue("mip_rel_gap", 0.0)
            h.setOptionValue("mip_abs_gap", 0.95)
            h.setOptionValue("time_limit", min(rem, max(8.0, rem * 0.65)))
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
            if int(np.ceil(best_milp_lb - 1e-5)) >= best_int_ub:
                break
            added = 0
            for t in range(T):
                kt = k_int[t].astype(np.float64)
                qt = 0.5 * float(kt @ M_list[t] @ kt)
                grad = M_list[t] @ kt
                if qt - th_vec[t] > 0.05:
                    idx = np.append(np.arange(t*G, (t+1)*G, dtype=np.int32), np.int32(num_k + num_d + t))
                    h.addRow(-highspy.kHighsInf, qt, len(idx), idx, np.append(grad, -1.0))
                    added += 1
            if added == 0 and status == highspy.HighsModelStatus.kOptimal and rounds > len(schedule):
                break
            if added == 0 and rounds <= len(schedule):
                # Jump straight to exact tightening!
                rounds = len(schedule)
        else:
            break

    sec = time.perf_counter() - t0
    ceil_lb = int(np.ceil(best_milp_lb - 1e-5))
    closed = (ceil_lb >= best_int_ub) and (infeas_lb > best_int_ub)
    # Also check if our certified LB closes against QOBLIB's own published best!
    qob_best = min(bqp_obj, -uqo_best) if (bqp_obj is not None and uqo_best is not None) else bqp_obj
    closed_with_qob = (qob_best is not None) and (ceil_lb >= qob_best) and (infeas_lb > qob_best)
    return {
        "rel": rel, "name": os.path.basename(rel), "n": n, "T": T,
        "bqp_obj": bqp_obj, "bqp_st": bqp_st, "gur_lb": gur_lb, "uqo_best": uqo_best,
        "lp_lb": round(lp_lb, 2), "cert_lb": round(best_milp_lb, 2), "ceil_lb": ceil_lb,
        "raw_ub": int(best_int_ub) if best_int_ub < 10**17 else None,
        "infeas_lb": round(infeas_lb, 1),
        "closed": bool(closed), "closed_with_qob": bool(closed_with_qob),
        "beats_qob_primal": bool(best_int_ub < qob_best) if qob_best is not None else False,
        "beats_gur_lb": bool(best_milp_lb > gur_lb + 1e-3) if gur_lb is not None else False,
        "rounds": rounds, "sec": round(sec, 2),
        "best_k": best_k.tolist() if best_k is not None else None,
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Parallel Spectral-Shift OA-MILP sweep on all 48 open 06-portfolio a050 instances.")
    ap.add_argument("--qoblib-dir", default=os.environ.get("QOBLIB_DIR"), required=not bool(os.environ.get("QOBLIB_DIR")), help="Path to local QOBLIB checkout")
    ap.add_argument("--out-json", default=str(REPO_ROOT / "results" / "a050_all48_exact_oa.json"), help="Output JSON path")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    cli_args = ap.parse_args()
    QOBLIB = cli_args.qoblib_dir

    bqp, uqo, gur = load_portfolio_baselines(QOBLIB)
    qs_root = os.path.join(QOBLIB, "06-portfolio/models/unconstrained_quadratic_optimization/qs_files")
    files = sorted(glob.glob(os.path.join(qs_root, "a050_*/*.qs.xz")))
    jobs = []
    for full in files:
        rel = os.path.relpath(full, qs_root)
        ps = os.path.basename(full).replace(".qs.xz", "").split("_")
        t = int(ps[2][1:])
        s = "orig" if ps[3] == "orig" else f"{int(ps[3][1:])}.0"
        lam = float(ps[5][1:])
        key = (50, t, s, 20, lam)
        b_obj, b_st = bqp.get(key, (None, "UNKNOWN"))
        if b_st == "OPTIMAL": continue  # Only sweep the 48 OPEN instances!
        tlim = 55.0 if lam <= 0.0001 else 25.0
        jobs.append((rel, b_obj, b_st, gur.get(key), uqo.get(key), tlim, cli_args.threads, QOBLIB))

    jobs.sort(key=lambda x: (float(x[0].split("_l")[1].replace(".qs.xz", "")), x[0]))
    print(f"Launching parallel Exact-Spectral OA-MILP sweep on ALL {len(jobs)} OPEN a050_b020 instances ({cli_args.workers} workers x {cli_args.threads} threads)...", flush=True)
    results = []
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=cli_args.workers) as ex:
        futs = {ex.submit(solve_one, j): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            qob = min(r["bqp_obj"], -r["uqo_best"]) if (r["bqp_obj"] is not None and r["uqo_best"] is not None) else r["bqp_obj"]
            gap = 100.0 * max(0.0, qob - r["cert_lb"]) / max(1.0, abs(qob)) if qob is not None else float("nan")
            flags = []
            if r["closed"]: flags.append("CLOSED_SELF!!")
            elif r["closed_with_qob"]: flags.append("CLOSED_W_QOB!!")
            if r["beats_qob_primal"]: flags.append(f"NEW_PRIMAL({r['raw_ub']}<{qob})!!")
            if r["beats_gur_lb"]: flags.append("BEATS_GUR1H")
            print(f"  [{len(results):2d}/{len(jobs)}] {r['name']:40s} | LB={r['cert_lb']:10.1f} vs Gur1h={r['gur_lb']:10.1f} | UB={str(r['raw_ub']):9s} (QOB={str(qob):9s}) | gap={gap:5.2f}% | {r['sec']:5.1f}s | {' '.join(flags)}", flush=True)

    results.sort(key=lambda x: x["name"])
    os.makedirs(os.path.dirname(os.path.abspath(cli_args.out_json)), exist_ok=True)
    with open(cli_args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    n_closed_self = sum(1 for r in results if r["closed"])
    n_closed_qob = sum(1 for r in results if r["closed"] or r["closed_with_qob"])
    n_beats_gur = sum(1 for r in results if r["beats_gur_lb"])
    n_new_prim = sum(1 for r in results if r["beats_qob_primal"])
    print(f"\n=== SWEEP COMPLETE in {time.perf_counter()-t_start:.1f}s: CLOSED_SELF={n_closed_self}, CLOSED_TOTAL={n_closed_qob}/48, BEATS_GUR1H={n_beats_gur}/48, NEW_PRIMAL={n_new_prim} ===", flush=True)
