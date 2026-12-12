import argparse, os, json, time, glob, csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import highspy
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import sweep_a050_all48 as sw

# Monkey-tighten mip_abs_gap in a clean wrapper that certifies LB > UB - 0.25 (at least 0.75-unit margin above UB - 1!)
def certify_one(rel, qob_obj, gur_lb, tlim=120.0, qoblib_dir=None):
    # Read source and modify solve_one logic with mip_abs_gap=0.15 and exact ceiling check at -0.25!
    import lzma
    from scipy.linalg import eigvalsh
    qoblib_root = qoblib_dir or sw.QOBLIB or os.environ.get("QOBLIB_DIR", "")
    path = sw.resolve_portfolio_qs_path(qoblib_root, rel)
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
    cross_q = np.zeros((T - 1, 100), dtype=np.int64); cross_neg_sum = 0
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

    G = 100; M_list = []; c_list = []; delta_list = []; y_rate = []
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
        nonpen_lb += min(0.0, float(eigvalsh(H)[0])) * bsz + float(np.sum(np.minimum(0.0, nl - d_blk)))
        yr = float(nl[y_slots[0][0]]); y_rate.append(yr)
        M = np.zeros((G, G), dtype=np.float64); ct = np.zeros(G, dtype=np.float64)
        for g in range(G):
            a, par = g // 2, g % 2
            u0 = 6*a + par; u1 = 6*a + 2 + par
            qself = float(nQ[u0, u1]); M[g, g] = qself
            ct[g] = float(nl[u0]) - 0.5 * qself + yr * (-1.0 if par == 0 else +1.0)
            if t > 0: ct[g] += 0.5 * float(cross_q[t - 1, g])
            if t + 1 < T: ct[g] += 0.5 * float(cross_q[t, g])
            for h_idx in range(g + 1, G):
                ah, parh = h_idx // 2, h_idx % 2
                qgh = float(nQ[u0, 6*ah + parh]); M[g, h_idx] = qgh; M[h_idx, g] = qgh
        ev = float(eigvalsh(M)[0])
        delta = (-ev + 1e-3) if ev < 0.0 else 0.0
        if delta > 0.0: M = M + delta * np.eye(G)
        M_list.append(M); c_list.append(ct); delta_list.append(delta)
    infeas_lb = nonpen_lb + P7
    const_term = float(np_off) + sum(yr * C_CASH for yr in y_rate)

    def eval_raw_from_k(k_int):
        x = np.zeros(n, dtype=np.int8)
        for t in range(T):
            blk = blocks[t]; sum_k = 0; net_pos = 0
            for g in range(G):
                kg = int(k_int[t, g]); sum_k += kg; net_pos += kg if (g % 2 == 0) else -kg
                a, par = g // 2, g % 2
                for m in range(kg): x[blk[6*a + 2*m + par]] = 1
            yv = C_CASH - net_pos; s2v = B_MAX - sum_k
            assert 0 <= yv <= sum(w for _, w in y_slots) and 0 <= s2v <= sum(w for _, w in s2_slots)
            for s, w in y_slots:
                if (yv & w): x[blk[s]] = 1
            for s, w in s2_slots:
                if (s2v & w): x[blk[s]] = 1
        val = int(offset)
        for i in range(n):
            if x[i]: val += int(lin[i])
        for i, j, q in edges:
            if x[i] and x[j]: val += int(q)
        return val

    num_k = T * G; num_d = (T - 1) * G; num_th = T
    need_b = [t for t in range(T) if delta_list[t] > 0.0]
    b_offset = {}; cur_col = num_k + num_d + num_th
    for t in need_b: b_offset[t] = cur_col; cur_col += 3 * G
    ncols = cur_col
    col_cost = np.zeros(ncols); col_lo = np.zeros(ncols); col_hi = np.ones(ncols)
    col_hi[:num_k] = 3.0; col_hi[num_k:num_k+num_d] = 3.0
    for t in range(T):
        col_cost[t*G:(t+1)*G] = c_list[t]; col_cost[num_k + num_d + t] = 1.0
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
            r_idx.append(t*G + 2*a); r_val.append(1.0); r_idx.append(t*G + 2*a + 1); r_val.append(-1.0)
        r_starts.append(len(r_idx))
        if t in b_offset:
            bo = b_offset[t]
            for g in range(G):
                row_lo.append(0.0); row_hi.append(0.0)
                r_idx.extend([t*G + g, bo + 3*g, bo + 3*g + 1, bo + 3*g + 2]); r_val.extend([1.0, -1.0, -1.0, -1.0])
                r_starts.append(len(r_idx))
                row_lo.append(-highspy.kHighsInf); row_hi.append(0.0)
                r_idx.extend([bo + 3*g + 1, bo + 3*g]); r_val.extend([1.0, -1.0]); r_starts.append(len(r_idx))
                row_lo.append(-highspy.kHighsInf); row_hi.append(0.0)
                r_idx.extend([bo + 3*g + 2, bo + 3*g + 1]); r_val.extend([1.0, -1.0]); r_starts.append(len(r_idx))
    for t in range(T - 1):
        for g in range(G):
            if cross_q[t, g] == 0: continue
            dcol = num_k + t*G + g
            row_lo.append(-highspy.kHighsInf); row_hi.append(0.0)
            r_idx.extend([(t+1)*G + g, t*G + g, dcol]); r_val.extend([1.0, -1.0, -1.0]); r_starts.append(len(r_idx))
            row_lo.append(-highspy.kHighsInf); row_hi.append(0.0)
            r_idx.extend([t*G + g, (t+1)*G + g, dcol]); r_val.extend([1.0, -1.0, -1.0]); r_starts.append(len(r_idx))

    h = highspy.Highs()
    h.setOptionValue("output_flag", False); h.setOptionValue("threads", 4)
    lp = highspy.HighsLp()
    lp.num_col_ = ncols; lp.num_row_ = len(row_lo)
    lp.col_cost_ = col_cost; lp.col_lower_ = col_lo; lp.col_upper_ = col_hi
    lp.row_lower_ = np.array(row_lo); lp.row_upper_ = np.array(row_hi)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.array(r_starts, dtype=np.int64)
    lp.a_matrix_.index_ = np.array(r_idx, dtype=np.int32)
    lp.a_matrix_.value_ = np.array(r_val, dtype=np.float64)
    h.passModel(lp)

    t_solve = time.perf_counter()
    k_smooth = None; best_qp = 1e30; lp_lb = -1e30
    for it in range(80):
        h.run()
        lp_lb = h.getInfo().objective_function_value + const_term
        sol = np.array(h.getSolution().col_value, dtype=np.float64)
        k_vec = sol[:num_k].reshape(T, G); th_vec = sol[num_k+num_d:num_k+num_d+T]
        true_q = np.array([0.5 * float(k_vec[t] @ M_list[t] @ k_vec[t]) for t in range(T)])
        qp_val = float(np.dot(col_cost, sol)) - float(np.sum(th_vec)) + const_term + float(np.sum(true_q))
        if qp_val < best_qp: best_qp = qp_val; k_smooth = k_vec.copy()
        else: k_smooth = 0.7 * k_smooth + 0.3 * k_vec
        if best_qp - lp_lb < 0.5 or float(np.max(true_q - th_vec)) < 0.1: break
        for pt in (k_vec, k_smooth):
            for t in range(T):
                kt = pt[t]; qt = 0.5 * float(kt @ M_list[t] @ kt); grad = M_list[t] @ kt
                if float(np.dot(grad, k_vec[t])) - qt - th_vec[t] > 0.05:
                    idx = np.append(np.arange(t*G, (t+1)*G, dtype=np.int32), np.int32(num_k + num_d + t))
                    h.addRow(-highspy.kHighsInf, qt, len(idx), idx, np.append(grad, -1.0))

    for t in range(T):
        if t in b_offset:
            bo = b_offset[t]
            for j in range(3 * G): h.changeColIntegrality(bo + j, highspy.HighsVarType.kInteger)
        else:
            for g in range(G): h.changeColIntegrality(t*G + g, highspy.HighsVarType.kInteger)

    best_int_ub = 10**18; best_milp_lb = lp_lb; best_k = None; rounds = 0
    schedule = [(0.002, 3.0), (0.0005, 5.0)]
    while time.perf_counter() - t_solve < tlim - 0.5:
        rem = tlim - (time.perf_counter() - t_solve)
        if rounds < len(schedule):
            rgap, rlim = schedule[rounds]
            h.setOptionValue("mip_rel_gap", rgap); h.setOptionValue("mip_abs_gap", 0.15)
            h.setOptionValue("time_limit", min(rem, rlim))
        else:
            h.setOptionValue("mip_rel_gap", 0.0); h.setOptionValue("mip_abs_gap", 0.15)
            h.setOptionValue("time_limit", min(rem, max(10.0, rem * 0.7)))
        h.run(); rounds += 1
        info = h.getInfo(); status = h.getModelStatus()
        cur_lb = info.mip_dual_bound + const_term
        if np.isfinite(cur_lb) and cur_lb > best_milp_lb: best_milp_lb = cur_lb
        sol = np.array(h.getSolution().col_value, dtype=np.float64)
        k_int = np.rint(sol[:num_k]).astype(int).reshape(T, G)
        th_vec = sol[num_k+num_d:num_k+num_d+T]
        raw_val = eval_raw_from_k(k_int)
        if raw_val < best_int_ub: best_int_ub = raw_val; best_k = k_int.copy()
        # Require STRICT margin: best_milp_lb > best_int_ub - 0.25 (so >= 0.75 units above best_int_ub - 1!)
        if best_milp_lb > best_int_ub - 0.25:
            break
        added = 0
        for t in range(T):
            kt = k_int[t].astype(np.float64); qt = 0.5 * float(kt @ M_list[t] @ kt); grad = M_list[t] @ kt
            if qt - th_vec[t] > 0.02:
                idx = np.append(np.arange(t*G, (t+1)*G, dtype=np.int32), np.int32(num_k + num_d + t))
                h.addRow(-highspy.kHighsInf, qt, len(idx), idx, np.append(grad, -1.0)); added += 1
        if added == 0 and status == highspy.HighsModelStatus.kOptimal and rounds > len(schedule): break
        if added == 0 and rounds <= len(schedule): rounds = len(schedule)

    sec = time.perf_counter() - t0
    margin_above_prev_int = best_milp_lb - (best_int_ub - 1)
    strictly_proved = (margin_above_prev_int >= 0.75) and (infeas_lb > best_int_ub + 1e6)
    return {
        "rel": rel, "name": os.path.basename(rel), "n": n, "T": T,
        "cert_lb": round(best_milp_lb, 4), "raw_ub": int(best_int_ub), "qob_obj": qob_obj,
        "gur_lb": gur_lb, "infeas_lb": round(infeas_lb, 1),
        "margin_above_prev_int": round(margin_above_prev_int, 4),
        "strictly_proved": bool(strictly_proved), "rounds": rounds, "sec": round(sec, 2),
        "best_k": best_k.tolist() if best_k is not None else None,
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Strict 0.75-unit-margin certification of the 8 l=1e-5 open a050 instances.")
    ap.add_argument("--qoblib-dir", default=os.environ.get("QOBLIB_DIR"), required=not bool(os.environ.get("QOBLIB_DIR")), help="Path to local QOBLIB checkout")
    ap.add_argument("--out-json", default=str(REPO_ROOT / "results" / "a050_8_strict_certs.json"), help="Output JSON path")
    ap.add_argument("--time-limit", type=float, default=120.0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    sw.QOBLIB = args.qoblib_dir

    targets = [
        ("a050_t10_orig_b020/uqo_a050_t10_orig_b020_l1e-5.qs.xz", -478956, -486617.2),
        ("a050_t10_s00_b020/uqo_a050_t10_s00_b020_l1e-5.qs.xz",   -484396, -525581.7),
        ("a050_t10_s01_b020/uqo_a050_t10_s01_b020_l1e-5.qs.xz",   -402742, -423770.9),
        ("a050_t10_s02_b020/uqo_a050_t10_s02_b020_l1e-5.qs.xz",   -594866, -608187.5),
        ("a050_t15_orig_b020/uqo_a050_t15_orig_b020_l1e-5.qs.xz", -736833, -736919.0),
        ("a050_t15_s00_b020/uqo_a050_t15_s00_b020_l1e-5.qs.xz",   -819899, -887265.4),
        ("a050_t15_s01_b020/uqo_a050_t15_s01_b020_l1e-5.qs.xz",   -626762, -677225.0),
        ("a050_t15_s02_b020/uqo_a050_t15_s02_b020_l1e-5.qs.xz",   -830838, -833108.3),
    ]
    print("Strict 0.75-unit-margin certification of ALL 8 l=1e-5 open a050 instances...", flush=True)
    out = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(certify_one, r, q, g, args.time_limit, args.qoblib_dir) for r, q, g in targets]
        for fut in as_completed(futs):
            r = fut.result(); out.append(r)
            print(f"  CERT {r['name']:40s} | n={r['n']} | LB={r['cert_lb']:11.3f} | RAW_UB={r['raw_ub']:8d} (QOB={r['qob_obj']:8d}) | margin_vs_(opt-1)=+{r['margin_above_prev_int']:.3f} | infeas_lb=+{r['infeas_lb']/1e6:.2f}M | strict={r['strictly_proved']} | {r['sec']:.1f}s", flush=True)
    out.sort(key=lambda x: x["name"])
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"STRICTLY PROVED: {sum(1 for r in out if r['strictly_proved'])} / 8", flush=True)
