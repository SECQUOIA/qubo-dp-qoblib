import csv
from decimal import Decimal
import glob
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import highspy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from portfolio_a050_common import (  # noqa: E402
    VALID_MIP_DUAL_STATUSES,
    compute_global_qubo_lb,
    floor_bound,
    floor_bound_decimal,
    parse_and_verify_a050_qubo,
    resolve_qs_path,
)

QOBLIB = os.environ.get("QOBLIB_DIR", "/home/bernalde/repos/QOBLIB")
OUT_DIR = os.environ.get("QOBLIB_OUT_DIR", ".")


def solve_one(args):
    rel, bqp_obj, bqp_st, gur_lb, uqo_best, tlim_total, threads = args
    path = resolve_qs_path(QOBLIB, rel)
    t0 = time.perf_counter()
    inst = parse_and_verify_a050_qubo(path)
    n, T, G = inst.n, inst.T, inst.G
    M_list, c_list, delta_list = inst.M_list, inst.c_list, inst.delta_list
    cross_q, y_slots = inst.cross_q, inst.y_slots
    C_CASH, B_MAX = inst.C_CASH, inst.B_MAX
    infeas_lb, const_term = inst.infeas_lb, inst.const_term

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
    col_hi[num_k : num_k + num_d] = 3.0
    for t in range(T):
        col_cost[t * G : (t + 1) * G] = c_list[t]
        col_cost[num_k + num_d + t] = 1.0
        col_hi[num_k + num_d + t] = highspy.kHighsInf
        if t in b_offset:
            dt = delta_list[t]
            bo = b_offset[t]
            for g in range(G):
                col_cost[bo + 3 * g + 0] = -0.5 * dt * 1.0
                col_cost[bo + 3 * g + 1] = -0.5 * dt * 3.0
                col_cost[bo + 3 * g + 2] = -0.5 * dt * 5.0
    for t in range(T - 1):
        for g in range(G):
            col_cost[num_k + t * G + g] = -0.5 * float(cross_q[t, g])

    y_max = sum(w for _, w in y_slots)
    row_lo = []
    row_hi = []
    r_starts = [0]
    r_idx = []
    r_val = []
    for t in range(T):
        row_lo.append(0.0)
        row_hi.append(float(B_MAX))
        for g in range(G):
            r_idx.append(t * G + g)
            r_val.append(1.0)
        r_starts.append(len(r_idx))
        row_lo.append(float(C_CASH - y_max))
        row_hi.append(float(C_CASH))
        for a in range(50):
            r_idx.append(t * G + 2 * a)
            r_val.append(1.0)
            r_idx.append(t * G + 2 * a + 1)
            r_val.append(-1.0)
        r_starts.append(len(r_idx))
        if t in b_offset:
            bo = b_offset[t]
            for g in range(G):
                row_lo.append(0.0)
                row_hi.append(0.0)
                r_idx.extend([t * G + g, bo + 3 * g, bo + 3 * g + 1, bo + 3 * g + 2])
                r_val.extend([1.0, -1.0, -1.0, -1.0])
                r_starts.append(len(r_idx))
                row_lo.append(-highspy.kHighsInf)
                row_hi.append(0.0)
                r_idx.extend([bo + 3 * g + 1, bo + 3 * g])
                r_val.extend([1.0, -1.0])
                r_starts.append(len(r_idx))
                row_lo.append(-highspy.kHighsInf)
                row_hi.append(0.0)
                r_idx.extend([bo + 3 * g + 2, bo + 3 * g + 1])
                r_val.extend([1.0, -1.0])
                r_starts.append(len(r_idx))
    for t in range(T - 1):
        for g in range(G):
            if cross_q[t, g] == 0:
                continue
            dcol = num_k + t * G + g
            row_lo.append(-highspy.kHighsInf)
            row_hi.append(0.0)
            r_idx.extend([(t + 1) * G + g, t * G + g, dcol])
            r_val.extend([1.0, -1.0, -1.0])
            r_starts.append(len(r_idx))
            row_lo.append(-highspy.kHighsInf)
            row_hi.append(0.0)
            r_idx.extend([t * G + g, (t + 1) * G + g, dcol])
            r_val.extend([1.0, -1.0, -1.0])
            r_starts.append(len(r_idx))

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", threads)
    lp = highspy.HighsLp()
    lp.num_col_ = ncols
    lp.num_row_ = len(row_lo)
    lp.col_cost_ = col_cost
    lp.col_lower_ = col_lo
    lp.col_upper_ = col_hi
    lp.row_lower_ = np.array(row_lo)
    lp.row_upper_ = np.array(row_hi)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.array(r_starts, dtype=np.int64)
    lp.a_matrix_.index_ = np.array(r_idx, dtype=np.int32)
    lp.a_matrix_.value_ = np.array(r_val, dtype=np.float64)
    h.passModel(lp)

    # Phase 1: Kelley LP cuts (up to 150 iters, max 12s after model setup)
    t_solve = time.perf_counter()
    k_smooth = None
    best_qp = 1e30
    lp_lb = -1e30
    lp_budget = min(12.0, tlim_total * 0.30)
    for it in range(150):
        if it > 0 and time.perf_counter() - t_solve > lp_budget:
            break
        h.run()
        lp_status = h.getModelStatus()
        if lp_status != highspy.HighsModelStatus.kOptimal:
            break
        sol = np.array(h.getSolution().col_value, dtype=np.float64)
        if len(sol) != ncols:
            break
        cur_lp_lb = float(h.getInfo().objective_function_value) + const_term
        if np.isfinite(cur_lp_lb) and cur_lp_lb > lp_lb:
            lp_lb = cur_lp_lb
        k_vec = sol[:num_k].reshape(T, G)
        th_vec = sol[num_k + num_d : num_k + num_d + T]
        true_q = np.array([0.5 * float(k_vec[t] @ M_list[t] @ k_vec[t]) for t in range(T)])
        qp_val = float(np.dot(col_cost, sol)) - float(np.sum(th_vec)) + const_term + float(np.sum(true_q))
        if qp_val < best_qp:
            best_qp = qp_val
            k_smooth = k_vec.copy()
        else:
            k_smooth = 0.7 * k_smooth + 0.3 * k_vec
        if best_qp - lp_lb < 1.0 or float(np.max(true_q - th_vec)) < 0.2:
            break
        for pt in (k_vec, k_smooth):
            for t in range(T):
                kt = pt[t]
                qt = 0.5 * float(kt @ M_list[t] @ kt)
                grad = M_list[t] @ kt
                if float(np.dot(grad, k_vec[t])) - qt - th_vec[t] > 0.1:
                    idx = np.append(np.arange(t * G, (t + 1) * G, dtype=np.int32), np.int32(num_k + num_d + t))
                    h.addRow(-highspy.kHighsInf, qt, len(idx), idx, np.append(grad, -1.0))

    # Phase 2: Exact OA-MILP with progressive gap harvesting
    for t in range(T):
        if t in b_offset:
            bo = b_offset[t]
            for j in range(3 * G):
                h.changeColIntegrality(bo + j, highspy.HighsVarType.kInteger)
        else:
            for g in range(G):
                h.changeColIntegrality(t * G + g, highspy.HighsVarType.kInteger)

    best_k = np.zeros((T, G), dtype=int)
    best_int_ub = inst.eval_raw_from_k(best_k, raise_on_infeasible=False)
    best_milp_lb = lp_lb
    rounds = 0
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
        if status in VALID_MIP_DUAL_STATUSES:
            cur_lb = float(info.mip_dual_bound) + const_term
            if np.isfinite(cur_lb) and cur_lb > best_milp_lb:
                best_milp_lb = cur_lb
        sol = np.array(h.getSolution().col_value, dtype=np.float64)
        if len(sol) == ncols:
            k_int = np.rint(sol[:num_k]).astype(int).reshape(T, G)
            th_vec = sol[num_k + num_d : num_k + num_d + T]
            raw_val = inst.eval_raw_from_k(k_int, raise_on_infeasible=False)
            if raw_val < best_int_ub:
                best_int_ub = raw_val
                best_k = k_int.copy()
            if np.isfinite(best_milp_lb) and best_milp_lb > -1e29:
                cur_global_dec = floor_bound_decimal(compute_global_qubo_lb(best_milp_lb, infeas_lb), 2)
                if (cur_global_dec - Decimal(int(best_int_ub) - 1)) >= Decimal("0.75") and (infeas_lb > best_int_ub):
                    break
            added = 0
            for t in range(T):
                kt = k_int[t].astype(np.float64)
                qt = 0.5 * float(kt @ M_list[t] @ kt)
                grad = M_list[t] @ kt
                if qt - th_vec[t] > 0.05:
                    idx = np.append(np.arange(t * G, (t + 1) * G, dtype=np.int32), np.int32(num_k + num_d + t))
                    h.addRow(-highspy.kHighsInf, qt, len(idx), idx, np.append(grad, -1.0))
                    added += 1
            if added == 0 and status == highspy.HighsModelStatus.kOptimal and rounds > len(schedule):
                break
            if added == 0 and rounds <= len(schedule):
                rounds = len(schedule)
        else:
            break

    sec = time.perf_counter() - t0
    has_lb = np.isfinite(best_milp_lb) and best_milp_lb > -1e29
    oa_lb_dec = floor_bound_decimal(best_milp_lb, 2) if has_lb else None
    cert_lb_dec = (
        floor_bound_decimal(compute_global_qubo_lb(best_milp_lb, infeas_lb), 2)
        if has_lb
        else None
    )
    cert_lb_floored = float(cert_lb_dec) if cert_lb_dec is not None else None
    lp_lb_floored = floor_bound(lp_lb, 2) if (np.isfinite(lp_lb) and lp_lb > -1e29) else None
    ceil_lb = int(math.ceil(cert_lb_dec)) if cert_lb_dec is not None else None
    closed = (
        cert_lb_dec is not None
        and (cert_lb_dec - Decimal(int(best_int_ub) - 1) >= Decimal("0.75"))
        and (infeas_lb > best_int_ub)
    )
    qob_best = min(bqp_obj, -uqo_best) if (bqp_obj is not None and uqo_best is not None) else bqp_obj
    closed_with_qob = (
        qob_best is not None
        and cert_lb_dec is not None
        and (cert_lb_dec - Decimal(int(qob_best) - 1) >= Decimal("0.75"))
        and (infeas_lb > qob_best)
    )
    return {
        "rel": rel,
        "name": os.path.basename(rel),
        "n": n,
        "T": T,
        "bqp_obj": bqp_obj,
        "bqp_st": bqp_st,
        "gur_lb": gur_lb,
        "uqo_best": uqo_best,
        "lp_lb": lp_lb_floored,
        "oa_lb": float(oa_lb_dec) if oa_lb_dec is not None else None,
        "cert_lb": cert_lb_floored,
        "ceil_lb": ceil_lb,
        "raw_ub": int(best_int_ub) if best_int_ub < 10**17 else None,
        "infeas_lb": floor_bound(infeas_lb, 1),
        "closed": bool(closed),
        "closed_with_qob": bool(closed_with_qob),
        "bound_is_floored": True,
        "beats_qob_primal": bool(best_int_ub < qob_best) if qob_best is not None else False,
        "beats_gur_lb": bool(cert_lb_floored is not None and cert_lb_floored > gur_lb + 1e-3)
        if gur_lb is not None
        else False,
        "rounds": rounds,
        "sec": round(sec, 2),
        "best_k": best_k.tolist() if best_k is not None else None,
    }


if __name__ == "__main__":
    bqp = {}
    bqp_readme = os.path.join(QOBLIB, "06-portfolio/solutions/bqp/README.md")
    if os.path.isfile(bqp_readme):
        with open(bqp_readme, encoding="utf-8") as f:
            for line in f:
                if not line.startswith("|") or "---" in line or "ObjVal" in line:
                    continue
                p = [x.strip() for x in line.strip().strip("|").split("|")]
                if len(p) >= 7:
                    bqp[(int(p[0]), int(p[1]), p[2], int(p[3]), float(p[4]))] = (int(p[5]), p[6])
    uqo = {}
    uqo_readme = os.path.join(QOBLIB, "06-portfolio/solutions/uqo/README.md")
    if os.path.isfile(uqo_readme):
        with open(uqo_readme, encoding="utf-8") as f:
            for line in f:
                if not line.startswith("|") or "---" in line or "Best" in line:
                    continue
                p = [x.strip() for x in line.strip().strip("|").split("|")]
                if len(p) >= 6:
                    uqo[(int(p[0]), int(p[1]), p[2], int(p[3]), float(p[4]))] = int(p[5])
    gur = {}
    for sub_dir in ("20250819_MIP_Schicker", "20250819_Gurobi_Schicker"):
        for c in glob.glob(os.path.join(QOBLIB, f"06-portfolio/submissions/{sub_dir}/*/*/*_summary.csv")):
            with open(c, encoding="utf-8") as f:
                r = next(csv.DictReader(f))
            prob = r["Problem"]
            if prob.startswith("po_"):
                prob = prob[3:]
            if prob.startswith("a050_"):
                ps = prob.split("_")
                s = "orig" if ps[2] == "orig" else f"{int(ps[2][1:])}.0"
                gur[(50, int(ps[1][1:]), s, int(ps[3][1:]), float(ps[4][1:]))] = float(r["Optimality Bound"])

    files = sorted(
        glob.glob(os.path.join(QOBLIB, "06-portfolio/models/unconstrained_quadratic_optimization/qs_files/a050_*/*.qs.xz"))
    )
    jobs = []
    for full in files:
        rel = os.path.relpath(full, os.path.join(QOBLIB, "06-portfolio/models/unconstrained_quadratic_optimization/qs_files"))
        ps = os.path.basename(full).replace(".qs.xz", "").split("_")
        t = int(ps[2][1:])
        s = "orig" if ps[3] == "orig" else f"{int(ps[3][1:])}.0"
        lam = float(ps[5][1:])
        key = (50, t, s, 20, lam)
        b_obj, b_st = bqp.get(key, (None, "UNKNOWN"))
        if b_st == "OPTIMAL":
            continue
        tlim = 55.0 if lam <= 0.0001 else 25.0
        jobs.append((rel, b_obj, b_st, gur.get(key), uqo.get(key), tlim, 4))

    jobs.sort(key=lambda x: (float(x[0].split("_l")[1].replace(".qs.xz", "")), x[0]))
    print(f"Launching parallel Exact-Spectral OA-MILP sweep on {len(jobs)} OPEN a050_b020 instances...", flush=True)
    results = []
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(solve_one, j): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            qob = (
                min(r["bqp_obj"], -r["uqo_best"])
                if (r["bqp_obj"] is not None and r["uqo_best"] is not None)
                else r["bqp_obj"]
            )
            gap = (
                100.0 * max(0.0, qob - r["cert_lb"]) / max(1.0, abs(qob))
                if (qob is not None and r["cert_lb"] is not None)
                else float("nan")
            )
            flags = []
            if r["closed"]:
                flags.append("CLOSED_SELF!!")
            elif r["closed_with_qob"]:
                flags.append("CLOSED_W_QOB!!")
            if r["beats_qob_primal"]:
                flags.append(f"NEW_PRIMAL({r['raw_ub']}<{qob})!!")
            if r["beats_gur_lb"]:
                flags.append("BEATS_GUR1H")
            print(
                f"  [{len(results):2d}/{len(jobs)}] {r['name']:40s} | LB={r['cert_lb']} vs Gur1h={r['gur_lb']} | "
                f"UB={str(r['raw_ub']):9s} (QOB={qob}) | gap={gap:5.2f}% | {r['sec']:5.1f}s | {' '.join(flags)}",
                flush=True,
            )

    results.sort(key=lambda x: x["name"])
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "a050_all48_exact_oa.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    n_closed_self = sum(1 for r in results if r["closed"])
    n_closed_qob = sum(1 for r in results if r["closed"] or r["closed_with_qob"])
    n_beats_gur = sum(1 for r in results if r["beats_gur_lb"])
    n_new_prim = sum(1 for r in results if r["beats_qob_primal"])
    print(
        f"\n=== SWEEP COMPLETE in {time.perf_counter()-t_start:.1f}s: CLOSED_SELF={n_closed_self}, "
        f"CLOSED_TOTAL={n_closed_qob}/{len(results)}, BEATS_GUR1H={n_beats_gur}/{len(results)}, "
        f"NEW_PRIMAL={n_new_prim} ===",
        flush=True,
    )
