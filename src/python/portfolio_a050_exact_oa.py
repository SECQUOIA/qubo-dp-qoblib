import argparse
from decimal import Decimal
import math
import os
import sys
import time

import highspy
import numpy as np

if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from portfolio_a050_common import (  # noqa: E402
    VALID_MIP_DUAL_STATUSES,
    checked_oa_bounds,
    floor_bound,
    floor_bound_decimal,
    parse_and_verify_a050_qubo,
    resolve_qs_path,
)

QOBLIB = os.environ.get("QOBLIB_DIR", "")

def solve_a050_exact_oa(path, time_lim_total=30.0, threads=4, verbose=False, *, known_ub=None):
    """
    Exact Twin-Count + Exact Spectral-Shift (k^2 = b1 + 3*b2 + 5*b3) Outer-Approximation MILP.
    Verifies raw-QUBO penalty decomposition, 3-unit twin symmetry, slack independence,
    cash-bit proportionality, and cross-period L1 structure before solving.
    """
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
        col_lo[num_k + num_d + t] = 0.0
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
        row_lo.append(float(inst.min_holdings))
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

    # Phase 1: Fast LP Kelley warm-start
    k_smooth = None
    best_qp = 1e30
    lp_lb = -1e30
    for _ in range(60):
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
        if float(np.max(true_q - th_vec)) < 0.25:
            break
        for pt in (k_vec, k_smooth):
            for t in range(T):
                kt = pt[t]
                qt = 0.5 * float(kt @ M_list[t] @ kt)
                grad = M_list[t] @ kt
                if float(np.dot(grad, k_vec[t])) - qt - th_vec[t] > 0.1:
                    idx = np.append(np.arange(t * G, (t + 1) * G, dtype=np.int32), np.int32(num_k + num_d + t))
                    h.addRow(-highspy.kHighsInf, qt, len(idx), idx, np.append(grad, -1.0))

    # Phase 2: Flip integrality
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
    if best_int_ub is None:
        best_k = None
    best_milp_lb = lp_lb
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("mip_abs_gap", 0.9)

    rounds = 0
    while time.perf_counter() - t0 < time_lim_total:
        rem = max(0.5, time_lim_total - (time.perf_counter() - t0))
        h.setOptionValue("time_limit", min(rem, max(4.0, rem * 0.6)))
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
            if raw_val is not None and (best_int_ub is None or raw_val < best_int_ub):
                best_int_ub = raw_val
                best_k = k_int.copy()
            if best_int_ub is not None and np.isfinite(best_milp_lb) and best_milp_lb > -1e29:
                cur_global_dec = floor_bound_decimal(min(best_milp_lb, infeas_lb), 4)
                if (cur_global_dec - Decimal(int(best_int_ub) - 1)) >= Decimal("0.75") and (infeas_lb > best_int_ub):
                    break
            added = 0
            max_viol = 0.0
            for t in range(T):
                kt = k_int[t].astype(np.float64)
                qt = 0.5 * float(kt @ M_list[t] @ kt)
                grad = M_list[t] @ kt
                viol = qt - th_vec[t]
                if viol > max_viol:
                    max_viol = viol
                if viol > 0.05:
                    idx = np.append(np.arange(t * G, (t + 1) * G, dtype=np.int32), np.int32(num_k + num_d + t))
                    h.addRow(-highspy.kHighsInf, qt, len(idx), idx, np.append(grad, -1.0))
                    added += 1
            if verbose:
                print(
                    f"    rd={rounds} st={status} lb={best_milp_lb:.2f} ub={best_int_ub} "
                    f"max_viol={max_viol:.2f} added={added} t={time.perf_counter()-t0:.2f}s",
                    flush=True,
                )
            if added == 0 and status == highspy.HighsModelStatus.kOptimal:
                break
            if status != highspy.HighsModelStatus.kOptimal and added == 0:
                break
        else:
            break

    sec = time.perf_counter() - t0
    oa_lb_dec, cert_lb_dec = checked_oa_bounds(
        best_milp_lb, infeas_lb, best_int_ub, digits=4, known_ub=known_ub
    )
    cert_lb_floored = float(cert_lb_dec) if cert_lb_dec is not None else None
    lp_lb_floored = floor_bound(lp_lb, 4) if (np.isfinite(lp_lb) and lp_lb > -1e29) else None
    ceil_lb = int(math.ceil(cert_lb_dec)) if cert_lb_dec is not None else None
    closed = (
        best_int_ub is not None
        and cert_lb_dec is not None
        and (cert_lb_dec - Decimal(int(best_int_ub) - 1) >= Decimal("0.75"))
        and (infeas_lb > best_int_ub)
    )
    return {
        "n": n,
        "T": T,
        "lp_lb": lp_lb_floored,
        "oa_lb": float(oa_lb_dec) if oa_lb_dec is not None else None,
        "cert_lb": cert_lb_floored,
        "ceil_lb": ceil_lb,
        "raw_ub": best_int_ub,
        "infeas_lb": floor_bound(infeas_lb, 1),
        "closed": bool(closed),
        "bound_is_floored": True,
        "rounds": rounds,
        "sec": round(sec, 2),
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
        p = resolve_qs_path(QOBLIB, rel)
        r = solve_a050_exact_oa(p, time_lim_total=args.time_limit, threads=args.threads, verbose=True, known_ub=qob)
        gap = (
            100.0 * max(0.0, r["raw_ub"] - r["cert_lb"]) / max(1.0, abs(r["raw_ub"]))
            if r["cert_lb"] is not None and r["raw_ub"] is not None
            else float("nan")
        )
        tag = " *** CLOSED PROVED OPTIMAL!! ***" if r["closed"] else ""
        print(
            f"RESULT {os.path.basename(rel):40s} | LP={r['lp_lb']} | CERT_LB={r['cert_lb']} (ceil={r['ceil_lb']}) | "
            f"RAW_UB={str(r['raw_ub']) if r['raw_ub'] is not None else 'N/A':>8s} (QOB={qob:8d}, Gur1h={gur:10.1f}) | gap={gap:5.2f}% | rd={r['rounds']} | "
            f"{r['sec']:.2f}s{tag}",
            flush=True,
        )
