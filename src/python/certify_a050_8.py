import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import highspy
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from portfolio_a050_common import (  # noqa: E402
    VALID_MIP_DUAL_STATUSES,
    checked_oa_bounds,
    floor_bound,
    floor_bound_decimal,
    parse_and_verify_a050_qubo,
    resolve_qs_path,
)

QOBLIB = os.environ.get("QOBLIB_DIR", "")
OUT_DIR = os.environ.get("QOBLIB_OUT_DIR", str(REPO_ROOT / "build"))


# Certify LB > UB - 0.25 (at least 0.75-unit margin above UB - 1) using mip_abs_gap=0.15.
def certify_one(rel, qob_obj, gur_lb, tlim=120.0, qoblib_root=None, *, qoblib_dir=None, threads=4):
    # Verify raw-QUBO structure and run OA-MILP with mip_abs_gap=0.15 and strict -0.25 margin check.
    root = qoblib_dir or qoblib_root or QOBLIB or os.environ.get("QOBLIB_DIR", "")
    path = resolve_qs_path(root, rel)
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
    h.setOptionValue("threads", int(threads))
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

    t_solve = time.perf_counter()
    k_smooth = None
    best_qp = 1e30
    lp_lb = -1e30
    for _ in range(80):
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
        if best_qp - lp_lb < 0.5 or float(np.max(true_q - th_vec)) < 0.1:
            break
        for pt in (k_vec, k_smooth):
            for t in range(T):
                kt = pt[t]
                qt = 0.5 * float(kt @ M_list[t] @ kt)
                grad = M_list[t] @ kt
                if float(np.dot(grad, k_vec[t])) - qt - th_vec[t] > 0.05:
                    idx = np.append(np.arange(t * G, (t + 1) * G, dtype=np.int32), np.int32(num_k + num_d + t))
                    h.addRow(-highspy.kHighsInf, qt, len(idx), idx, np.append(grad, -1.0))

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
    rounds = 0
    schedule = [(0.002, 3.0), (0.0005, 5.0)]
    while time.perf_counter() - t_solve < tlim - 0.5:
        rem = tlim - (time.perf_counter() - t_solve)
        if rounds < len(schedule):
            rgap, rlim = schedule[rounds]
            h.setOptionValue("mip_rel_gap", rgap)
            h.setOptionValue("mip_abs_gap", 0.15)
            h.setOptionValue("time_limit", min(rem, rlim))
        else:
            h.setOptionValue("mip_rel_gap", 0.0)
            h.setOptionValue("mip_abs_gap", 0.15)
            h.setOptionValue("time_limit", min(rem, max(10.0, rem * 0.7)))
        h.run()
        rounds += 1
        info = h.getInfo()
        status = h.getModelStatus()
        if status in VALID_MIP_DUAL_STATUSES:
            cur_lb = float(info.mip_dual_bound) + const_term
            if np.isfinite(cur_lb) and cur_lb > best_milp_lb:
                best_milp_lb = cur_lb
        sol = np.array(h.getSolution().col_value, dtype=np.float64)
        if len(sol) != ncols:
            break
        k_int = np.rint(sol[:num_k]).astype(int).reshape(T, G)
        th_vec = sol[num_k + num_d : num_k + num_d + T]
        raw_val = inst.eval_raw_from_k(k_int, raise_on_infeasible=False)
        if raw_val is not None and (best_int_ub is None or raw_val < best_int_ub):
            best_int_ub = raw_val
            best_k = k_int.copy()
        # Require STRICT margin on global QUBO bound min(best_milp_lb, infeas_lb):
        # floored global LB must exceed best_int_ub - 1 by at least 0.75 units.
        if best_int_ub is not None and np.isfinite(best_milp_lb) and best_milp_lb > -1e29:
            cur_global_dec = floor_bound_decimal(min(best_milp_lb, infeas_lb), 4)
            if (cur_global_dec - Decimal(int(best_int_ub) - 1)) >= Decimal("0.75") and (infeas_lb > best_int_ub + 1e6):
                break
        added = 0
        for t in range(T):
            kt = k_int[t].astype(np.float64)
            qt = 0.5 * float(kt @ M_list[t] @ kt)
            grad = M_list[t] @ kt
            if qt - th_vec[t] > 0.02:
                idx = np.append(np.arange(t * G, (t + 1) * G, dtype=np.int32), np.int32(num_k + num_d + t))
                h.addRow(-highspy.kHighsInf, qt, len(idx), idx, np.append(grad, -1.0))
                added += 1
        if added == 0 and status == highspy.HighsModelStatus.kOptimal and rounds > len(schedule):
            break
        if added == 0 and rounds <= len(schedule):
            rounds = len(schedule)

    sec = time.perf_counter() - t0
    oa_lb_dec, global_lb_dec = checked_oa_bounds(
        best_milp_lb, infeas_lb, best_int_ub, digits=4, known_ub=qob_obj
    )
    cert_lb_floored = float(global_lb_dec) if global_lb_dec is not None else None
    margin_dec = global_lb_dec - (best_int_ub - 1) if global_lb_dec is not None and best_int_ub is not None else None
    strictly_proved = (
        margin_dec is not None
        and (margin_dec >= Decimal("0.75"))
        and (infeas_lb > best_int_ub + 1e6)
    )
    return {
        "rel": rel,
        "name": os.path.basename(rel),
        "n": n,
        "T": T,
        "cert_lb": cert_lb_floored,
        "oa_lb": float(oa_lb_dec) if oa_lb_dec is not None else None,
        "raw_ub": best_int_ub,
        "qob_obj": qob_obj,
        "gur_lb": gur_lb,
        "infeas_lb": floor_bound(infeas_lb, 1),
        "margin_above_prev_int": float(margin_dec) if margin_dec is not None else None,
        "strictly_proved": bool(strictly_proved),
        "bound_is_floored": True,
        "rounds": rounds,
        "sec": round(sec, 2),
        "best_k": best_k.tolist() if best_k is not None else None,
    }


def format_cert_summary_line(r: dict) -> str:
    lb_str = f"{r['cert_lb']:11.4f}" if r.get("cert_lb") is not None else f"{'N/A':>11s}"
    margin_val = r.get("margin_above_prev_int")
    margin_str = f"{margin_val:+.4f}" if margin_val is not None else "N/A"
    qob_str = f"{r['qob_obj']:8d}" if r.get("qob_obj") is not None else f"{'N/A':>8s}"
    return (
        f"  CERT {r['name']:40s} | n={r['n']} | LB={lb_str} | "
        f"RAW_UB={str(r['raw_ub']) if r['raw_ub'] is not None else 'N/A':>8s} (QOB={qob_str}) | "
        f"margin_vs_(opt-1)={margin_str} | "
        f"infeas_lb={r['infeas_lb']/1e6:+.2f}M | strict={r['strictly_proved']} | {r['sec']:.1f}s"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Strict 0.75-unit-margin certification of the 8 l=1e-5 open a050 instances.")
    ap.add_argument("--qoblib-dir", default=os.environ.get("QOBLIB_DIR"), required=not bool(os.environ.get("QOBLIB_DIR")), help="Path to local QOBLIB checkout")
    ap.add_argument("--out-json", default=os.path.join(OUT_DIR, "a050_8_strict_certs.json"), help="Output JSON path (default: %(default)s)")
    ap.add_argument("--time-limit", type=float, default=120.0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    QOBLIB = args.qoblib_dir

    targets = [
        ("a050_t10_orig_b020/uqo_a050_t10_orig_b020_l1e-5.qs.xz", -478956, -486617.2),
        ("a050_t10_s00_b020/uqo_a050_t10_s00_b020_l1e-5.qs.xz", -484396, -525581.7),
        ("a050_t10_s01_b020/uqo_a050_t10_s01_b020_l1e-5.qs.xz", -402742, -423770.9),
        ("a050_t10_s02_b020/uqo_a050_t10_s02_b020_l1e-5.qs.xz", -594866, -608187.5),
        ("a050_t15_orig_b020/uqo_a050_t15_orig_b020_l1e-5.qs.xz", -736833, -736919.0),
        ("a050_t15_s00_b020/uqo_a050_t15_s00_b020_l1e-5.qs.xz", -819899, -887265.4),
        ("a050_t15_s01_b020/uqo_a050_t15_s01_b020_l1e-5.qs.xz", -626762, -677225.0),
        ("a050_t15_s02_b020/uqo_a050_t15_s02_b020_l1e-5.qs.xz", -830838, -833108.3),
    ]
    print("Strict 0.75-unit-margin certification of ALL 8 l=1e-5 open a050 instances...", flush=True)
    out = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(certify_one, r, q, g, args.time_limit, args.qoblib_dir) for r, q, g in targets]
        for fut in as_completed(futs):
            r = fut.result()
            out.append(r)
            print(format_cert_summary_line(r), flush=True)
    out.sort(key=lambda x: x["name"])
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"STRICTLY PROVED: {sum(1 for r in out if r['strictly_proved'])} / 8", flush=True)
