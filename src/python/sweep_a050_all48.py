import argparse
import csv
from decimal import Decimal
import glob
import json
import math
import os
from pathlib import Path
import re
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
SCR = os.environ.get("RESULTS_DIR", str(REPO_ROOT / "results"))
OUT_DIR = os.environ.get("QOBLIB_OUT_DIR", SCR)


def resolve_portfolio_qs_path(qoblib_root: str, rel: str) -> str:
    return resolve_qs_path(qoblib_root, rel)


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


def open_a050_jobs(qoblib_root, threads):
    bqp, uqo, gur = load_portfolio_baselines(qoblib_root)
    qs_root = os.path.join(qoblib_root, "06-portfolio/models/unconstrained_quadratic_optimization/qs_files")
    files = sorted(glob.glob(os.path.join(qs_root, "a050_*/*.qs.xz")))
    jobs = []
    seen = set()
    for full in files:
        rel = os.path.relpath(full, qs_root)
        ps = os.path.basename(full).replace(".qs.xz", "").split("_")
        t = int(ps[2][1:])
        s = "orig" if ps[3] == "orig" else f"{int(ps[3][1:])}.0"
        lam = float(ps[5][1:])
        key = (50, t, s, int(ps[4][1:]), lam)
        if key in seen:
            raise ValueError(f"Duplicate a050 model for {rel}")
        seen.add(key)
        if key not in bqp:
            raise ValueError(f"Missing portfolio baseline for {rel}")
        b_obj, b_st = bqp[key]
        if b_st == "OPTIMAL":
            continue  # Only sweep the 48 OPEN instances!
        tlim = 55.0 if lam <= 0.0001 else 25.0
        jobs.append((rel, b_obj, b_st, gur.get(key), uqo.get(key), tlim, threads, qoblib_root))

    if len(seen) != 64 or len(jobs) != 48:
        raise ValueError(f"Expected 64 a050 models and 48 open instances, found {len(seen)} and {len(jobs)}")
    jobs.sort(key=lambda x: (float(x[0].split("_l")[1].replace(".qs.xz", "")), x[0]))
    return jobs


def solve_one(args):
    if len(args) == 8:
        rel, bqp_obj, bqp_st, gur_lb, uqo_best, tlim_total, threads, qoblib_root = args
    else:
        rel, bqp_obj, bqp_st, gur_lb, uqo_best, tlim_total, threads = args
        qoblib_root = QOBLIB or os.environ.get("QOBLIB_DIR", "")
    path = resolve_qs_path(qoblib_root, rel)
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
    if best_int_ub is None:
        best_k = None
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
            if raw_val is not None and (best_int_ub is None or raw_val < best_int_ub):
                best_int_ub = raw_val
                best_k = k_int.copy()
            if best_int_ub is not None and np.isfinite(best_milp_lb) and best_milp_lb > -1e29:
                cur_global_dec = floor_bound_decimal(min(best_milp_lb, infeas_lb), 2)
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
    qob_best = min((v for v in (bqp_obj, -uqo_best if uqo_best is not None else None) if v is not None), default=None)
    oa_lb_dec, cert_lb_dec = checked_oa_bounds(
        best_milp_lb, infeas_lb, best_int_ub, digits=2, known_ub=qob_best
    )
    cert_lb_floored = float(cert_lb_dec) if cert_lb_dec is not None else None
    lp_lb_floored = floor_bound(lp_lb, 2) if (np.isfinite(lp_lb) and lp_lb > -1e29) else None
    ceil_lb = int(math.ceil(cert_lb_dec)) if cert_lb_dec is not None else None
    closed = (
        best_int_ub is not None
        and cert_lb_dec is not None
        and (cert_lb_dec - Decimal(int(best_int_ub) - 1) >= Decimal("0.75"))
        and (infeas_lb > best_int_ub)
    )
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
        "raw_ub": best_int_ub,
        "infeas_lb": floor_bound(infeas_lb, 1),
        "closed": bool(closed),
        "closed_with_qob": bool(closed_with_qob),
        "bound_is_floored": True,
        "beats_qob_primal": best_int_ub is not None and qob_best is not None and best_int_ub < qob_best,
        "beats_gur_lb": bool(cert_lb_floored is not None and cert_lb_floored > gur_lb + 1e-3)
        if gur_lb is not None
        else False,
        "rounds": rounds,
        "sec": round(sec, 2),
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

    jobs = open_a050_jobs(QOBLIB, cli_args.threads)
    print(f"Launching parallel Exact-Spectral OA-MILP sweep on ALL {len(jobs)} OPEN a050_b020 instances ({cli_args.workers} workers x {cli_args.threads} threads)...", flush=True)
    results = []
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=cli_args.workers) as ex:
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
    os.makedirs(os.path.dirname(os.path.abspath(cli_args.out_json)), exist_ok=True)
    with open(cli_args.out_json, "w", encoding="utf-8") as f:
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
