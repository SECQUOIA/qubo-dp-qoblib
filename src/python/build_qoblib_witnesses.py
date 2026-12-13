#!/usr/bin/env python3
"""
Builds and independently verifies complete QOBLIB witness packages:
  1. 06-portfolio a010 (all 64 instances, exact Twin-DP)
  2. 06-portfolio a050 (all 64 instances: 16 easy l0/l1e-06 + 8 newly proved l1e-05 + 40 open tightened dual bounds)
  3. 07-independentset (all 30 exact Bitset-DP instances, verified against raw .gph graphs)

Every exported .sol file is re-read from disk and independently verified in exact Python integer
arithmetic against the raw QOBLIB .qs.xz (or .gph) instance file.
"""
import argparse
import csv
import glob
import json
import lzma
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
RESULTS_DIR = str(REPO_ROOT / "results")
BIN_DIR = str(REPO_ROOT / "build")
QOBLIB = os.environ.get("QOBLIB_DIR", "")
OUT_ROOT = str(Path(os.environ.get("QOBLIB_OUT_DIR", REPO_ROOT / "build")) / "witnesses" / "qoblib")

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import certify_a050_8 as cert8
import sweep_a050_all48 as sw48
from portfolio_a050_common import parse_and_verify_a050_qubo


def normalize_portfolio_name(qs_basename: str) -> str:
    """Convert uqo_a010_t10_orig_b004_l1e-5.qs.xz or po_a010_... -> a010_t10_orig_b004_l1e-05."""
    stem = qs_basename
    if stem.endswith(".qs.xz"):
        stem = stem[:-6]
    elif stem.endswith(".qs"):
        stem = stem[:-3]
    if stem.startswith("uqo_"):
        stem = stem[4:]
    elif stem.startswith("po_"):
        stem = stem[3:]
    m = re.match(r"^(.*_l)([0-9eE.+\-]+)$", stem)
    if not m:
        raise ValueError(f"Unexpected portfolio name: {qs_basename}")
    prefix, lam_str = m.group(1), m.group(2)
    lam = float(lam_str)
    # Canonical lambda tokens matching QOBLIB witness manifests
    lam_map = {
        0.0: "0.0",
        1e-6: "1e-06",
        1e-5: "1e-05",
        5e-5: "5e-05",
        1e-4: "0.0001",
        5e-4: "0.0005",
        1e-3: "0.001",
        1e-2: "0.01",
    }
    best_k = min(lam_map.keys(), key=lambda k: abs(k - lam))
    if abs(best_k - lam) >= 1e-12:
        raise ValueError(f"Unmapped lambda {lam_str}")
    return prefix + lam_map[best_k]


def read_raw_qs_xz(path: str):
    offset = 0
    n = 0
    nnz_raw = 0
    entries = 0
    lin = {}
    quad = []
    min_abs = None
    max_abs = 0
    with lzma.open(path, "rt") as f:
        got_hdr = False
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                if "ObjectiveOffset" in s:
                    value = Decimal(s.split()[-1])
                    if not value.is_finite() or value != value.to_integral_value():
                        raise ValueError(f"Invalid ObjectiveOffset in {path}: {value}")
                    offset = int(value)
                continue
            toks = s.split()
            if not got_hdr:
                n, nnz_raw = map(int, toks)
                got_hdr = True
            else:
                entries += 1
                row, col, v = map(int, toks)
                i, j = row - 1, col - 1
                if not (0 <= i < n and 0 <= j < n):
                    raise ValueError(f"Malformed QUBO entry in {path}: {s}")
                if v == 0:
                    continue
                av = abs(v)
                if min_abs is None or av < min_abs:
                    min_abs = av
                if av > max_abs:
                    max_abs = av
                if i == j:
                    lin[i] = lin.get(i, 0) + v
                else:
                    quad.append((i, j, 2 * v))
    if not got_hdr or entries != nnz_raw:
        raise ValueError(f"QUBO entry count mismatch in {path}: declared {nnz_raw}, found {entries}")
    return n, nnz_raw, offset, lin, quad, (min_abs or 0), max_abs


def verify_qs_sol_file(qs_xz_path: str, sol_path: str) -> tuple[int, int, int, int, int]:
    """Re-read .sol from disk and evaluate raw .qs.xz QUBO in exact Python int."""
    n, nnz_raw, offset, lin, quad, min_abs, max_abs = read_raw_qs_xz(qs_xz_path)
    x: list[int | None] = [None] * n
    seen = 0
    with open(sol_path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            toks = s.split()
            if len(toks) != 2 or not toks[0].startswith("x#"):
                raise ValueError(f"Bad sol line at {sol_path}:{lineno}: {line!r}")
            idx = int(toks[0][2:]) - 1
            if toks[1] not in ("0", "1"):
                raise ValueError(f"Non-binary value at {sol_path}:{lineno}: {toks[1]!r}")
            val = int(toks[1])
            if not (0 <= idx < n):
                raise ValueError(f"Out-of-range variable index x#{idx + 1} at {sol_path}:{lineno} (n={n})")
            if x[idx] is not None:
                raise ValueError(f"Duplicate variable x#{idx + 1} at {sol_path}:{lineno}")
            x[idx] = val
            seen += 1
    if seen != n or any(v is None for v in x):
        raise ValueError(f"Missing variables in {sol_path}: got {seen}/{n}")
    val = offset
    for i, c in lin.items():
        if x[i]:
            val += c
    for i, j, q in quad:
        if x[i] and x[j]:
            val += q
    return val, n, nnz_raw, min_abs, max_abs


def reconstruct_a050_sol_from_k(qs_xz_path: str, k_mat, sol_path: str) -> None:
    """Recheck the model structure even when the OA result comes from a legacy cache."""
    inst = parse_and_verify_a050_qubo(qs_xz_path)
    x = inst.bits_from_k(np.asarray(k_mat))
    os.makedirs(os.path.dirname(sol_path), exist_ok=True)
    with open(sol_path, "w", encoding="utf-8") as f:
        for i, bit in enumerate(x, start=1):
            f.write(f"x#{i}  {bit}\n")


def require_a050_witness(record):
    """Stop before caching or formatting incomplete solver results."""
    for field in ("cert_lb", "raw_ub", "best_k", "infeas_lb"):
        if record.get(field) is None:
            raise ValueError(f"Missing {field} in a050 record for {record['rel']}")


def load_qoblib_portfolio_baselines(qoblib_root: str | None = None):
    """Load exact baseline best obj, status, and Gurobi optimality bound from QOBLIB (55384509a6).

    Live QOBLIB 06-portfolio/solutions/README.md marks only 22/128 instances ``optimal``
    (recorded in ``live_status``), whereas the 1-hour Gurobi 12.0.1 MIP baseline
    ``20250819_MIP_Schicker`` terminated within its 1e-4 MIPGap on 42/128 instances
    (``# Successful Runs > 0``: 26 a010 + 16 a050). Keep those two concepts distinct by
    deriving ``bqp_status`` from ``20250819_MIP_Schicker`` when present and ``live_status``
    from ``06-portfolio/solutions/README.md``.
    """
    root = qoblib_root or QOBLIB
    gur = {}
    for sub in ("20250819_MIP_Schicker", "20250819_Gurobi_Schicker"):
        for p in sorted(glob.glob(os.path.join(root, f"06-portfolio/submissions/{sub}/*/*/*_summary.csv"))):
            with open(p, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    nm = normalize_portfolio_name(row["Problem"].strip())
                    succ = int(float(row.get("# Successful Runs", 0) or 0))
                    gur[nm] = {
                        "gur_obj": float(row["Best Objective Value"]),
                        "gur_lb": float(row["Optimality Bound"]),
                        "gur_time": float(row["Total Runtime"]),
                        "gur_successful_runs": succ,
                    }
        if gur:
            break

    bqp = {}
    live_readme = os.path.join(root, "06-portfolio/solutions/README.md")
    legacy_bqp = os.path.join(root, "06-portfolio/solutions/bqp/README.md")
    if os.path.isfile(live_readme):
        with open(live_readme, encoding="utf-8") as f:
            for line in f:
                if not line.startswith("|") or "Instance" in line or "---" in line:
                    continue
                parts = [p.strip() for p in line.strip().strip("|").split("|")]
                if len(parts) < 3:
                    continue
                if not re.match(r"^(?:po_)?a\d+_t\d+_(?:orig|s\d+)_b\d+_l", parts[0]):
                    continue
                name = normalize_portfolio_name(parts[0])
                st_live = parts[2].lower()
                if name in gur:
                    bqp_status = "OPTIMAL" if gur[name]["gur_successful_runs"] > 0 else "TIME_LIMIT"
                else:
                    bqp_status = "OPTIMAL" if st_live == "optimal" else "TIME_LIMIT"
                bqp[name] = {
                    "bqp_obj": int(round(float(parts[1]))),
                    "bqp_status": bqp_status,
                    "live_status": st_live,
                }
    elif os.path.isfile(legacy_bqp):
        with open(legacy_bqp, encoding="utf-8") as f:
            for line in f:
                if not line.startswith("|") or "ObjVal" in line or "---" in line:
                    continue
                parts = [p.strip() for p in line.strip().strip("|").split("|")]
                if len(parts) < 7:
                    continue
                a, t, s, b, l, obj, st = parts[:7]
                s_tok = "orig" if s == "orig" else f"s{int(float(s)):02d}"
                lam = float(l)
                lam_map = {0.0: "0.0", 1e-6: "1e-06", 1e-5: "1e-05", 5e-5: "5e-05",
                           1e-4: "0.0001", 5e-4: "0.0005", 1e-3: "0.001", 1e-2: "0.01"}
                ltok = lam_map[min(lam_map, key=lambda k: abs(k - lam))]
                name = f"a{int(a):03d}_t{int(t):02d}_{s_tok}_b{int(b):03d}_l{ltok}"
                bqp[name] = {"bqp_obj": int(round(float(obj))), "bqp_status": st, "live_status": st.lower()}
    else:
        raise FileNotFoundError(f"Could not find 06-portfolio/solutions/README.md under {root}")

    return bqp, gur


def build_a010(bqp, gur):
    print("=== [1/3] Building & verifying all 64 a010 Twin-DP witnesses ===", flush=True)
    qs_dir = os.path.join(QOBLIB, "06-portfolio/models/unconstrained_quadratic_optimization/qs_files")
    files = sorted(glob.glob(os.path.join(qs_dir, "a010_*/*.qs.xz")))
    if len(files) != 64:
        raise ValueError(f"Expected 64 a010 .qs.xz files under {qs_dir}, found {len(files)}")
    sol_root = os.path.join(OUT_ROOT, "06-portfolio/a010")
    records = []
    dp_bin = os.path.join(BIN_DIR, "solve_portfolio_dp")
    if not os.path.isfile(dp_bin):
        raise FileNotFoundError(f"Missing binary {dp_bin}. Build it first with `make build/solve_portfolio_dp`.")
    t_total = 0.0
    for idx, fpath in enumerate(files):
        rel = os.path.relpath(fpath, qs_dir)
        group = os.path.dirname(rel)
        inst = normalize_portfolio_name(os.path.basename(fpath))
        sol_path = os.path.join(sol_root, group, f"{inst}_solution.sol")
        os.makedirs(os.path.dirname(sol_path), exist_ok=True)
        with tempfile.NamedTemporaryFile(suffix=".qs", delete=False) as tf:
            tmp_qs = tf.name
        try:
            with lzma.open(fpath, "rb") as src, open(tmp_qs, "wb") as dst:
                dst.write(src.read())
            out = subprocess.check_output([dp_bin, tmp_qs, sol_path], text=True).strip()
        finally:
            os.remove(tmp_qs)
        m_opt = re.search(r"opt=(-?\d+)", out)
        m_ms = re.search(r"ms=([0-9.]+)", out)
        m_T = re.search(r"T=(\d+)", out)
        m_S = re.search(r"S=(\d+)", out)
        m_chk = re.search(r"raw_chk=(\S+)", out)
        if not (m_opt and m_ms and m_T and m_S and m_chk and m_chk.group(1) == "EXACT" and "cert_global=PROVED" in out):
            raise ValueError(f"Missing exact DP certificate for {inst}: {out}")
        dp_opt = int(m_opt.group(1))
        ms = float(m_ms.group(1))
        t_total += ms / 1000.0

        # Exact spectral infeasibility-exclusion certificate directly from raw .qs.xz:
        # F(x) = F_nonpen(x) + P7 * sum_t pen_t(x_t). Using exact spectral bound on each period's
        # non-penalty Hessian + cross terms guarantees F_nonpen(x) + P7 >> dp_opt for all infeasible x!
        from scipy.linalg import eigvalsh
        n_v, nnz_raw, off_v, lin_v, quad_v, min_c, max_c = read_raw_qs_xz(fpath)
        adj_big = [[] for _ in range(n_v)]
        for ii, jj, qq in quad_v:
            if abs(qq) > 10**6:
                adj_big[ii].append(jj); adj_big[jj].append(ii)
        vis_b = [False] * n_v; blks = []
        for ii in range(n_v):
            if vis_b[ii]: continue
            comp = []; st_b = [ii]; vis_b[ii] = True
            while st_b:
                uu = st_b.pop(); comp.append(uu)
                for ww in adj_big[uu]:
                    if not vis_b[ww]: vis_b[ww] = True; st_b.append(ww)
            blks.append(sorted(comp))
        blks.sort(key=lambda bb: bb[0])
        T_v = len(blks); bsz = len(blks[0])
        bof = [-1] * n_v; sof = [-1] * n_v
        for tt, bb in enumerate(blks):
            for ss, uu in enumerate(bb): bof[uu] = tt; sof[uu] = ss
        P7 = 10_000_000; C_CASH = 10; B_MAX = 4
        ac2 = np.zeros(bsz, dtype=np.int64); ac3 = np.zeros(bsz, dtype=np.int64)
        for aa in range(10):
            for mm in range(3):
                ac2[6*aa + 2*mm] = 1; ac2[6*aa + 2*mm + 1] = -1
                ac3[6*aa + 2*mm] = 1; ac3[6*aa + 2*mm + 1] = 1
        for kk in range(4): ac2[60 + kk] = 1 << kk
        for kk in range(7): ac3[64 + kk] = 1 << kk
        pen_lin_b = P7 * (ac2**2 - 2*C_CASH*ac2 + ac3**2 - 2*B_MAX*ac3)
        pen_Q_b = 2 * P7 * (np.outer(ac2, ac2) + np.outer(ac3, ac3))
        np.fill_diagonal(pen_Q_b, 0)
        Q_blks = [np.zeros((bsz, bsz), dtype=np.int64) for _ in range(T_v)]
        cross_neg = 0
        for ii, jj, qq in quad_v:
            ti, tj = bof[ii], bof[jj]
            if ti == tj:
                si, sj = sof[ii], sof[jj]
                Q_blks[ti][si, sj] += qq; Q_blks[ti][sj, si] += qq
            else:
                if qq < 0: cross_neg += qq
        nonpen_lb_spec = float(off_v - T_v * P7 * (C_CASH**2 + B_MAX**2)) + float(cross_neg)
        for tt in range(T_v):
            nl = np.array([lin_v.get(blks[tt][ss], 0) for ss in range(bsz)], dtype=np.int64) - pen_lin_b
            nQ = (Q_blks[tt] - pen_Q_b).astype(np.float64)
            H = 0.5 * nQ.copy(); d_blk = np.zeros(bsz, dtype=np.float64)
            for aa in range(10):
                for par in (0, 1):
                    qself = nQ[6*aa + par, 6*aa + 2 + par]
                    for mm in range(3): d_blk[6*aa + 2*mm + par] = 0.5 * qself
            np.fill_diagonal(H, d_blk)
            nonpen_lb_spec += min(0.0, float(eigvalsh(H)[0])) * bsz + float(np.sum(np.minimum(0.0, nl.astype(np.float64) - d_blk)))
        infeas_lb_spec = nonpen_lb_spec + P7
        if not (infeas_lb_spec > dp_opt + 5_000_000):
            raise ValueError(f"Spectral infeas cert failed on {inst}: {infeas_lb_spec} vs {dp_opt}")

        # Independent exact Python raw .qs.xz verification from disk!
        ver_val, _, _, _, _ = verify_qs_sol_file(fpath, sol_path)
        if ver_val != dp_opt:
            raise ValueError(f"MISMATCH on {inst}: {ver_val} != {dp_opt}")
        b = bqp[inst]
        g = gur[inst]
        if b["bqp_status"] == "OPTIMAL":
            if ver_val != b["bqp_obj"]:
                raise ValueError(f"Conflict with OPTIMAL baseline on {inst}: {ver_val} vs {b['bqp_obj']}")
        else:
            if ver_val > b["bqp_obj"]:
                raise ValueError(f"Worse than open baseline on {inst}: {ver_val} vs {b['bqp_obj']}")

        records.append({
            "instance": inst,
            "group": group,
            "rel_qs": rel,
            "method": "Exact Twin-Count Layered DP + O(20|S|) L1 Distance Transform",
            "n_vars": n_v,
            "T": int(m_T.group(1)),
            "state_space": int(m_S.group(1)),
            "nnz_raw": nnz_raw,
            "coeff_min": min_c,
            "coeff_max": max_c,
            "best_obj": ver_val,
            "opt_bound": ver_val,
            "proved_optimal": True,
            "newly_closed": (b["bqp_status"] != "OPTIMAL"),
            "prev_status": b["bqp_status"],
            "prev_bqp_obj": b["bqp_obj"],
            "prev_gur_lb": g["gur_lb"],
            "prev_gur_time_s": g["gur_time"],
            "runtime_s": round(ms / 1000.0, 6),
            "sol_rel": os.path.relpath(sol_path, OUT_ROOT),
            "infeas_lb": round(infeas_lb_spec, 2),
        })
    print(f"  a010 DONE: 64/64 verified, newly_closed={sum(r['newly_closed'] for r in records)}, total_s={t_total:.3f}", flush=True)
    return records


def _load_a050_cache(path, expected_count):
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    by_name = {normalize_portfolio_name(os.path.basename(r["rel"])): r for r in rows}
    if len(rows) != expected_count or len(by_name) != expected_count:
        raise ValueError(f"Expected {expected_count} distinct a050 records in {path}")
    return by_name


def build_a050(bqp, gur):
    print("=== [2/3] Building & verifying all 64 a050 Spectral OA-MILP witnesses ===", flush=True)
    qs_dir = os.path.join(QOBLIB, "06-portfolio/models/unconstrained_quadratic_optimization/qs_files")
    all_a050 = sorted(glob.glob(os.path.join(qs_dir, "a050_*/*.qs.xz")))
    if len(all_a050) != 64:
        raise ValueError(f"Expected 64 a050 .qs.xz files under {qs_dir}, found {len(all_a050)}")

    # Load previously computed exact OA results for all 48 open instances + strict certs for the 8 closed l1e-05 instances
    by_inst_48 = _load_a050_cache(os.path.join(RESULTS_DIR, "a050_all48_exact_oa.json"), 48)
    by_inst_c8 = _load_a050_cache(os.path.join(RESULTS_DIR, "a050_8_strict_certs.json"), 8)
    models = {normalize_portfolio_name(os.path.basename(p)) for p in all_a050}
    if len(models) != 64 or not by_inst_c8.keys() <= by_inst_48.keys() <= models:
        raise ValueError("The a050 models, 48-instance sweep and eight strict certificates do not match")

    # Solve (or load cached) the 16 easy (l0 and l1e-6) a050 instances with certify_one
    easy16_cache = os.path.join(RESULTS_DIR, "a050_easy16_certs.json")
    easy16_rels = [os.path.relpath(p, qs_dir) for p in all_a050 if normalize_portfolio_name(os.path.basename(p)) not in by_inst_48]
    if len(easy16_rels) != 16:
        raise ValueError(f"Expected 16 easy a050, got {len(easy16_rels)}")
    if os.path.exists(easy16_cache):
        easy16_res = _load_a050_cache(easy16_cache, 16)
        print(f"    loaded cached easy16 ({len(easy16_res)})", flush=True)
    else:
        easy16_res = {}
        with ProcessPoolExecutor(max_workers=6) as ex:
            futs = {}
            for rel in easy16_rels:
                inst = normalize_portfolio_name(os.path.basename(rel))
                futs[ex.submit(cert8.certify_one, rel, bqp[inst]["bqp_obj"], gur[inst]["gur_lb"], 60.0, QOBLIB)] = inst
            for fut in as_completed(futs):
                r = fut.result()
                require_a050_witness(r)
                easy16_res[normalize_portfolio_name(os.path.basename(r["rel"]))] = r
                print(f"    easy16 {r['rel']}: ub={r['raw_ub']} cert_lb={r['cert_lb']:.3f} proved={r['strictly_proved']} s={r['sec']:.2f}", flush=True)
        with open(easy16_cache, "w", encoding="utf-8") as f:
            json.dump(list(easy16_res.values()), f, indent=2)

    open40_cache = os.path.join(RESULTS_DIR, "a050_open40_with_k.json")
    open40_rels = [
        os.path.relpath(p, qs_dir)
        for p in all_a050
        if (normalize_portfolio_name(os.path.basename(p)) in by_inst_48)
        and (normalize_portfolio_name(os.path.basename(p)) not in by_inst_c8)
    ]
    if len(open40_rels) != 40:
        raise ValueError(f"Expected 40 open a050, got {len(open40_rels)}")
    if os.path.exists(open40_cache):
        open40_res = _load_a050_cache(open40_cache, 40)
        print(f"    loaded cached open40 ({len(open40_res)})", flush=True)
    else:
        open40_res = {}
        jobs40 = []
        for rel in open40_rels:
            inst = normalize_portfolio_name(os.path.basename(rel))
            b = bqp[inst]
            g = gur[inst]
            lam = float(rel.split("_l")[1].replace(".qs.xz", ""))
            tlim = 35.0 if lam <= 0.0001 else 25.0
            jobs40.append((rel, b["bqp_obj"], b["bqp_status"], g["gur_lb"], None, tlim, 3, QOBLIB))
        with ProcessPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(sw48.solve_one, j): j[0] for j in jobs40}
            for fut in as_completed(futs):
                r = fut.result()
                require_a050_witness(r)
                open40_res[normalize_portfolio_name(os.path.basename(r["rel"]))] = r
                print(f"    open40 {r['name']:40s} ub={r['raw_ub']:8d} lb={r['cert_lb']:10.2f} gur_lb={r['gur_lb']:10.2f} beat={r['beats_gur_lb']} s={r['sec']:.1f}", flush=True)
        with open(open40_cache, "w", encoding="utf-8") as f:
            json.dump(list(open40_res.values()), f, indent=2)

    if easy16_res.keys() != models - by_inst_48.keys() or open40_res.keys() != by_inst_48.keys() - by_inst_c8.keys():
        raise ValueError("The a050 witness caches do not match the selected instances")
    sources = easy16_res | by_inst_c8 | open40_res
    sol_root = os.path.join(OUT_ROOT, "06-portfolio/a050")
    records = []
    for fpath in all_a050:
        rel = os.path.relpath(fpath, qs_dir)
        group = os.path.dirname(rel)
        inst = normalize_portfolio_name(os.path.basename(fpath))
        sol_path = os.path.join(sol_root, group, f"{inst}_solution.sol")
        b = bqp[inst]
        g = gur[inst]

        src = sources[inst]
        require_a050_witness(src)
        cert_lb = float(src["cert_lb"])
        proved = inst not in open40_res and src.get("strictly_proved") is True
        runtime_s = float(src["sec"])
        rounds = int(src["rounds"])
        infeas_lb = float(src["infeas_lb"])
        margin = src.get("margin_above_prev_int")
        bound_is_floored = src.get("bound_is_floored") is True

        reconstruct_a050_sol_from_k(fpath, src["best_k"], sol_path)
        ver_val, n_v, nnz_raw, min_c, max_c = verify_qs_sol_file(fpath, sol_path)
        if ver_val != src["raw_ub"]:
            raise ValueError(f"RAW mismatch on {inst}: {ver_val} vs {src['raw_ub']}")
        if not (infeas_lb > ver_val + 1e5):
            raise ValueError(f"Infeasibility exclusion failed on {inst}: {infeas_lb} vs {ver_val}")
        if b["bqp_status"] == "OPTIMAL" and ver_val != b["bqp_obj"]:
            raise ValueError(f"Baseline conflict on {inst}: {ver_val} vs {b['bqp_obj']}")
        if not np.isfinite(cert_lb) or cert_lb > min(ver_val, b["bqp_obj"]):
            raise ValueError(f"Invalid lower bound on {inst}: {cert_lb} exceeds a known incumbent")
        if proved:
            if cert_lb < ver_val - 0.25:
                raise ValueError(f"Insufficient strict cert margin on {inst}: {cert_lb} vs {ver_val}")
            opt_bound = float(ver_val)
        else:
            # Preserve source precision. The submission generator applies legacy guards once.
            opt_bound = cert_lb

        records.append({
            "instance": inst,
            "group": group,
            "rel_qs": rel,
            "method": "Exact Twin-Symmetry Spectral-Shift OA-MILP (HiGHS 1.14.0)",
            "n_vars": n_v,
            "T": int(src["T"]),
            "nnz_raw": nnz_raw,
            "coeff_min": min_c,
            "coeff_max": max_c,
            "best_obj": ver_val,
            "opt_bound": opt_bound,
            "raw_cert_lb": cert_lb,
            "infeas_lb": infeas_lb,
            "bound_is_floored": bound_is_floored,
            "strict_margin_above_prev_int": margin,
            "proved_optimal": proved,
            "newly_closed": (proved and b["bqp_status"] != "OPTIMAL"),
            "beats_gur_lb": (opt_bound > g["gur_lb"] + 1e-6),
            "prev_status": b["bqp_status"],
            "prev_bqp_obj": b["bqp_obj"],
            "prev_gur_lb": g["gur_lb"],
            "prev_gur_time_s": g["gur_time"],
            "oa_rounds": rounds,
            "runtime_s": round(runtime_s, 4),
            "sol_rel": os.path.relpath(sol_path, OUT_ROOT),
        })

    n_proved = sum(r["proved_optimal"] for r in records)
    n_new = sum(r["newly_closed"] for r in records)
    n_beat_lb = sum(r["beats_gur_lb"] for r in records if r["prev_status"] != "OPTIMAL")
    print(f"  a050 DONE: 64/64 verified, proved={n_proved}/64, newly_closed={n_new}, open_beat_gur_lb={n_beat_lb}/48", flush=True)
    return records


def verify_mis_gph_sol(gph_path: str, sol_path: str) -> tuple[int, int, int]:
    """Independently verify .sol against raw DIMACS .gph graph file."""
    n = 0
    edges = []
    with open(gph_path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("c"):
                continue
            toks = s.split()
            if toks[0] == "p":
                n = int(toks[2])
            elif toks[0] == "e":
                u, v = int(toks[1]) - 1, int(toks[2]) - 1
                edges.append((u, v))
    x: list[int | None] = [None] * n
    seen = 0
    with open(sol_path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            toks = s.split()
            if len(toks) != 2 or not toks[0].startswith("x#"):
                raise ValueError(f"Bad MIS sol line at {sol_path}:{lineno}: {line!r}")
            idx = int(toks[0][2:]) - 1
            if toks[1] not in ("0", "1"):
                raise ValueError(f"Non-binary MIS value at {sol_path}:{lineno}: {toks[1]!r}")
            val = int(toks[1])
            if not (0 <= idx < n):
                raise ValueError(f"Out-of-range MIS index x#{idx + 1} at {sol_path}:{lineno} (n={n})")
            if x[idx] is not None:
                raise ValueError(f"Duplicate MIS variable x#{idx + 1} at {sol_path}:{lineno}")
            x[idx] = val
            seen += 1
    if seen != n or any(v is None for v in x):
        raise ValueError(f"Missing MIS variables in {sol_path}: got {seen}/{n}")
    for u, v in edges:
        if x[u] == 1 and x[v] == 1:
            raise ValueError(f"Edge conflict ({u+1},{v+1}) in {sol_path}")
    return sum(int(v) for v in x), n, len(edges)


def build_mis():
    print("=== [3/3] Building & verifying exact 07-independentset Bitset-DP witnesses ===", flush=True)
    qs_dir = os.path.join(QOBLIB, "07-independentset/models/binary_unconstrained/qs_files")
    if not os.path.isdir(qs_dir):
        qs_dir = os.path.join(QOBLIB, "07-independentset/models/qubo")
    gph_dir = os.path.join(QOBLIB, "07-independentset/instances")
    files = sorted(glob.glob(os.path.join(qs_dir, "*.qs.xz")))
    sol_root = os.path.join(OUT_ROOT, "07-independentset")
    os.makedirs(sol_root, exist_ok=True)
    dp_bin = os.path.join(BIN_DIR, "bitset_dp_mis")
    if not os.path.isfile(dp_bin):
        raise FileNotFoundError(f"Missing binary {dp_bin}. Build it first with `make build/bitset_dp_mis`.")

    # Also read QOBLIB Gurobi baselines for 07-independentset
    gur_mis = {}
    for sub in ("20250715_MIP_Schicker", "20250715_Gurobi_Schicker"):
        for p in glob.glob(os.path.join(QOBLIB, f"07-independentset/submissions/{sub}/*/*_summary.csv")):
            with open(p, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    gur_mis[row["Problem"].strip()] = {
                        "gur_obj": float(row["Best Objective Value"]),
                        "gur_ub": float(row["Optimality Bound"]),
                        "gur_time": float(row["Total Runtime"]),
                    }
        if gur_mis:
            break

    records = []
    for fpath in files:
        inst = os.path.basename(fpath)[:-6]  # strip .qs.xz
        gph_path = os.path.join(gph_dir, f"{inst}.gph")
        # Quick header check for n <= 256
        with lzma.open(fpath, "rt") as f:
            n_hdr = None
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                n_hdr = int(s.split()[0])
                break
        if n_hdr is None or n_hdr > 256:
            continue
        sol_path = os.path.join(sol_root, f"{inst}_solution.sol")
        with tempfile.NamedTemporaryFile(suffix=".qs", delete=False) as tf:
            tmp_qs = tf.name
        try:
            with lzma.open(fpath, "rb") as src, open(tmp_qs, "wb") as dst:
                dst.write(src.read())
            out = subprocess.check_output([dp_bin, tmp_qs, "2000000", "deg", sol_path], text=True).strip()
        finally:
            os.remove(tmp_qs)
        m_sol = re.search(r"solved=(\d+)", out)
        m_opt = re.search(r"opt_or_best=(\d+)", out)
        m_ub = re.search(r"final_UB=(\d+)", out)
        m_pk = re.search(r"peak_states=(\d+)", out)
        m_ms = re.search(r"ms=([0-9.]+)", out)
        solved = int(m_sol.group(1)) == 1
        opt = int(m_opt.group(1))
        ub = int(m_ub.group(1))
        ms = float(m_ms.group(1))

        if not solved:
            os.remove(sol_path)
            continue

        ver_sz, n_g, m_g = verify_mis_gph_sol(gph_path, sol_path)
        if ver_sz != opt or ub != opt:
            raise ValueError(f"MIS verification mismatch on {inst}: ver_sz={ver_sz}, opt={opt}, ub={ub}")
        g = gur_mis.get(inst, {})
        if g and abs(g["gur_obj"] - g["gur_ub"]) < 1e-6:
            if ver_sz != int(round(g["gur_obj"])):
                raise ValueError(f"MIS mismatch on {inst}: {ver_sz} vs {g['gur_obj']}")

        records.append({
            "instance": inst,
            "n_vars": n_g,
            "m_edges": m_g,
            "best_obj": ver_sz,
            "opt_bound": ver_sz,
            "proved_optimal": True,
            "peak_states": int(m_pk.group(1)),
            "runtime_s": round(ms / 1000.0, 6),
            "prev_gur_time_s": g.get("gur_time"),
            "sol_rel": os.path.relpath(sol_path, OUT_ROOT),
        })
    print(f"  07-independentset DONE: {len(records)} exact instances verified against raw .gph", flush=True)
    return records


def compute_manifest_summary(a010: list[dict], a050: list[dict], mis: list[dict], bqp: dict) -> dict:
    """Compute full summary block matching witnesses/qoblib/qoblib_witness_manifest.json."""
    all_port = a010 + a050
    live_opt = sum(1 for r in all_port if bqp.get(r["instance"], {}).get("live_status") == "optimal")
    live_newly_proved = sum(
        1 for r in all_port if r["proved_optimal"] and bqp.get(r["instance"], {}).get("live_status") != "optimal"
    )
    a010_margins = [float(r["infeas_lb"]) - float(r["best_obj"]) for r in a010]
    a050_margins = [float(r["infeas_lb"]) - float(r["best_obj"]) for r in a050]
    return {
        "portfolio_total": len(all_port),
        "portfolio_a010_proved": sum(r["proved_optimal"] for r in a010),
        "portfolio_a010_newly_closed": sum(r["newly_closed"] for r in a010),
        "portfolio_a050_proved": sum(r["proved_optimal"] for r in a050),
        "portfolio_a050_newly_closed": sum(r["newly_closed"] for r in a050),
        "portfolio_total_newly_closed": sum(r["newly_closed"] for r in a010) + sum(r["newly_closed"] for r in a050),
        "portfolio_a050_open_beat_gur_lb": sum(r["beats_gur_lb"] for r in a050 if r["prev_status"] != "OPTIMAL"),
        "independentset_exact_proved": len(mis),
        "portfolio_live_solutions_optimal": live_opt,
        "portfolio_live_solutions_newly_proved": live_newly_proved,
        "portfolio_a010_infeas_margin_min": round(min(a010_margins), 1) if a010_margins else None,
        "portfolio_a010_infeas_margin_max": round(max(a010_margins), 1) if a010_margins else None,
        "portfolio_a050_infeas_margin_min": round(min(a050_margins), 1) if a050_margins else None,
        "portfolio_a050_infeas_margin_max": round(max(a050_margins), 1) if a050_margins else None,
    }


def main():
    global QOBLIB, OUT_ROOT, RESULTS_DIR, BIN_DIR
    ap = argparse.ArgumentParser(description="Build and verify QOBLIB 06-portfolio and 07-independentset witness packages.")
    ap.add_argument("--qoblib-dir", default=os.environ.get("QOBLIB_DIR"), required=not bool(os.environ.get("QOBLIB_DIR")), help="Path to local QOBLIB checkout")
    ap.add_argument("--out-root", default=OUT_ROOT, help="Output witness directory (default: %(default)s)")
    ap.add_argument("--results-dir", default=str(REPO_ROOT / "results"), help="Directory containing cached a050 JSON results")
    ap.add_argument("--bin-dir", default=str(REPO_ROOT / "build"), help="Directory containing compiled C++ binaries")
    args = ap.parse_args()

    QOBLIB = args.qoblib_dir
    sw48.QOBLIB = args.qoblib_dir
    OUT_ROOT = args.out_root
    RESULTS_DIR = args.results_dir
    BIN_DIR = args.bin_dir
    os.makedirs(OUT_ROOT, exist_ok=True)

    bqp, gur = load_qoblib_portfolio_baselines(QOBLIB)
    a010 = build_a010(bqp, gur)
    a050 = build_a050(bqp, gur)
    mis = build_mis()
    manifest = {
        "portfolio_a010": a010,
        "portfolio_a050": a050,
        "independentset_exact": mis,
        "summary": compute_manifest_summary(a010, a050, mis, bqp),
    }
    out_manifest = os.path.join(OUT_ROOT, "qoblib_witness_manifest.json")
    with open(out_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("\nSUMMARY:", json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()
