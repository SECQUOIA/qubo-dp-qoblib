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
from decimal import Decimal, ROUND_FLOOR

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
RESULTS_DIR = str(REPO_ROOT / "results")
BIN_DIR = str(REPO_ROOT / "build")
QOBLIB = os.environ.get("QOBLIB_DIR", "")
OUT_ROOT = str(REPO_ROOT / "witnesses" / "qoblib")

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import certify_a050_8 as cert8
import sweep_a050_all48 as sw48


def _floor_bound_float(val: float, digits: int) -> float:
    q = Decimal(10) ** (-digits)
    return float(Decimal(val).quantize(q, rounding=ROUND_FLOOR))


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
                    offset = int(round(float(s.split()[-1])))
                continue
            toks = s.split()
            if not got_hdr:
                n = int(toks[0])
                nnz_raw = int(toks[1])
                got_hdr = True
            else:
                i, j, v = int(toks[0]) - 1, int(toks[1]) - 1, int(toks[2])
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


def reconstruct_a050_sol_from_k(qs_xz_path: str, k_mat, sol_path: str) -> int:
    """Reconstruct exact binary .qs vector x from T x 100 occupancy matrix k_mat, write .sol, verify."""
    n, _, offset, lin_d, quad, _, _ = read_raw_qs_xz(qs_xz_path)
    adj_big = [[] for _ in range(n)]
    for i, j, q in quad:
        if abs(q) > 10**6:
            adj_big[i].append(j)
            adj_big[j].append(i)
    vis = [False] * n
    blocks = []
    for i in range(n):
        if vis[i]:
            continue
        comp = []
        st = [i]
        vis[i] = True
        while st:
            u = st.pop()
            comp.append(u)
            for w in adj_big[u]:
                if not vis[w]:
                    vis[w] = True
                    st.append(w)
        blocks.append(sorted(comp))
    blocks.sort(key=lambda b: b[0])
    T = len(blocks)
    bsz = len(blocks[0])
    blk_of = [-1] * n
    slot_of = [-1] * n
    for t, blk in enumerate(blocks):
        for s, u in enumerate(blk):
            blk_of[u] = t
            slot_of[u] = s
    Q_blk0 = {}
    for i, j, q in quad:
        if blk_of[i] == 0 and blk_of[j] == 0:
            si, sj = slot_of[i], slot_of[j]
            Q_blk0[(si, sj)] = Q_blk0.get((si, sj), 0) + q
            Q_blk0[(sj, si)] = Q_blk0.get((sj, si), 0) + q
    P7 = 10_000_000
    y_slots = []
    s2_slots = []
    for s in range(300, bsz):
        q0 = Q_blk0.get((0, s), 0)
        q1 = Q_blk0.get((1, s), 0)
        if q0 > 0 and q1 < 0:
            y_slots.append((s, int(round(q0 / (2 * P7)))))
        elif q0 > 0 and q1 > 0:
            s2_slots.append((s, int(round(q0 / (2 * P7)))))
    lin0_y = lin_d.get(blocks[0][y_slots[0][0]], 0)
    lin0_s2 = lin_d.get(blocks[0][s2_slots[0][0]], 0)
    C_CASH = int(round((1 - round(lin0_y / P7)) / 2))
    B_MAX = int(round((1 - round(lin0_s2 / P7)) / 2))

    x = [0] * n
    G = 100
    for t in range(T):
        blk = blocks[t]
        sum_k = 0
        net_pos = 0
        for g in range(G):
            kg = int(k_mat[t][g])
            sum_k += kg
            net_pos += kg if (g % 2 == 0) else -kg
            a, par = g // 2, g % 2
            for m in range(kg):
                x[blk[6 * a + 2 * m + par]] = 1
        yv = C_CASH - net_pos
        s2v = B_MAX - sum_k
        if not (0 <= yv <= sum(w for _, w in y_slots)):
            raise ValueError(f"Cash slack out of range at period {t}: yv={yv}")
        if not (0 <= s2v <= sum(w for _, w in s2_slots)):
            raise ValueError(f"Cardinality slack out of range at period {t}: s2v={s2v}")
        for s, w in y_slots:
            if yv & w:
                x[blk[s]] = 1
        for s, w in s2_slots:
            if s2v & w:
                x[blk[s]] = 1

    os.makedirs(os.path.dirname(sol_path), exist_ok=True)
    with open(sol_path, "w") as f:
        for i in range(n):
            f.write(f"x#{i + 1}  {x[i]}\n")

    val, _, _, _, _ = verify_qs_sol_file(qs_xz_path, sol_path)
    return val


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
        m_n = re.search(r"n=(\d+)", out)
        m_T = re.search(r"T=(\d+)", out)
        m_S = re.search(r"S=(\d+)", out)
        m_chk = re.search(r"raw_chk=(\S+)", out)
        m_wblk = re.search(r"worst_blk_nonpen_lb=(-?\d+)", out)
        assert m_opt and m_ms and m_chk and m_chk.group(1) == "EXACT", f"Unexpected output: {out}"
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


def build_a050(bqp, gur):
    print("=== [2/3] Building & verifying all 64 a050 Spectral OA-MILP witnesses ===", flush=True)
    qs_dir = os.path.join(QOBLIB, "06-portfolio/models/unconstrained_quadratic_optimization/qs_files")
    all_a050 = sorted(glob.glob(os.path.join(qs_dir, "a050_*/*.qs.xz")))
    if len(all_a050) != 64:
        raise ValueError(f"Expected 64 a050 .qs.xz files under {qs_dir}, found {len(all_a050)}")

    # Load previously computed exact OA results for all 48 open instances + strict certs for the 8 closed l1e-05 instances
    open48_raw = json.load(open(os.path.join(RESULTS_DIR, "a050_all48_exact_oa.json"), encoding="utf-8"))
    cert8_raw = json.load(open(os.path.join(RESULTS_DIR, "a050_8_strict_certs.json"), encoding="utf-8"))
    by_inst_48 = {normalize_portfolio_name(os.path.basename(r["rel"])): r for r in open48_raw}
    by_inst_c8 = {normalize_portfolio_name(os.path.basename(r["rel"])): r for r in cert8_raw}

    # Solve (or load cached) the 16 easy (l0 and l1e-6) a050 instances with certify_one
    easy16_cache = os.path.join(RESULTS_DIR, "a050_easy16_certs.json")
    easy16_rels = [os.path.relpath(p, qs_dir) for p in all_a050 if normalize_portfolio_name(os.path.basename(p)) not in by_inst_48]
    if len(easy16_rels) != 16:
        raise ValueError(f"Expected 16 easy a050, got {len(easy16_rels)}")
    if os.path.exists(easy16_cache):
        easy16_res = {normalize_portfolio_name(os.path.basename(r["rel"])): r for r in json.load(open(easy16_cache, encoding="utf-8"))}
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
        open40_res = {normalize_portfolio_name(os.path.basename(r["rel"])): r for r in json.load(open(open40_cache, encoding="utf-8"))}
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
                open40_res[normalize_portfolio_name(os.path.basename(r["rel"]))] = r
                lb_s = f"{r['cert_lb']:10.2f}" if r.get("cert_lb") is not None else "       N/A"
                print(f"    open40 {r['name']:40s} ub={r['raw_ub']:8d} lb={lb_s} gur_lb={r['gur_lb']:10.2f} beat={r['beats_gur_lb']} s={r['sec']:.1f}", flush=True)
        with open(open40_cache, "w", encoding="utf-8") as f:
            json.dump(list(open40_res.values()), f, indent=2)

    sol_root = os.path.join(OUT_ROOT, "06-portfolio/a050")
    records = []
    for fpath in all_a050:
        rel = os.path.relpath(fpath, qs_dir)
        group = os.path.dirname(rel)
        inst = normalize_portfolio_name(os.path.basename(fpath))
        sol_path = os.path.join(sol_root, group, f"{inst}_solution.sol")
        b = bqp[inst]
        g = gur[inst]

        if inst in easy16_res:
            src = easy16_res[inst]
            k_mat = src["best_k"]
            if src.get("cert_lb") is None:
                raise ValueError(f"Missing cert_lb in easy16 record for {inst}")
            cert_lb = float(src["cert_lb"])
            proved = bool(src["strictly_proved"])
            runtime_s = float(src["sec"])
            rounds = int(src["rounds"])
            infeas_lb = float(src["infeas_lb"])
            margin = float(src["margin_above_prev_int"]) if src.get("margin_above_prev_int") is not None else None
            bound_is_floored = bool(src.get("bound_is_floored", False))
        elif inst in by_inst_c8:
            src = by_inst_c8[inst]
            k_mat = src["best_k"]
            if src.get("cert_lb") is None:
                raise ValueError(f"Missing cert_lb in strict cert8 record for {inst}")
            cert_lb = float(src["cert_lb"])
            proved = bool(src["strictly_proved"])
            runtime_s = float(src["sec"])
            rounds = int(src["rounds"])
            infeas_lb = float(src["infeas_lb"])
            margin = float(src["margin_above_prev_int"]) if src.get("margin_above_prev_int") is not None else None
            bound_is_floored = bool(src.get("bound_is_floored", False))
        else:
            src = open40_res[inst]
            k_mat = src["best_k"]
            if src.get("cert_lb") is None:
                raise ValueError(f"Missing cert_lb in open40 record for {inst}")
            cert_lb = float(src["cert_lb"])
            proved = False
            runtime_s = float(src["sec"])
            rounds = int(src["rounds"])
            infeas_lb = float(src["infeas_lb"])
            margin = None
            bound_is_floored = bool(src.get("bound_is_floored", False))

        ver_val = reconstruct_a050_sol_from_k(fpath, k_mat, sol_path)
        _, n_v, nnz_raw, min_c, max_c = verify_qs_sol_file(fpath, sol_path)
        if ver_val != int(src["raw_ub"]):
            raise ValueError(f"RAW mismatch on {inst}: {ver_val} vs {src['raw_ub']}")
        if not (infeas_lb > ver_val + 1e5):
            raise ValueError(f"Infeasibility exclusion failed on {inst}: {infeas_lb} vs {ver_val}")
        if b["bqp_status"] == "OPTIMAL" and ver_val != b["bqp_obj"]:
            raise ValueError(f"Baseline conflict on {inst}: {ver_val} vs {b['bqp_obj']}")
        # Certified optimality bound (exact integer when strictly proved with margin >= 0.75!)
        if proved:
            if not (cert_lb > ver_val - 0.5):
                raise ValueError(f"Insufficient strict cert margin on {inst}: {cert_lb} vs {ver_val}")
            opt_bound = float(ver_val)
        else:
            # Conservatively floored dual lower bound (never rounded upward)
            opt_bound = _floor_bound_float(cert_lb, 4)
            if opt_bound > ver_val:
                raise ValueError(f"Dual bound exceeds primal objective on {inst}: {opt_bound} > {ver_val}")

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
            "raw_cert_lb": _floor_bound_float(cert_lb, 4),
            "infeas_lb": _floor_bound_float(infeas_lb, 1),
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
    ap.add_argument("--out-root", default=str(REPO_ROOT / "witnesses" / "qoblib"), help="Output witness directory")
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
