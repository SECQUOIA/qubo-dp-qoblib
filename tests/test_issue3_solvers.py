#!/usr/bin/env python3
"""
Automated unit and randomized brute-force regression tests for Issue #3:
  1. solve_portfolio_dp: mixed zero-weight cross transitions, T==0 guard,
     NEED_TIGHTER non-zero exit, and always-on structural/witness checks under -DNDEBUG.
  2. solve_thin_level_openmp: int64 promotion for large weights (no silent int32 narrowing),
     checkpoint I/O error handling, unique per-run checkpoint filenames, and brute-force parity.
  3. qubo_dp_unified: self-loop folding, duplicate parallel-edge merging, exact binary64
     zero-field hub check (no 1e-12 small-scale misclassification), and randomized brute force.
  4. anytime_frontier_dp_128: unverified --ub never certifies solved=1, --ub-witness works,
     negative-optimum early-abort LB25/50/75 validity, and --rr/--rrw + --ub CLI parsing.
  5. exact_dp: scientific notation parsing (1e7) and fractional rejection + brute force.
  6. wmb_qubo: fractional coefficient exact decimal scaling (no rounding to 0) + brute force.
  7. analyze_qubolib_dp_study: cross-mode consistency catches disagreeing 3rd numerical mode.
  8. bitset_dp_mis, twdp_oracle, cg_tw_dp_mis_v2: always-on checks under -DNDEBUG / python -O
     and randomized brute-force parity.
"""
import concurrent.futures
import ctypes
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = Path(os.environ.get("QUBO_DP_BUILD_DIR", REPO_ROOT / "build"))
SRC_PY = REPO_ROOT / "src" / "python"
sys.path.insert(0, str(SRC_PY))


def brute_force_qubo(n, lin, edges, offset=0):
    """Exact brute-force minimization over {0,1}^n (supports int or float)."""
    best_val = None
    best_x = None
    for mask in range(1 << n):
        x = [(mask >> i) & 1 for i in range(n)]
        val = offset
        for i in range(n):
            if x[i]:
                val += lin[i]
        for u, v, w in edges:
            if u == v:
                if x[u]:
                    val += w
            else:
                if x[u] and x[v]:
                    val += w
        if best_val is None or val < best_val:
            best_val = val
            best_x = x
    return best_val, best_x


def write_qs(path, n, lin, quad_pairs, offset=None, raw_lines=None):
    """Write a QOBLIB .qs file. Note: off-diagonal entry (i, j, v) represents 2*v*x_i*x_j."""
    lines = []
    if offset is not None:
        lines.append(f"# ObjectiveOffset {offset}")
    entries = []
    if raw_lines is not None:
        entries = list(raw_lines)
    else:
        for i, v in enumerate(lin):
            if v != 0:
                entries.append(f"{i + 1} {i + 1} {v}")
        for u, v, q_full in quad_pairs:
            assert u != v
            assert q_full % 2 == 0, "qs off-diagonal stores q_ij / 2"
            entries.append(f"{u + 1} {v + 1} {q_full // 2}")
    lines.append(f"{n} {len(entries)}")
    lines.extend(entries)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_synthetic_a010_qs(
    path,
    T,
    lin_by_tg,
    cross_q_by_tg,
    y_lin_by_t=None,
    break_twin_sym=False,
    huge_neg_lin=0,
    risk_matrix_by_t=None,
    raw_extra_entries=None,
):
    """Build a valid synthetic T-period a010_b004 QUBO (.qs) with exact penalty P7=1e7."""
    P7 = 10_000_000
    C_CASH = 10
    B_MAX = 4
    G = 20
    n = 71 * T
    lin = [0] * n
    quad = {}
    offset = 0

    def add_q(u, v, q_full):
        if u == v:
            lin[u] += q_full
            return
        if u > v:
            u, v = v, u
        quad[(u, v)] = quad.get((u, v), 0) + q_full

    for t in range(T):
        base = 71 * t
        ac2 = [0] * 71
        ac3 = [0] * 71
        for a in range(10):
            for m in range(3):
                ac2[6 * a + 2 * m + 0] = 1
                ac2[6 * a + 2 * m + 1] = -1
                ac3[6 * a + 2 * m + 0] = 1
                ac3[6 * a + 2 * m + 1] = 1
        for k in range(4):
            ac2[60 + k] = 1 << k
        for k in range(7):
            ac3[64 + k] = 1 << k

        offset += P7 * (C_CASH * C_CASH + B_MAX * B_MAX)
        for i in range(71):
            lin[base + i] += P7 * (
                ac2[i] * ac2[i] - 2 * C_CASH * ac2[i] + ac3[i] * ac3[i] - 2 * B_MAX * ac3[i]
            )
        for i in range(71):
            for j in range(i + 1, 71):
                pq = 2 * P7 * (ac2[i] * ac2[j] + ac3[i] * ac3[j])
                if pq != 0:
                    add_q(base + i, base + j, pq)

        # Non-penalty twin-symmetric linear terms
        for g in range(G):
            a, par = g // 2, g % 2
            lg = lin_by_tg[t][g]
            for m in range(3):
                lin[base + 6 * a + 2 * m + par] += lg
        if y_lin_by_t is not None:
            for b in range(4):
                lin[base + 60 + b] += y_lin_by_t[t][b]
        if risk_matrix_by_t is not None and risk_matrix_by_t[t] is not None:
            M = risk_matrix_by_t[t]
            for g in range(G):
                ag, pg = g // 2, g % 2
                # Within-group twin pairs: q_full = M[g][g] (must be even for .qs)
                if M[g][g] != 0:
                    for m1 in range(3):
                        for m2 in range(m1 + 1, 3):
                            add_q(base + 6 * ag + 2 * m1 + pg, base + 6 * ag + 2 * m2 + pg, M[g][g])
                for h in range(g + 1, G):
                    if M[g][h] == 0:
                        continue
                    ah, ph = h // 2, h % 2
                    for m1 in range(3):
                        for m2 in range(3):
                            add_q(base + 6 * ag + 2 * m1 + pg, base + 6 * ah + 2 * m2 + ph, M[g][h])

    if huge_neg_lin != 0:
        # Put large negative twin-symmetric linear terms across 6 groups (18 vars),
        # so infeasible x can sum far below the B_MAX=4 feasible optimum, triggering NEED_TIGHTER.
        for g in range(6):
            a, par = g // 2, g % 2
            for m in range(3):
                lin[6 * a + 2 * m + par] += huge_neg_lin

    if break_twin_sym:
        lin[0] += 7  # breaks twin copy 0 vs copies 1,2

    for t in range(T - 1):
        b1, b2 = 71 * t, 71 * (t + 1)
        for g in range(G):
            cq = cross_q_by_tg[t][g]
            if cq == 0:
                continue
            a, par = g // 2, g % 2
            for m in range(3):
                add_q(b1 + 6 * a + 2 * m + par, b2 + 6 * a + 2 * m + par, cq)

    if raw_extra_entries:
        entries = []
        for i, v in enumerate(lin):
            if v != 0:
                entries.append(f"{i + 1} {i + 1} {v}")
        for (u, v), q in sorted(quad.items()):
            if q != 0:
                entries.append(f"{u + 1} {v + 1} {q // 2}")
        entries.extend(raw_extra_entries)
        write_qs(path, n, [], [], offset=offset, raw_lines=entries)
    else:
        quad_pairs = [(u, v, q) for (u, v), q in sorted(quad.items()) if q != 0]
        write_qs(path, n, lin, quad_pairs, offset=offset)


def run_qubo_dp_unified(n, lin, edges, is_exact_int=1, ve_max_w=22, pruned_max_fw=48, wmb_wb=10, max_states=500000, time_limit=5.0, cli_args=None):
    bin_path = BUILD_DIR / "qubo_dp_unified"
    lines = [
        f"PROBLEM {n} {len(edges)} {is_exact_int} {ve_max_w} {pruned_max_fw} {wmb_wb} {max_states} {time_limit}",
        " ".join(repr(v) if not is_exact_int else str(v) for v in lin),
    ]
    for u, v, w in edges:
        wstr = repr(w) if not is_exact_int else str(w)
        lines.append(f"{u} {v} {wstr}")
    lines.append("QUIT")
    proc = subprocess.run(
        [str(bin_path), *(cli_args or [])],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    out_line = proc.stdout.strip().splitlines()[-1]
    return json.loads(out_line)


class TestSolvePortfolioDP(unittest.TestCase):
    def test_mixed_zero_and_nonzero_cross_weights(self):
        """Regression for solve_portfolio_dp.cpp:407,427 mixed w==0 and w>0 transition."""
        # Period 0 prefers group 0 (lin = -100, 3 units -> -300).
        # Period 1 prefers group 2 (lin = -100, 3 units -> -300), while group 0 has lin = +100.
        # Cross weights: group 0 has cross_q = 0 (FREE transition!), group 1 has cross_q = -20 (w = 10 > 0).
        # True optimal trajectory (B_MAX = 4):
        #   t=0: k_0 = 3 (-300), k_1 = 1 (0)
        #   t=1: k_0 = 0 (free since cross_q[0][0] == 0!), k_1 = 1 (cross bonus -20), k_2 = 3 (-300)
        #   Total optimum = -620.
        # Old buggy code skipped c=0,2 in distance transform, forcing k_{1,0} = k_{0,0} and k_{1,2} = k_{0,2}!
        lin_by_tg = [[0] * 20, [0] * 20]
        lin_by_tg[0][0] = -100
        lin_by_tg[1][0] = +100
        lin_by_tg[1][2] = -100
        cross_q = [[0] * 20]
        cross_q[0][1] = -20  # mixed: c=1 has w=10 > 0, c=0 and c=2 have w=0!

        with tempfile.TemporaryDirectory() as td:
            qs_path = Path(td) / "mixed_zero.qs"
            sol_path = Path(td) / "mixed_zero.sol"
            build_synthetic_a010_qs(qs_path, 2, lin_by_tg, cross_q)
            proc = subprocess.run(
                [str(BUILD_DIR / "solve_portfolio_dp"), str(qs_path), str(sol_path)],
                text=True,
                capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr} stdout={proc.stdout}")
            m_opt = re.search(r"opt=(-?\d+)", proc.stdout)
            self.assertIsNotNone(m_opt, proc.stdout)
            self.assertEqual(int(m_opt.group(1)), -620)
            self.assertIn("raw_chk=EXACT", proc.stdout)
            self.assertIn("cert_global=PROVED", proc.stdout)

    def test_empty_qubo_t_zero_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as td:
            qs_path = Path(td) / "empty.qs"
            qs_path.write_text("0 0\n", encoding="utf-8")
            proc = subprocess.run(
                [str(BUILD_DIR / "solve_portfolio_dp"), str(qs_path)],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(proc.returncode, 0)

    def test_need_tighter_exits_nonzero(self):
        lin_by_tg = [[0] * 20]
        with tempfile.TemporaryDirectory() as td:
            qs_path = Path(td) / "need_tighter.qs"
            # 6 groups x 3 twins x (-2_000_000) -> nonpen_lb=-36M while feasible B_MAX=4 opt=-8M
            build_synthetic_a010_qs(qs_path, 1, lin_by_tg, [], huge_neg_lin=-2_000_000)
            proc = subprocess.run(
                [str(BUILD_DIR / "solve_portfolio_dp"), str(qs_path)],
                text=True,
                capture_output=True,
            )
            self.assertIn("cert_global=NEED_TIGHTER", proc.stdout)
            self.assertNotEqual(proc.returncode, 0)

    def test_broken_twin_symmetry_fails_even_under_ndebug(self):
        lin_by_tg = [[0] * 20]
        with tempfile.TemporaryDirectory() as td:
            qs_path = Path(td) / "broken_sym.qs"
            build_synthetic_a010_qs(qs_path, 1, lin_by_tg, [], break_twin_sym=True)
            proc = subprocess.run(
                [str(BUILD_DIR / "solve_portfolio_dp"), str(qs_path)],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("CHECK FAILED", proc.stderr)

    def test_spectral_exact_cash_accumulation_no_false_proved(self):
        """Regression for Round-1 B1: huge cash linear terms must accumulate in exact i128."""
        lin_by_tg = [[0] * 20]
        # Feasible optimum uses cash=10 (bits 1 and 3: y1 + y3 = -10000001 - 4611686018427387904).
        # An infeasible point with cash=15 (all 4 cash bits=1, penalty +1e7) beats it by 1!
        # Must NOT emit PROVED even on platforms where long double is binary64.
        y_lin = [[-10_000_001, -10_000_001, -10_000_201, -4_611_686_018_427_387_904]]
        with tempfile.TemporaryDirectory() as td:
            qs_path = Path(td) / "cash_b1.qs"
            build_synthetic_a010_qs(qs_path, 1, lin_by_tg, [], y_lin_by_t=y_lin)
            proc = subprocess.run(
                [str(BUILD_DIR / "solve_portfolio_dp"), str(qs_path)],
                text=True,
                capture_output=True,
            )
            self.assertIn("cert_global=NEED_TIGHTER", proc.stdout, proc.stdout)
            self.assertNotEqual(proc.returncode, 0)

    def test_spectral_psd_matrix_certifies_global_optimality(self):
        """Positive test for exact i128 Cholesky+Gershgorin certification when trivial LB fails."""
        # Rank-1 PSD matrix M = 2 * v * v^T with alternating signs (+1000, -1000, ...):
        # All off-diagonal negative entries total -1000000 * 9 * 100 = -900_000_000 << -P7 (-1e7),
        # so trivial elementwise lower bound fails, whereas exact i128 spectral certification proves M >= 0!
        G = 20
        v = [1000 if (g % 2 == 0) else -1000 for g in range(G)]
        M = [[2 * v[i] * v[j] for j in range(G)] for i in range(G)]
        # Make linear terms equal to qself/2 = 1_000_000 so twice_lin_adj == 0 -> spectral LB == 0!
        lin_by_tg = [[M[g][g] // 2 for g in range(G)]]
        with tempfile.TemporaryDirectory() as td:
            qs_path = Path(td) / "psd_spec.qs"
            build_synthetic_a010_qs(qs_path, 1, lin_by_tg, [], risk_matrix_by_t=[M])
            proc = subprocess.run(
                [str(BUILD_DIR / "solve_portfolio_dp"), str(qs_path)],
                text=True,
                capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr} stdout={proc.stdout}")
            self.assertIn("raw_chk=EXACT", proc.stdout)
            self.assertIn("cert_global=PROVED", proc.stdout)

    def test_int64_aggregation_overflow_rejected(self):
        """Regression for Round-1 B3: huge twin-pair coefficients overflowing i64 must be rejected."""
        lin_by_tg = [[0] * 20]
        # Add 9 opposite-sign twin-pair entries of INT64_MAX between group 0 and group 1
        raw_extra = []
        for m1 in range(3):
            for m2 in range(3):
                u = 1 + 2 * m1
                v = 1 + 2 * m2 + 1
                raw_extra.append(f"{min(u, v)} {max(u, v)} 9223372036854775807")
        with tempfile.TemporaryDirectory() as td:
            qs_path = Path(td) / "overflow_b3.qs"
            build_synthetic_a010_qs(qs_path, 1, lin_by_tg, [], raw_extra_entries=raw_extra)
            proc = subprocess.run(
                [str(BUILD_DIR / "solve_portfolio_dp"), str(qs_path)],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(proc.returncode, 0)


class TestSolveThinLevelOpenMP(unittest.TestCase):
    def test_reject_partial_integer_tokens_and_surplus_entries(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "input"
            for edge in ("0 1 -2.5", "0 1-2", "0 1 -2\n0 1 1"):
                with self.subTest(edge=edge):
                    path.write_text(f"2 1\n1 1\n{edge}\n")
                    result = subprocess.run(
                        [BUILD_DIR / "solve_thin_level_openmp", path, "1", td], capture_output=True
                    )
                    self.assertNotEqual(result.returncode, 0)

    def test_large_64bit_weights_no_silent_int32_narrowing(self):
        """Exact 3-vertex zero-field path from Issue #3 (w1=4294967294, w2=-4294967298)."""
        w1 = 4294967294
        w2 = -4294967298
        # Zero Ising field: 2*lin[i] + sum incident w == 0
        lin = [-w1 // 2, -(w1 + w2) // 2, -w2 // 2]
        edges = [(0, 1, w1), (1, 2, w2)]
        true_opt, _ = brute_force_qubo(3, lin, edges)
        self.assertEqual(true_opt, -2147483647)

        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "big_path.txt"
            ckpt_dir = Path(td) / "ckpt"
            ckpt_dir.mkdir()
            in_path.write_text(
                f"3 2\n{lin[0]} {lin[1]} {lin[2]}\n0 1 {w1}\n1 2 {w2}\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [str(BUILD_DIR / "solve_thin_level_openmp"), str(in_path), "2", str(ckpt_dir)],
                text=True,
                capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr} stdout={proc.stdout}")
            res = json.loads(proc.stdout.strip())
            self.assertTrue(res["verified"])
            self.assertEqual(res["val_bits"], 64)
            self.assertEqual(res["opt1"], true_opt)
            self.assertEqual(res["opt2"], true_opt)
            self.assertEqual(res["eval"], true_opt)
            self.assertEqual(list(ckpt_dir.iterdir()), [])

    def test_bad_ckpt_dir_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "path.txt"
            in_path.write_text("3 2\n-1 0 1\n0 1 2\n1 2 -2\n", encoding="utf-8")
            missing_dir = Path(td) / "does_not_exist"
            proc = subprocess.run(
                [str(BUILD_DIR / "solve_thin_level_openmp"), str(in_path), "1", str(missing_dir)],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("ERROR", proc.stderr)

    def test_concurrent_runs_unique_checkpoints_and_randomized_bruteforce(self):
        rng = random.Random(2026)
        with tempfile.TemporaryDirectory() as td:
            ckpt_dir = Path(td) / "shared_ckpt"
            ckpt_dir.mkdir()
            jobs = []
            for k in range(6):
                # 2x5 ladder graph (thin-level, zero Ising field, even edge weights)
                rows, cols = 2, 5
                n = rows * cols
                edges = []
                for c in range(cols):
                    for r in range(rows):
                        u = c * rows + r
                        if c + 1 < cols:
                            w = rng.choice([-6, -4, -2, 2, 4, 6])
                            edges.append((u, (c + 1) * rows + r, w))
                            if r == 0 and (c % 2 == 0):
                                w2 = rng.choice([-4, -2, 2, 4])
                                edges.append((u, (c + 1) * rows + 1, w2))
                lin = [0] * n
                for u, v, w in edges:
                    lin[u] -= w // 2
                    lin[v] -= w // 2
                true_opt, _ = brute_force_qubo(n, lin, edges)
                p = Path(td) / f"ladder_{k}.txt"
                lines = [f"{n} {len(edges)}", " ".join(map(str, lin))]
                lines.extend(f"{u} {v} {w}" for u, v, w in edges)
                p.write_text("\n".join(lines) + "\n", encoding="utf-8")
                jobs.append((p, true_opt))

            def run_one(item):
                p, true_opt = item
                proc = subprocess.run(
                    [str(BUILD_DIR / "solve_thin_level_openmp"), str(p), "2", str(ckpt_dir)],
                    text=True,
                    capture_output=True,
                    check=True,
                )
                return json.loads(proc.stdout.strip()), true_opt

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                for res, true_opt in ex.map(run_one, jobs):
                    self.assertTrue(res["verified"])
                    self.assertEqual(res["opt1"], true_opt)
                    self.assertEqual(res["opt2"], true_opt)
                    self.assertEqual(res["eval"], true_opt)
            self.assertEqual(list(ckpt_dir.iterdir()), [])


class TestQuboDpUnified(unittest.TestCase):
    def test_self_loops_and_duplicate_parallel_edges_int_and_float(self):
        # 4-var QUBO with self-loops, duplicate edges, and cancelling duplicate edges
        lin = [1, 2, 3, 4]
        raw_edges = [
            (0, 0, -10),   # self-loop -> lin[0] becomes -9
            (1, 1, -5),    # self-loop -> lin[1] becomes -3
            (0, 1, -4),
            (1, 0, -6),    # duplicate parallel -> merged weight -10
            (2, 3, 7),
            (2, 3, -7),    # cancelling parallel -> merged weight 0 (dropped!)
        ]
        true_opt, _ = brute_force_qubo(4, lin, raw_edges)
        res_i = run_qubo_dp_unified(4, lin, raw_edges, is_exact_int=1)
        self.assertTrue(res_i["status"].startswith("OPTIMAL"))
        self.assertEqual(res_i["m"], 1)  # only (0, 1) survives!
        self.assertEqual(res_i["obj"], true_opt)

        # Same in binary64 mode
        lin_d = [float(v) * 0.5 for v in lin]
        edges_d = [(u, v, float(w) * 0.5) for u, v, w in raw_edges]
        true_opt_d, _ = brute_force_qubo(4, lin_d, edges_d)
        res_d = run_qubo_dp_unified(4, lin_d, edges_d, is_exact_int=0)
        self.assertTrue(res_d["status"].startswith("OPTIMAL"))
        self.assertEqual(res_d["m"], 1)
        self.assertAlmostEqual(res_d["obj"], true_opt_d, places=12)

    def test_small_scale_binary64_hub_not_falsely_fixed(self):
        """Regression for qubo_dp_unified.cpp:1587 fabs(h[u]) <= 1e-12 bug."""
        # Star graph with n=11 (hub 0 of degree 10 >= 8 and >= 2*avg_deg).
        # Scale = 1e-14: negative linear term on hub makes x[0]=1 the UNIQUE optimum!
        n = 11
        s = 1e-14
        lin_d = [-10.0 * s] + [0.0] * (n - 1)
        edges_d = [(0, i, 0.5 * s) for i in range(1, n)]
        # True opt: x[0]=1, x[1..10]=0 -> obj = -10e-14 (whereas fixing x[0]=0 gives obj = 0!)
        res = run_qubo_dp_unified(n, lin_d, edges_d, is_exact_int=0)
        self.assertEqual(res["status"], "NUMERICAL")
        self.assertIsNone(res["lb"])
        self.assertEqual(res["hub_fixed"], 0)
        self.assertEqual(res["x"][0], "1")
        self.assertAlmostEqual(res["obj"], -10.0 * s, delta=1e-26)

    def test_exact_zero_field_binary64_hub_still_triggers(self):
        # Exact zero-field star graph with dyadic non-integer weights 0.5
        n = 11
        edges_d = [(0, i, 0.5) for i in range(1, n)]
        # h[0] = 2*lin[0] + 10*0.5 = 0 => lin[0] = -2.5; h[i] = 2*lin[i] + 0.5 = 0 => lin[i] = -0.25
        lin_d = [-2.5] + [-0.25] * (n - 1)
        true_opt, _ = brute_force_qubo(n, lin_d, edges_d)
        res = run_qubo_dp_unified(n, lin_d, edges_d, is_exact_int=0)
        self.assertTrue(res["status"].startswith("OPTIMAL"))
        self.assertEqual(res["hub_fixed"], 1)
        self.assertAlmostEqual(res["obj"], true_opt, places=12)

    def test_binary64_parallel_cancellation_star_not_falsely_fixed(self):
        """Regression for Round-1 B2: parallel-edge rounding loss must not trigger false hub fixing."""
        # 10-vertex star: lin = [9, 1, ..., 1], 8 spokes weight -2, 9th spoke has 4 parallel entries
        # summing exactly to -3 (ordinary binary64 sequential merge loses -1 and gives -2 -> false h==0!).
        n = 10
        lin_d = [9.0] + [1.0] * 9
        edges_d = [(0, i, -2.0) for i in range(1, 9)] + [
            (0, 9, 18014398509481984.0),
            (0, 9, -1.0),
            (0, 9, -18014398509481984.0),
            (0, 9, -2.0),
        ]
        res = run_qubo_dp_unified(n, lin_d, edges_d, is_exact_int=0)
        self.assertTrue(res["status"].startswith("OPTIMAL"))
        self.assertEqual(res["hub_fixed"], 0)
        # All-ones x achieves 9 + 9*1 + 8*(-2) + (-3) = -1 (or -0 if x=0).
        self.assertLessEqual(res["obj"], -0.5)

    def test_int64_parallel_edge_overflow_emits_error(self):
        """Regression for Round-1 B3: two parallel edges of 5e18 must emit ERROR_OVERFLOW."""
        res = run_qubo_dp_unified(
            2,
            [0, 0],
            [(0, 1, 5_000_000_000_000_000_000), (0, 1, 5_000_000_000_000_000_000)],
            is_exact_int=1,
        )
        self.assertEqual(res["status"], "ERROR_OVERFLOW")

    def test_randomized_bruteforce_int_ve_dense_pruned(self):
        rng = random.Random(1337)
        saw_ve = False
        saw_dense = False
        for trial in range(25):
            n = rng.randint(6, 12)
            lin = [rng.randint(-10, 10) for _ in range(n)]
            edges = []
            for i in range(n):
                if rng.random() < 0.25:
                    edges.append((i, i, rng.randint(-5, 5)))
                for j in range(i + 1, n):
                    if rng.random() < 0.35:
                        edges.append((i, j, rng.randint(-10, 10)))
                        if rng.random() < 0.2:
                            edges.append((j, i, rng.randint(-5, 5)))
            true_opt, _ = brute_force_qubo(n, lin, edges)
            res_ve = run_qubo_dp_unified(n, lin, edges, is_exact_int=1, ve_max_w=22)
            self.assertEqual(res_ve["obj"], true_opt, f"trial={trial} VE mismatch")
            if res_ve["ve_comps"] > 0:
                saw_ve = True
            res_fdp = run_qubo_dp_unified(n, lin, edges, is_exact_int=1, ve_max_w=0)
            self.assertEqual(res_fdp["obj"], true_opt, f"trial={trial} FDP mismatch")
            if res_fdp["dense_comps"] > 0:
                saw_dense = True
        self.assertTrue(saw_ve, "VE backend was never exercised")
        self.assertTrue(saw_dense, "Dense FDP backend was never exercised")

        # Deterministic Stage 4 pruned-DP fixture: K_24 has best_fw = 23 > dense cutoff 21.
        # Half vars have lin=-200, half lin=+200, all clique edges +1:
        # flipping any lin=-200 var costs >= 200 - 23 > 0; flipping any lin=+200 var costs >= 200.
        # Unique exact optimum: x[0..11]=1, x[12..23]=0 => 12*(-200) + C(12,2)*1 = -2334.
        n_k = 24
        lin_k = [-200] * 12 + [200] * 12
        edges_k = [(i, j, 1) for i in range(n_k) for j in range(i + 1, n_k)]
        res_pruned = run_qubo_dp_unified(
            n_k, lin_k, edges_k, is_exact_int=1, ve_max_w=0, pruned_max_fw=48, wmb_wb=4,
            cli_args=["--dense-max-eff-w", "21"],
        )
        self.assertEqual(res_pruned["status"], "OPTIMAL_PRUNED_DP")
        self.assertEqual(res_pruned["pruned_comps"], 1)
        self.assertEqual(res_pruned["obj"], -2334)
        self.assertEqual(res_pruned["x"], "1" * 12 + "0" * 12)


class TestAuxiliarySolversAndAnalysis(unittest.TestCase):
    def test_exact_dp_scientific_notation_and_fractional_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            sci_qs = Path(td) / "sci.qs"
            write_qs(
                sci_qs,
                2,
                [],
                [],
                offset="1e6",
                raw_lines=["1 1 -1e7", "2 2 2.5e3", "1 2 -5e2"],
            )
            proc = subprocess.run(
                [str(BUILD_DIR / "exact_dp"), str(sci_qs), "minfill", "16"],
                text=True,
                capture_output=True,
                check=True,
            )
            # F(x) = 1e6 - 1e7*x1 + 2500*x2 - 1000*x1*x2; min at x=(1,0) => -9_000_000
            self.assertIn("solved=1", proc.stdout)
            self.assertIn("opt=-9000000", proc.stdout)

            frac_qs = Path(td) / "frac.qs"
            write_qs(frac_qs, 1, [], [], raw_lines=["1 1 -0.5"])
            proc_bad = subprocess.run(
                [str(BUILD_DIR / "exact_dp"), str(frac_qs), "minfill", "16"],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(proc_bad.returncode, 0)

            # Round-1 B3: 1 2 5e18 overflows 2 * v in i64 and must be rejected cleanly
            ov_qs = Path(td) / "ov.qs"
            write_qs(ov_qs, 2, [], [], raw_lines=["1 2 5e18"])
            proc_ov = subprocess.run(
                [str(BUILD_DIR / "exact_dp"), str(ov_qs), "minfill", "16"],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(proc_ov.returncode, 0)

            # Round-1 N2: malformed record ("1 1") and entry-count mismatch must be rejected
            bad_rec_qs = Path(td) / "bad_rec.qs"
            bad_rec_qs.write_text("2 1\n1 1\n", encoding="utf-8")
            proc_mal = subprocess.run(
                [str(BUILD_DIR / "exact_dp"), str(bad_rec_qs), "minfill", "16"],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(proc_mal.returncode, 0)

            trunc_qs = Path(td) / "trunc.qs"
            trunc_qs.write_text("2 2\n1 1 -3\n", encoding="utf-8")
            proc_tr = subprocess.run(
                [str(BUILD_DIR / "exact_dp"), str(trunc_qs), "minfill", "16"],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(proc_tr.returncode, 0)

    def test_wmb_qubo_fractional_coefficients_and_randomized_validity(self):
        with tempfile.TemporaryDirectory() as td:
            frac_qs = Path(td) / "frac.qs"
            write_qs(frac_qs, 1, [], [], raw_lines=["1 1 -0.4"])
            proc = subprocess.run(
                [str(BUILD_DIR / "wmb_qubo"), str(frac_qs), "8", "2"],
                text=True,
                capture_output=True,
                check=True,
            )
            m_lb = re.search(r"lb=(-?\d+\.\d+)", proc.stdout)
            self.assertIsNotNone(m_lb, proc.stdout)
            self.assertLessEqual(float(m_lb.group(1)), -0.4 + 1e-12)
            self.assertIn("lb_floor_int=-1", proc.stdout)
            self.assertNotIn("lb_ceil_int=0", proc.stdout)

            # Round-1 B4: huge i128 lower bounds (> INT64_MAX) must not narrow/wrap via long long
            huge_qs = Path(td) / "huge_wmb.qs"
            write_qs(huge_qs, 1, [], [], raw_lines=["1 1 -18446744073709551616.1"])
            proc_huge = subprocess.run(
                [str(BUILD_DIR / "wmb_qubo"), str(huge_qs), "3", "2"],
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn("lb=-18446744073709551616.1000", proc_huge.stdout)
            self.assertIn("lb_floor_int=-18446744073709551617", proc_huge.stdout)

            # Round-1 B4: -5e18 exact formatting without num*10000 overflow
            big_qs = Path(td) / "big_wmb.qs"
            write_qs(big_qs, 1, [], [], raw_lines=["1 1 -5e18"])
            proc_big = subprocess.run(
                [str(BUILD_DIR / "wmb_qubo"), str(big_qs), "3", "2"],
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn("lb=-5000000000000000000.0000", proc_big.stdout)
            self.assertIn("lb_ceil_int=-5000000000000000000", proc_big.stdout)

            # Round-1 N2: malformed .qs record rejected
            bad_wmb = Path(td) / "bad_wmb.qs"
            bad_wmb.write_text("1 1\n1 1\n", encoding="utf-8")
            proc_bad_wmb = subprocess.run(
                [str(BUILD_DIR / "wmb_qubo"), str(bad_wmb), "3", "2"],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(proc_bad_wmb.returncode, 0)

            # Randomized fractional and integer validity tests: lb <= opt
            rng = random.Random(42)
            for trial in range(15):
                n = 8
                is_frac = (trial % 2 == 0)
                lin = []
                edges = []
                raw_lines = []
                for i in range(n):
                    v = rng.randint(-20, 20)
                    val = v / 10.0 if is_frac else v
                    lin.append(val)
                    if v != 0:
                        raw_lines.append(f"{i + 1} {i + 1} {val}")
                for i in range(n):
                    for j in range(i + 1, n):
                        if rng.random() < 0.45:
                            v = rng.randint(-10, 10)
                            if v == 0:
                                continue
                            val = v / 10.0 if is_frac else v
                            edges.append((i, j, 2 * val))
                            raw_lines.append(f"{i + 1} {j + 1} {val}")
                opt, _ = brute_force_qubo(n, lin, edges)
                p = Path(td) / f"rnd_{trial}.qs"
                write_qs(p, n, [], [], raw_lines=raw_lines)
                for mm in (0, 1, 2):
                    pr = subprocess.run(
                        [str(BUILD_DIR / "wmb_qubo"), str(p), "3", str(mm)],
                        text=True,
                        capture_output=True,
                        check=True,
                    )
                    lb = float(re.search(r"lb=(-?\d+\.\d+)", pr.stdout).group(1))
                    self.assertLessEqual(lb, opt + 1e-9, f"trial={trial} mm={mm} lb={lb} > opt={opt}")

    def test_anytime_frontier_dp_unverified_ub_and_early_abort_and_rr_cli(self):
        with tempfile.TemporaryDirectory() as td:
            qs_path = Path(td) / "neg.qs"
            # 10-var negative-optimum QUBO
            lin = [-5, -4, -3, -2, -6, -5, -4, -3, -2, -1]
            quad = [(i, i + 1, 2) for i in range(9)] + [(i, i + 2, 2) for i in range(8)]
            true_opt, true_x = brute_force_qubo(10, lin, quad)
            self.assertLess(true_opt, 0)
            write_qs(qs_path, 10, lin, quad)

            # 1) Unverified --ub far below true optimum must NOT report solved=1 or corrupt final_UB
            proc_unv = subprocess.run(
                [str(BUILD_DIR / "anytime_frontier_dp_128"), str(qs_path), "4", "1", "--ub", "-1000"],
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn("solved=0", proc_unv.stdout, proc_unv.stdout)
            final_ub = int(re.search(r"final_UB=(-?\d+)", proc_unv.stdout).group(1))
            final_lb = int(re.search(r"final_LB=(-?\d+)", proc_unv.stdout).group(1))
            self.assertGreaterEqual(final_ub, true_opt)
            self.assertLessEqual(final_lb, true_opt)

            # 2) Verified --ub-witness certifies solved=1 with exact optimum
            wit_path = Path(td) / "wit.sol"
            wit_path.write_text("".join(map(str, true_x)) + "\n", encoding="utf-8")
            proc_wit = subprocess.run(
                [str(BUILD_DIR / "anytime_frontier_dp_128"), str(qs_path), "4", "1", "--ub-witness", str(wit_path)],
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn("solved=1", proc_wit.stdout, proc_wit.stdout)
            self.assertIn(f"final_LB={true_opt}", proc_wit.stdout)
            self.assertIn(f"final_UB={true_opt}", proc_wit.stdout)

            # 3) Early abort on negative-optimum QUBO must NOT emit invalid 0 for LB25/50/75
            proc_abort = subprocess.run(
                [str(BUILD_DIR / "anytime_frontier_dp_128"), str(qs_path), "2", "0", "--max-states", "1"],
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn("solved=0", proc_abort.stdout, proc_abort.stdout)
            for tag in ("LB25", "LB50", "LB75", "final_LB"):
                val = int(re.search(rf"{tag}=(-?\d+)", proc_abort.stdout).group(1))
                self.assertLessEqual(val, true_opt, f"{tag}={val} > true_opt={true_opt}")

            # 4) --rr and --rrw with --ub at argv[5] must not crash
            for flag in ("--rr", "--rrw"):
                proc_rr = subprocess.run(
                    [str(BUILD_DIR / "anytime_frontier_dp_128"), flag, "6", "6", "1", "--ub", "10"],
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(proc_rr.returncode, 0, f"flag={flag} stderr={proc_rr.stderr}")

            # 5) Round-1 B5: relaxed WMB lower bound below INT64_MIN must stay valid in exact i128
            near_min_qs = Path(td) / "near_min.qs"
            near_min_qs.write_text(
                "# ObjectiveOffset -9223372036854775803\n"
                "3 6\n1 1 -4\n2 2 -4\n3 3 -4\n1 2 2\n1 3 2\n2 3 2\n",
                encoding="utf-8",
            )
            proc_nm = subprocess.run(
                [str(BUILD_DIR / "anytime_frontier_dp_128"), str(near_min_qs), "1", "0", "--max-states", "1"],
                text=True,
                capture_output=True,
                check=True,
            )
            true_nm_opt = -9223372036854775807
            for tag in ("LB25", "LB50", "LB75", "final_LB"):
                val = int(re.search(rf"{tag}=(-?\d+)", proc_nm.stdout).group(1))
                self.assertLessEqual(val, true_nm_opt, f"{tag}={val} > {true_nm_opt}")
            self.assertIn(f"final_UB={true_nm_opt}", proc_nm.stdout)

            # 6) Round-1 B5: --ub INT64_MIN must not trigger signed overflow UB
            proc_imin = subprocess.run(
                [str(BUILD_DIR / "anytime_frontier_dp_128"), str(qs_path), "4", "1", "--ub", "-9223372036854775808"],
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn("solved=0", proc_imin.stdout)

            # 7) Round-1 B3 & N2: 5e18 overflow and malformed record must be rejected
            ov_qs = Path(td) / "ov_any.qs"
            write_qs(ov_qs, 2, [], [], raw_lines=["1 2 5e18"])
            proc_ov = subprocess.run(
                [str(BUILD_DIR / "anytime_frontier_dp_128"), str(ov_qs), "2", "1"],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(proc_ov.returncode, 0)

            mal_qs = Path(td) / "mal_any.qs"
            mal_qs.write_text("2 1\n1 1\n", encoding="utf-8")
            proc_mal = subprocess.run(
                [str(BUILD_DIR / "anytime_frontier_dp_128"), str(mal_qs), "2", "1"],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(proc_mal.returncode, 0)

    def test_analyze_qubolib_dp_study_catches_third_disagreeing_numerical_mode(self):
        import analyze_qubolib_dp_study as study

        rec = {
            "raw": {"status": "OPTIMAL_EXACT_VE", "obj_verified": -9.0, "exact_int": False, "residual_exact": True},
            "strong": {"status": "OPTIMAL_EXACT_VE", "obj_verified": -10.0, "exact_int": True, "residual_exact": True},
            "weak": {"status": "OPTIMAL_EXACT_VE", "obj_verified": -10.0, "exact_int": True, "residual_exact": True},
        }
        exact_mm, rounded_diff = study.check_record_cross_mode_consistency(rec)
        self.assertIsNone(exact_mm)
        self.assertIsNotNone(rounded_diff)
        all_vals, flags = rounded_diff
        self.assertEqual(all_vals, {"raw": -9.0, "strong": -10.0, "weak": -10.0})
        self.assertEqual(flags["raw"], (False, True))

        # Round-1 B6: VERIFY_FAILED_PREPROCESSED is rejected as verify failure and never counted as optimal
        m_fail = {
            "status": "VERIFY_FAILED_PREPROCESSED",
            "obj_verified": 4.0,
            "verify_diff": 1.0,
            "verify_diff_exact": 1.0,
            "exact_int": False,
            "residual_exact": True,
        }
        self.assertTrue(study.is_mode_verify_failed(m_fail))
        self.assertFalse(study.is_opt(m_fail))
        # Legacy record with OPTIMAL_PREPROCESSED but nonzero verify_diff_exact must also fail is_opt()
        m_legacy_bad = {
            "status": "OPTIMAL_PREPROCESSED",
            "obj_verified": 4.0,
            "verify_diff": 0.0,
            "verify_diff_exact": 1.0,
            "exact_int": True,
            "residual_exact": True,
        }
        self.assertTrue(study.is_mode_verify_failed(m_legacy_bad))
        self.assertFalse(study.is_opt(m_legacy_bad))

        # Round-1 B6: distinct exact rationals rounding to the same Float64 (2^53 vs 2^53+1) trigger exact mismatch
        big_a = str(1 << 53)
        big_b = str((1 << 53) + 1)
        rec_ulp = {
            "raw": {
                "status": "OPTIMAL_EXACT_VE",
                "obj_verified": float(1 << 53),
                "obj_verified_str": big_a,
                "verify_diff": 0.0,
                "verify_diff_exact": 0.0,
                "exact_int": True,
                "residual_exact": True,
            },
            "strong": {
                "status": "OPTIMAL_PREPROCESSED",
                "obj_verified": float(1 << 53),
                "obj_verified_str": big_b,
                "verify_diff": 0.0,
                "verify_diff_exact": 0.0,
                "exact_int": True,
                "residual_exact": True,
            },
            "weak": {
                "status": "SKIPPED_WIDTH",
                "obj_verified": None,
                "verify_diff": None,
                "exact_int": True,
                "residual_exact": True,
            },
        }
        exact_mm_ulp, _ = study.check_record_cross_mode_consistency(rec_ulp)
        self.assertIsNotNone(exact_mm_ulp)


class TestMISAndAlwaysOnChecks(unittest.TestCase):
    def test_bitset_dp_mis_randomized_bruteforce(self):
        rng = random.Random(77)
        with tempfile.TemporaryDirectory() as td:
            for trial in range(15):
                n = rng.randint(6, 14)
                edges = []
                adj = [set() for _ in range(n)]
                for i in range(n):
                    for j in range(i + 1, n):
                        if rng.random() < 0.35:
                            edges.append((i, j))
                            adj[i].add(j)
                            adj[j].add(i)
                # Brute-force MIS
                best_mis = 0
                for mask in range(1 << n):
                    ok = True
                    for u, v in edges:
                        if ((mask >> u) & 1) and ((mask >> v) & 1):
                            ok = False
                            break
                    if ok:
                        best_mis = max(best_mis, mask.bit_count())
                qs = Path(td) / f"mis_{trial}.qs"
                sol = Path(td) / f"mis_{trial}.sol"
                raw = [f"{i + 1} {i + 1} -1" for i in range(n)] + [
                    f"{u + 1} {v + 1} 2" for u, v in edges
                ]
                write_qs(qs, n, [], [], raw_lines=raw)
                proc = subprocess.run(
                    [str(BUILD_DIR / "bitset_dp_mis"), str(qs), "200000", "deg", str(sol)],
                    text=True,
                    capture_output=True,
                    check=True,
                )
                self.assertIn("solved=1", proc.stdout)
                self.assertIn(f"opt_or_best={best_mis}", proc.stdout)

    def test_cg_tw_dp_mis_checks_active_under_python_O(self):
        code = (
            "import sys; sys.path.insert(0, %r); "
            "import cg_tw_dp_mis_v2 as m; "
            "adj = [{1}, {0}, set()]; "
            "ok = 0\n"
            "try:\n"
            "    m.verify_clique_certificate((0, 1, 2), adj)\n"
            "except ValueError:\n"
            "    ok += 1\n"
            "try:\n"
            "    m.verify_odd_cycle_certificate((0, 1, 2), adj)\n"
            "except ValueError:\n"
            "    ok += 1\n"
            "assert False  # stripped under -O!\n"
            "if ok != 2: sys.exit(99)\n"
        ) % (str(SRC_PY),)
        proc = subprocess.run(
            [sys.executable, "-O", "-c", code],
            text=True,
            capture_output=True,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr} stdout={proc.stdout}")

    def test_twdp_oracle_int64_bruteforce_parity(self):
        import numpy as np

        lib = ctypes.CDLL(str(BUILD_DIR / "libtwdp.so"))
        lib.graph_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        lib.graph_create.restype = ctypes.c_void_p
        lib.graph_destroy.argtypes = [ctypes.c_void_p]
        lib.add_targeted_tw_subgraph.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        lib.add_targeted_tw_subgraph.restype = ctypes.c_int
        lib.get_subgraph_verts.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        lib.solve_tw_subgraph_int64.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int),
        ]
        lib.solve_tw_subgraph_int64.restype = ctypes.c_int64

        # Tree / bounded-treewidth graph of 10 vertices
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 2), (2, 4), (5, 6), (6, 7), (7, 8), (8, 9), (6, 8)]
        eu = np.array([u for u, _ in edges], dtype=np.int32)
        ev = np.array([v for _, v in edges], dtype=np.int32)
        ctx = lib.graph_create(10, len(edges), eu.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), ev.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
        try:
            x = np.full(10, 0.5, dtype=np.float64)
            nv_c, ne_c = ctypes.c_int(0), ctypes.c_int(0)
            hid = lib.add_targeted_tw_subgraph(
                ctx, x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                4, 10, 42, ctypes.byref(nv_c), ctypes.byref(ne_c),
            )
            self.assertGreaterEqual(hid, 0)
            nv = nv_c.value
            gv = np.empty(nv, dtype=np.int32)
            lib.get_subgraph_verts(ctx, hid, gv.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
            w = np.array([10 + i * 7 for i in range(nv)], dtype=np.int64)
            lx = np.empty(nv, dtype=np.int32)
            val = int(lib.solve_tw_subgraph_int64(
                ctx, hid, w.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), lx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            ))
            # Check valid independent set on the induced subgraph AND genuine brute-force MWIS parity
            edge_set = {(min(u, v), max(u, v)) for u, v in edges}
            sub_edges = []
            for a in range(nv):
                for b in range(a + 1, nv):
                    u_g, v_g = int(gv[a]), int(gv[b])
                    if (min(u_g, v_g), max(u_g, v_g)) in edge_set:
                        sub_edges.append((a, b))
            for a, b in sub_edges:
                self.assertFalse(bool(lx[a]) and bool(lx[b]), "Oracle witness violates independence")
            self.assertEqual(sum(int(w[i]) for i in range(nv) if lx[i]), val)

            bf_best = 0
            for mask in range(1 << nv):
                indep = True
                for a, b in sub_edges:
                    if ((mask >> a) & 1) and ((mask >> b) & 1):
                        indep = False
                        break
                if indep:
                    wt = sum(int(w[i]) for i in range(nv) if (mask >> i) & 1)
                    if wt > bf_best:
                        bf_best = wt
            self.assertEqual(val, bf_best, f"twdp_oracle {val} != brute-force MWIS {bf_best}")
            self.assertGreater(val, 0)
        finally:
            lib.graph_destroy(ctx)


class TestRound2HardeningRegressions(unittest.TestCase):
    def test_unified_float64_singleton_self_loop_with_zero_linear(self):
        res = run_qubo_dp_unified(1, [0.0], [(0, 0, -1.0)], is_exact_int=0)
        self.assertEqual(res["status"], "OPTIMAL_TRIVIAL")
        self.assertAlmostEqual(res["obj"], -1.0, places=12)
        self.assertEqual(res["x"], "1")

    def test_cancelled_edges_do_not_change_hub_fields(self):
        lin = [9, 0, 0.5] + [1] * 8
        spokes = [(0, i, -2) for i in range(2, 11)]
        cancelled = [(1, 2, -1), (0, 1, 1), (1, 2, 1), (0, 1, -1)]
        for edges in (cancelled, cancelled[::-1]):
            result = run_qubo_dp_unified(11, lin, spokes + edges, is_exact_int=0)
            self.assertEqual(result["hub_fixed"], 0)
            self.assertEqual(result["obj"], -0.5)

    def test_inexact_binary64_merges_decline_to_solve(self):
        # Rounding the combined coefficient would turn a minimum of -1
        # into zero, or a minimum of -3 into -4.
        for weights in ([-2**54, -1], [-2**56, -3, 3 * 2**54]):
            edges = [(0, 1, w) for w in weights]
            result = run_qubo_dp_unified(2, [2**54, 0], edges, is_exact_int=0)
            self.assertEqual(result["status"], "ERROR_INEXACT_MERGE")
            for key in ("x", "obj", "lb"):
                self.assertIsNone(result[key])
        result = run_qubo_dp_unified(1, [2**54], [(0, 0, 1)], is_exact_int=0)
        self.assertEqual(result["status"], "ERROR_INEXACT_MERGE")

    def test_distinct_edge_roundoff_cannot_certify_an_optimum(self):
        # Sorting distinct edges used to lose a unit during VE. The true
        # optimum at 111 is -0.5, but the rounded comparison can choose 000.
        mag = 2**54
        edges = [(0, 2, -mag), (0, 1, -1), (1, 2, 0.5)]
        result = run_qubo_dp_unified(3, [mag, 0, 0], edges, is_exact_int=0)
        self.assertEqual(result["status"], "NUMERICAL")
        self.assertIsNone(result["lb"])
        self.assertEqual(len(result["x"]), 3)

    def test_exact_binary64_cancellation(self):
        # All four terms folded onto one variable via self-loops cancel exactly to -3.0
        res_lin = run_qubo_dp_unified(
            1,
            [float(2**54)],
            [(0, 0, float(-(2**56))), (0, 0, -3.0), (0, 0, float(3 * (2**54)))],
            is_exact_int=0,
        )
        self.assertEqual(res_lin["status"], "OPTIMAL_TRIVIAL")
        self.assertAlmostEqual(res_lin["obj"], -3.0, places=12)
        self.assertEqual(res_lin["x"], "1")

    def test_unified_float64_nonfinite_intermediate_emits_error_overflow(self):
        res = run_qubo_dp_unified(
            1, [-1e308], [(0, 0, -1e308), (0, 0, 1e308)], is_exact_int=0
        )
        self.assertEqual(res["status"], "ERROR_OVERFLOW")
        self.assertIsNone(res["obj"])
        self.assertIsNone(res["x"])

    def test_unified_integer_rejects_fractional_token_and_bad_endpoints_and_stays_synced(self):
        payload = (
            "PROBLEM 1 1 1 20 48 10 100000 5.0\n"
            "0\n"
            "0 0 -1.5\n"
            "PROBLEM 1 1 1 20 48 10 100000 5.0\n"
            "0\n"
            "0 5 -1\n"
            "PROBLEM 1 0 1 20 48 10 100000 5.0\n"
            "-7\n"
            "QUIT\n"
        )
        proc = subprocess.run(
            [str(BUILD_DIR / "qubo_dp_unified")],
            input=payload,
            text=True,
            capture_output=True,
            check=True,
        )
        rows = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["status"], "ERROR_INPUT")
        self.assertIsNone(rows[0]["obj"])
        self.assertEqual(rows[1]["status"], "ERROR_INPUT")
        self.assertIsNone(rows[1]["obj"])
        self.assertEqual(rows[2]["status"], "OPTIMAL_TRIVIAL")
        self.assertEqual(rows[2]["obj"], -7)
        self.assertEqual(rows[2]["x"], "1")

    def test_analysis_error_worker_ingestion_mixed_exact_and_zero_denom(self):
        sys.path.insert(0, str(SRC_PY))
        import analyze_qubolib_dp_study as mod

        # Zero-denominator rational must not raise ZeroDivisionError
        self.assertIsNone(mod.parse_exact_rational("1//0"))
        self.assertIsNone(mod.parse_exact_rational("1/0"))
        self.assertTrue(
            mod.is_mode_verify_failed(
                {
                    "status": "OPTIMAL_EXACT_VE",
                    "exact_int": True,
                    "residual_exact": True,
                    "obj_verified": 1.0,
                    "obj_verified_str": "1//0",
                    "verify_diff": 0.0,
                }
            )
        )

        # 3 strict-exact modes: 2 with exact strings differing by 1 ULP, 3rd legacy without string
        big = float(2**53)
        rec_mixed = {
            "raw": {
                "status": "OPTIMAL_EXACT_VE",
                "exact_int": True,
                "residual_exact": True,
                "obj_verified": big,
                "obj_verified_str": str(2**53),
                "verify_diff": 0.0,
            },
            "strong": {
                "status": "OPTIMAL_PREPROCESSED",
                "exact_int": True,
                "residual_exact": True,
                "obj_verified": big,
                "obj_verified_str": str(2**53 + 1),
                "verify_diff": 0.0,
            },
            "weak": {
                "status": "OPTIMAL_EXACT_VE",
                "exact_int": True,
                "residual_exact": True,
                "obj_verified": big,
                "verify_diff": 0.0,
            },
        }
        exact_mm, _ = mod.check_record_cross_mode_consistency(rec_mixed)
        self.assertIsNotNone(exact_mm)
        self.assertEqual(exact_mm["raw"], str(2**53))
        self.assertEqual(exact_mm["strong"], str(2**53 + 1))

        # ERROR_WORKER ingestion separates failures without requiring "sense", and retry supersedes error
        completed, errs = mod.ingest_sweep_records(
            [
                {"instance_id": 10, "status": "ERROR_WORKER", "error": "boom"},
                {"instance_id": 20, "status": "ERROR_WORKER", "error": "transient"},
                {
                    "instance_id": 20,
                    "sense": "min",
                    "raw": {"status": "OPTIMAL_TRIVIAL"},
                    "strong": {"status": "OPTIMAL_TRIVIAL"},
                    "weak": {"status": "OPTIMAL_TRIVIAL"},
                },
            ]
        )
        self.assertEqual(sorted(completed.keys()), [20])
        self.assertEqual(sorted(errs.keys()), [10])

    def test_anytime_cli_seed_overflow_dimension_overflow_and_surplus_args(self):
        # INT_MAX seed must run cleanly without signed overflow
        p_ok = subprocess.run(
            [str(BUILD_DIR / "anytime_frontier_dp_128"), "--rrw", "4", "2", "1", "--seed", "2147483647"],
            text=True,
            capture_output=True,
        )
        self.assertEqual(p_ok.returncode, 0, f"stderr={p_ok.stderr}")
        # Huge team count overflowing R*M must exit non-zero cleanly
        p_big = subprocess.run(
            [str(BUILD_DIR / "anytime_frontier_dp_128"), "--rr", "65538", "2"],
            text=True,
            capture_output=True,
        )
        self.assertNotEqual(p_big.returncode, 0)
        # Surplus positional args must exit non-zero
        p_extra = subprocess.run(
            [str(BUILD_DIR / "anytime_frontier_dp_128"), "--rr", "4", "2", "1", "42", "extra_garbage"],
            text=True,
            capture_output=True,
        )
        self.assertNotEqual(p_extra.returncode, 0)

    def test_all_qs_loaders_reject_glued_tokens_and_int_min_indices(self):
        with tempfile.TemporaryDirectory() as td:
            qs_glued = Path(td) / "glued.qs"
            qs_glued.write_text("2 1\n1 1-3\n", encoding="utf-8")
            qs_intmin = Path(td) / "intmin.qs"
            qs_intmin.write_text("2 1\n-2147483648 1 1\n", encoding="utf-8")
            cmds = [
                [str(BUILD_DIR / "exact_dp"), "{p}", "minfill", "10"],
                [str(BUILD_DIR / "wmb_qubo"), "{p}", "4", "0"],
                [str(BUILD_DIR / "solve_portfolio_dp"), "{p}"],
                [str(BUILD_DIR / "anytime_frontier_dp_128"), "{p}", "2"],
                [str(BUILD_DIR / "bitset_dp_mis"), "{p}", "1000", "deg", str(Path(td) / "sol.txt")],
            ]
            for bad_path in (qs_glued, qs_intmin):
                for tmpl in cmds:
                    cmd = [a.format(p=str(bad_path)) for a in tmpl]
                    proc = subprocess.run(cmd, text=True, capture_output=True)
                    self.assertNotEqual(
                        proc.returncode,
                        0,
                        f"{cmd[0]} accepted malformed {bad_path.name}: stdout={proc.stdout}",
                    )

    def test_thin_level_self_loop_overflow_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "ovf.txt"
            ckpt = Path(td) / "ckpt"
            ckpt.mkdir()
            inp.write_text(
                "2 2\n0 0\n0 0 5000000000000000000\n0 0 5000000000000000000\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [str(BUILD_DIR / "solve_thin_level_openmp"), str(inp), "1", str(ckpt)],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(proc.returncode, 0)

    def test_wmb_extreme_wide_and_12dp_negative_floor_formatting(self):
        with tempfile.TemporaryDirectory() as td:
            # 10 vars each -1e24 -> sum = -1e25 (26 integer digits in output, exceeds int64/uint64/binary64)
            qs1 = Path(td) / "wide26.qs"
            lines1 = ["10 10"] + [f"{i} {i} -1000000000000000000000000" for i in range(1, 11)]
            qs1.write_text("\n".join(lines1) + "\n", encoding="utf-8")
            p1 = subprocess.run(
                [str(BUILD_DIR / "wmb_qubo"), str(qs1), "2", "0"],
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn("lb=-10000000000000000000000000.0000", p1.stdout)
            self.assertIn("lb_ceil_int=-10000000000000000000000000", p1.stdout)

            # 12 fractional digits negative tiny residue: -10^12 - 10^-12 must floor to -10^12.0001
            qs2 = Path(td) / "frac12.qs"
            qs2.write_text("# ObjectiveOffset -1000000000000.000000000001\n1 1\n1 1 0\n", encoding="utf-8")
            p2 = subprocess.run(
                [str(BUILD_DIR / "wmb_qubo"), str(qs2), "2", "0"],
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn("lb=-1000000000000.0001", p2.stdout)
            self.assertIn("lb_floor_int=-1000000000001", p2.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
