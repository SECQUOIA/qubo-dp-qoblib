#!/usr/bin/env python3
"""Tests for Issue #1: budget-driven resource management in qubo_dp_unified."""

import json
import os
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BIN = REPO_ROOT / "build" / "qubo_dp_unified"


def eval_qubo(n, lin, edges, x_bits):
    total = 0
    for i in range(n):
        if x_bits[i]:
            total += lin[i]
    for u, v, w in edges:
        if x_bits[u] and x_bits[v]:
            total += w
    return total


def brute_force_opt(n, lin, edges):
    best = None
    for mask in range(1 << n):
        val = 0
        for i in range(n):
            if (mask >> i) & 1:
                val += lin[i]
        for u, v, w in edges:
            if ((mask >> u) & 1) and ((mask >> v) & 1):
                val += w
        if best is None or val < best:
            best = val
    return best


def format_problem(n, lin, edges, exact_int=1, ve_w=0, pruned_fw=0, wmb_wb=0, max_states=0, time_s=0.0):
    lines = [f"PROBLEM {n} {len(edges)} {exact_int} {ve_w} {pruned_fw} {wmb_wb} {max_states} {time_s}"]
    lines.append(" ".join(str(v) for v in lin))
    for u, v, w in edges:
        lines.append(f"{u} {v} {w}")
    return "\n".join(lines) + "\n"


def format_problem_budget(n, lin, edges, exact_int=1, mem_mib=0.0, time_s=0.0):
    lines = [f"PROBLEM_BUDGET {n} {len(edges)} {exact_int} {mem_mib} {time_s}"]
    lines.append(" ".join(str(v) for v in lin))
    for u, v, w in edges:
        lines.append(f"{u} {v} {w}")
    return "\n".join(lines) + "\n"


def run_solver(payload, cli_args=None, timeout=60):
    cmd = [str(BIN)] + (cli_args or [])
    proc = subprocess.run(
        cmd,
        input=payload + "QUIT\n",
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Solver exited {proc.returncode}\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
    results = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    return results


def make_zero_field_graph(n, edge_list):
    """Build exact zero-field QUBO (2*lin[u] + sum_v w_{uv} == 0) using even couplings."""
    lin = [0] * n
    edges = []
    for u, v, w_half in edge_list:
        w = 2 * w_half
        edges.append((u, v, w))
        lin[u] -= w_half
        lin[v] -= w_half
    return lin, edges


def make_random_graph(n, edge_prob, seed, zero_field=False):
    rng = random.Random(seed)
    raw_edges = []
    # Guarantee connectivity via a random tree first
    for i in range(1, n):
        p = rng.randrange(i)
        w = rng.choice([-7, -5, -3, -2, -1, 1, 2, 3, 5, 7])
        raw_edges.append((p, i, w))
    existing = {(min(u, v), max(u, v)) for u, v, _ in raw_edges}
    for u in range(n):
        for v in range(u + 1, n):
            if (u, v) not in existing and rng.random() < edge_prob:
                w = rng.choice([-6, -4, -2, -1, 1, 2, 4, 6])
                raw_edges.append((u, v, w))
                existing.add((u, v))
    if zero_field:
        return make_zero_field_graph(n, raw_edges)
    lin = [rng.randint(-9, 9) for _ in range(n)]
    return lin, raw_edges


def make_chain_graph(n):
    """Simple n-vertex path with alternating negative linear terms and positive couplings (exact opt known)."""
    # lin[i] = -2 for even i, +1 for odd i; edges (i, i+1) with w = +3
    # Setting x[even] = 1, x[odd] = 0 gives value -2 * ceil(n/2) and no edge penalty;
    # any odd vertex set to 1 adds >= +1 (+ possibly +3/+6), so x[even]=1, x[odd]=0 is uniquely optimal.
    lin = [-2 if i % 2 == 0 else 1 for i in range(n)]
    edges = [(i, i + 1, 3) for i in range(n - 1)]
    true_opt = -2 * ((n + 1) // 2)
    return lin, edges, true_opt


class TestIssue1ResourceBudgets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not BIN.exists():
            subprocess.run(["make", "-C", str(REPO_ROOT), "build/qubo_dp_unified"], check=True)

    def test_cli_help_and_unknown_option(self):
        proc = subprocess.run([str(BIN), "--help"], text=True, capture_output=True, check=False)
        self.assertEqual(proc.returncode, 0)
        for flag in ("--mem-limit-mib", "--time-limit-s", "--workers", "--threads", "--ckpt-dir"):
            self.assertIn(flag, proc.stderr)
        bad = subprocess.run([str(BIN), "--nonexistent-flag"], text=True, capture_output=True, check=False)
        self.assertNotEqual(bad.returncode, 0)

    def test_auto_ram_detection_and_workers_division(self):
        payload = format_problem_budget(3, [-1, -2, -3], [(0, 1, 4), (1, 2, 4)], time_s=2.0)
        r1 = run_solver(payload, ["--workers", "1"])[0]
        r2 = run_solver(payload, ["--workers", "2"])[0]
        self.assertGreater(r1["mem_limit_mib"], 64.0)
        # Available RAM can jitter slightly between runs; workers=2 should be roughly half of workers=1.
        ratio = r2["mem_limit_mib"] / r1["mem_limit_mib"]
        self.assertGreater(ratio, 0.40)
        self.assertLess(ratio, 0.60)
        self.assertEqual(r1["obj"], -4)
        self.assertEqual(r2["obj"], -4)

    def test_budget_derived_limits_scale_with_mem_and_time(self):
        payload = format_problem_budget(4, [-1, 1, -1, 1], [(0, 1, 2), (1, 2, 2), (2, 3, 2)])
        small = run_solver(payload, ["--mem-limit-mib", "16", "--time-limit-s", "4.0"])[0]
        large = run_solver(payload, ["--mem-limit-mib", "2048", "--time-limit-s", "120.0"])[0]
        self.assertEqual(small["mem_limit_mib"], 16.0)
        self.assertEqual(large["mem_limit_mib"], 2048.0)
        self.assertGreater(large["derived_ve_max_w"], small["derived_ve_max_w"])
        self.assertGreater(large["derived_dense_max_eff_w"], small["derived_dense_max_eff_w"])
        self.assertGreater(large["derived_max_states"], small["derived_max_states"])
        self.assertGreater(large["derived_wmb_wb"], small["derived_wmb_wb"])

    def test_persistent_mixed_problem_and_problem_budget_protocol(self):
        lin1, e1 = make_random_graph(10, 0.35, seed=101, zero_field=False)
        lin2, e2 = make_random_graph(10, 0.35, seed=102, zero_field=True)
        opt1 = brute_force_opt(10, lin1, e1)
        opt2 = brute_force_opt(10, lin2, e2)
        payload = (
            format_problem(10, lin1, e1, exact_int=1, ve_w=20, pruned_fw=48, wmb_wb=10, max_states=100000, time_s=5.0)
            + format_problem_budget(10, lin2, e2, exact_int=1, mem_mib=128.0, time_s=5.0)
        )
        res = run_solver(payload, ["--mem-limit-mib", "256"])
        self.assertEqual(len(res), 2)
        self.assertEqual(res[0]["obj"], opt1)
        self.assertEqual(res[0]["lb"], opt1)
        self.assertEqual(res[0]["mem_limit_mib"], 256.0)
        self.assertEqual(res[1]["obj"], opt2)
        self.assertEqual(res[1]["lb"], opt2)
        self.assertEqual(res[1]["mem_limit_mib"], 128.0)

    def test_oversized_input_streams_bounds_then_accepts_next_problem(self):
        # Neither the path's per-vertex data nor the clique's edge map fits in 1 MiB.
        n = 65536
        path = format_problem_budget(n, [-1] * n, [(i, i + 1, 1) for i in range(n - 1)], mem_mib=1)
        k = 140
        clique = format_problem_budget(k, [-0.25] * k, [(i, j, 1.0) for i in range(k)
                                      for j in range(i + 1, k)], exact_int=0, mem_mib=1)
        trivial = format_problem_budget(2, [-3, 1], [], mem_mib=1)
        isolates = format_problem_budget(n, [-1] * n, [], mem_mib=1)
        sparse, dense, isolated, last = run_solver(path + clique + isolates + trivial)
        for result, size, lower in ((sparse, n, -n), (dense, k, -0.25 * k), (isolated, n, -n)):
            self.assertEqual(result["status"], "MEM_LIMIT")
            self.assertTrue(result["hit_mem_limit"])
            self.assertEqual(result["x"], "0" * size)
            self.assertEqual(result["obj"], 0)
            self.assertEqual(result["lb"], lower)
        self.assertEqual(last["status"], "OPTIMAL_TRIVIAL")
        self.assertEqual(last["obj"], -3)

    def test_stage2_large_sparse_graph_exceeds_old_nc_cutoffs(self):
        # nc = 4500 exceeds old nc <= 600 (min-fill), nc <= 2500 (Stage 4), and nc <= 4000 (RCM) cutoffs
        n = 4500
        lin, edges, true_opt = make_chain_graph(n)
        payload = format_problem_budget(n, lin, edges, mem_mib=256.0, time_s=10.0)
        res = run_solver(payload)[0]
        self.assertEqual(res["status"], "OPTIMAL_EXACT_VE")
        self.assertEqual(res["obj"], true_opt)
        self.assertEqual(res["lb"], true_opt)
        x = [int(c) for c in res["x"]]
        self.assertEqual(eval_qubo(n, lin, edges, x), true_opt)

    def test_stage4_large_nc_gt_2500_solves_without_cutoff(self):
        n = 2600
        lin, edges, true_opt = make_chain_graph(n)
        payload = format_problem_budget(n, lin, edges, mem_mib=256.0, time_s=10.0)
        res = run_solver(payload, ["--ve-max-w", "0", "--dense-max-eff-w", "0", "--wmb-wb", "4"])[0]
        self.assertEqual(res["status"], "OPTIMAL_PRUNED_DP")
        self.assertEqual(res["pruned_comps"], 1)
        self.assertEqual(res["obj"], true_opt)
        self.assertEqual(res["lb"], true_opt)
        self.assertFalse(res["hit_mem_limit"])
        x = [int(c) for c in res["x"]]
        self.assertEqual(eval_qubo(n, lin, edges, x), true_opt)

    def test_stage3a_width_cap_under_ordering_time_pressure(self):
        # K(2, 20000) has minimum elimination width 2. Ordering can time out
        # updating the hubs, leaving a cheap index order that still needs width 2.
        n = 20002
        edges = [(u, v, -1) for u in range(n - 2) for v in (n - 2, n - 1)]
        payload = format_problem_budget(n, [0] * n, edges, mem_mib=64, time_s=0.1)
        res = run_solver(payload, ["--ve-max-w", "1", "--dense-max-eff-w", "0", "--pruned-max-fw", "0"])[0]
        self.assertEqual(res["ve_comps"], 0)
        self.assertIn(res["status"], ("SKIPPED_WIDTH", "TIME_LIMIT"))

    def test_stage3a_ve_budget_fallthrough_to_dense_fdp(self):
        # 5x5 grid has treewidth 5; forcing --ve-max-w 3 must fall through cleanly to Stage 3b
        n = 16
        lin, edges = make_random_graph(n, 0.45, seed=303, zero_field=False)
        opt = brute_force_opt(n, lin, edges)
        payload = format_problem_budget(n, lin, edges, mem_mib=128.0, time_s=10.0)
        res_ve = run_solver(payload)[0]
        self.assertEqual(res_ve["status"], "OPTIMAL_EXACT_VE")
        self.assertEqual(res_ve["obj"], opt)

        res_fall = run_solver(payload, ["--ve-max-w", "2"])[0]
        self.assertEqual(res_fall["status"], "OPTIMAL_DENSE_FDP")
        self.assertEqual(res_fall["dense_comps"], 1)
        self.assertEqual(res_fall["obj"], opt)
        self.assertEqual(res_fall["lb"], opt)
        self.assertFalse(res_fall["hit_mem_limit"])

    def test_stage3b_dense_fdp_inram_and_disk_ckpt_and_openmp_vs_bruteforce(self):
        cases = [
            ("non_zf_14", 14, 0.40, 401, False),
            ("zf_14", 14, 0.40, 402, True),
            ("non_zf_15", 15, 0.35, 403, False),
            ("zf_15", 15, 0.35, 404, True),
        ]
        with tempfile.TemporaryDirectory(prefix="qubo_dp_ckpt_test_") as ckpt_dir:
            for name, n, prob, seed, zf in cases:
                lin, edges = make_random_graph(n, prob, seed=seed, zero_field=zf)
                opt = brute_force_opt(n, lin, edges)
                payload = format_problem_budget(n, lin, edges, mem_mib=128.0, time_s=10.0)
                for force_ckpt in (False, True):
                    for threads in (1, 4):
                        args = ["--ve-max-w", "0", "--threads", str(threads), "--ckpt-dir", ckpt_dir]
                        if force_ckpt:
                            args.append("--force-ckpt")
                        res = run_solver(payload, args)[0]
                        self.assertEqual(res["status"], "OPTIMAL_DENSE_FDP", msg=f"{name} ckpt={force_ckpt} t={threads}")
                        self.assertEqual(res["obj"], opt, msg=f"{name} ckpt={force_ckpt} t={threads}")
                        self.assertEqual(res["lb"], opt, msg=f"{name} ckpt={force_ckpt} t={threads}")
                        self.assertEqual(res["used_disk_ckpt"], force_ckpt)
                        x = [int(c) for c in res["x"]]
                        self.assertEqual(eval_qubo(n, lin, edges, x), opt)
                        # Verify zero leftover checkpoint files
                        self.assertEqual(os.listdir(ckpt_dir), [])

    def test_stage3b_scatter_fallback_leave_cnt_gt_6(self):
        # Complete bipartite graph K_{8, 2}: 8 leaves all connect only to the same 2 hub nodes.
        # In frontier DP, when the second hub is processed, all 8 leaves (plus possibly hub) leave at once (leave_cnt >= 8 > 6),
        # exercising run_dense_step_scatter with uint64_t masks and bit-packed traceback.
        # Add 2 extra vertices attached to hubs so hubs don't trigger zero-field hub peeling (keep nc < 10 or test non-zf and zf).
        n = 11
        rng = random.Random(505)
        raw_edges = []
        # 8 vertices (0..7) each connected to vertices 8 and 9; vertex 10 connected to 9
        for u in range(8):
            raw_edges.append((u, 8, rng.choice([-3, -2, -1, 1, 2, 3])))
            raw_edges.append((u, 9, rng.choice([-3, -2, -1, 1, 2, 3])))
        raw_edges.append((8, 9, 2))
        raw_edges.append((9, 10, -2))

        with tempfile.TemporaryDirectory(prefix="qubo_dp_scatter_") as ckpt_dir:
            for zf in (False, True):
                if zf:
                    lin, edges = make_zero_field_graph(n, raw_edges)
                else:
                    lin = [rng.randint(-5, 5) for _ in range(n)]
                    edges = raw_edges
                opt = brute_force_opt(n, lin, edges)
                payload = format_problem_budget(n, lin, edges, mem_mib=128.0, time_s=10.0)
                for force_ckpt in (False, True):
                    args = ["--ve-max-w", "0", "--ckpt-dir", ckpt_dir]
                    if force_ckpt:
                        args.append("--force-ckpt")
                    res = run_solver(payload, args)[0]
                    self.assertEqual(res["status"], "OPTIMAL_DENSE_FDP")
                    self.assertEqual(res["obj"], opt)
                    self.assertEqual(res["lb"], opt)
                    x = [int(c) for c in res["x"]]
                    self.assertEqual(eval_qubo(n, lin, edges, x), opt)
                    self.assertEqual(os.listdir(ckpt_dir), [])

    def test_stage4_wide_key_gt_126_and_valid_bounds(self):
        # Complete graph K_132 has frontier width 131 > 126 under EVERY vertex ordering,
        # exercising Stage 4 WideKey dynamic bitset fallback without arbitrary fw <= 126 failure.
        n = 132
        rng = random.Random(606)
        lin = [rng.randint(-5, 5) for _ in range(n)]
        edges = []
        for u in range(n):
            for v in range(u + 1, n):
                edges.append((u, v, rng.choice([-2, -1, 1, 2])))
        payload = format_problem_budget(n, lin, edges, mem_mib=256.0, time_s=3.0)
        res = run_solver(payload, ["--ve-max-w", "0", "--dense-max-eff-w", "0", "--wmb-wb", "4", "--max-states", "128"])[0]
        self.assertGreater(res["fw"], 126)
        self.assertTrue(res["used_wide_key"])
        self.assertIn(res["status"], ("MEM_LIMIT", "TIME_LIMIT", "BOUND_ONLY", "OPTIMAL_PRUNED_DP"))
        self.assertIsNotNone(res["obj"])
        self.assertIsNotNone(res["lb"])
        self.assertLessEqual(res["lb"], res["obj"])
        x = [int(c) for c in res["x"]]
        self.assertEqual(eval_qubo(n, lin, edges, x), res["obj"])

    def test_stage4_suffix_budget_includes_small_factor_storage(self):
        # Width 1 produces 383,306 retained unary terms on K132. Their values
        # alone fit, but their indices and vector descriptors do not.
        n = 132
        lin = [-1] * n
        edges = [(u, v, 1) for u in range(n) for v in range(u + 1, n)]
        payload = format_problem_budget(n, lin, edges, mem_mib=24, time_s=4)
        res = run_solver(payload, ["--wmb-wb", "1"])[0]
        self.assertEqual(res["status"], "MEM_LIMIT")
        self.assertTrue(res["hit_mem_limit"])
        self.assertFalse(res["used_wide_key"])
        # Selecting k vertices costs k(k-1)/2 - k, minimized at k=1 or 2.
        self.assertLessEqual(res["lb"], -1)
        self.assertGreaterEqual(res["obj"], -1)
        self.assertEqual(eval_qubo(n, lin, edges, list(map(int, res["x"]))), res["obj"])

    def test_stage4_deadline_during_large_mini_bucket(self):
        # The first WMB elimination alone would do over 200 million updates.
        n = 201
        edges = [(u, v, 1) for u in range(n) for v in range(u + 1, n)]
        payload = format_problem_budget(n, [-1] * n, edges, mem_mib=2048, time_s=0.02)
        res = run_solver(payload, ["--wmb-wb", "20"], timeout=5)[0]
        self.assertEqual(res["status"], "TIME_LIMIT")
        self.assertLess(res["wmb_s"], 0.5)
        self.assertLessEqual(res["lb"], -1)
        self.assertGreaterEqual(res["obj"], -1)

    def test_graceful_mem_limit_reporting_with_valid_bounds(self):
        # Frustrated 26-vertex 50%-density graph: get exact opt via Stage 3a/3b or large budget,
        # then force Stage 4 with tiny max_states -> MEM_LIMIT + certified lb <= opt <= obj
        n = 26
        lin, edges = make_random_graph(n, 0.50, seed=707, zero_field=True)
        payload = format_problem_budget(n, lin, edges, mem_mib=256.0, time_s=10.0)
        exact = run_solver(payload)[0]
        self.assertIn(exact["status"], ("OPTIMAL_EXACT_VE", "OPTIMAL_DENSE_FDP", "OPTIMAL_PRUNED_DP"))
        opt = exact["obj"]
        res = run_solver(payload, ["--ve-max-w", "0", "--dense-max-eff-w", "0", "--wmb-wb", "2", "--max-states", "8"])[0]
        self.assertEqual(res["status"], "MEM_LIMIT")
        self.assertTrue(res["hit_mem_limit"])
        self.assertIsNotNone(res["obj"])
        self.assertIsNotNone(res["lb"])
        self.assertLessEqual(res["lb"], opt)
        self.assertLessEqual(opt, res["obj"])
        x = [int(c) for c in res["x"]]
        self.assertEqual(eval_qubo(n, lin, edges, x), res["obj"])

    def test_graceful_time_limit_reporting_with_valid_bounds(self):
        # Hard 50-vertex random graph with tiny time budget -> TIME_LIMIT + valid primal & certified dual bound
        n = 50
        lin, edges = make_random_graph(n, 0.35, seed=808, zero_field=False)
        payload = format_problem_budget(n, lin, edges, mem_mib=256.0, time_s=0.02)
        res = run_solver(payload, ["--ve-max-w", "0", "--dense-max-eff-w", "0", "--wmb-wb", "8"])[0]
        self.assertEqual(res["status"], "TIME_LIMIT")
        self.assertTrue(res["hit_time_limit"])
        self.assertIsNotNone(res["obj"])
        self.assertIsNotNone(res["lb"])
        self.assertLessEqual(res["lb"], res["obj"])
        x = [int(c) for c in res["x"]]
        self.assertEqual(eval_qubo(n, lin, edges, x), res["obj"])

    def test_tight_mem_budget_caps_ve_and_dense_and_reports_mem_limit(self):
        # Tight 1 MiB budget on a dense 24-vertex graph (width > derived ve/dense caps, Stage 4 capped)
        n = 24
        lin, edges = make_random_graph(n, 0.55, seed=909, zero_field=False)
        payload = format_problem_budget(n, lin, edges, mem_mib=1.0, time_s=5.0)
        res = run_solver(payload)[0]
        self.assertEqual(res["mem_limit_mib"], 1.0)
        self.assertIn(res["status"], ("MEM_LIMIT", "OPTIMAL_PRUNED_DP"))
        self.assertIsNotNone(res["obj"])
        self.assertIsNotNone(res["lb"])
        self.assertLessEqual(res["lb"], res["obj"])
        x = [int(c) for c in res["x"]]
        self.assertEqual(eval_qubo(n, lin, edges, x), res["obj"])

    def test_dense_fdp_large_prefix_exceeds_half_inf64_exact_optimum(self):
        """Regression for Round-1 F4: prefix cost 6e17 > INF64/2 must not be discarded as unreachable."""
        lin = [600_000_000_000_000_000, 600_000_000_000_000_000]
        edges = [(0, 1, -1_200_000_000_000_000_001)]
        payload = format_problem_budget(2, lin, edges, exact_int=1, mem_mib=128.0, time_s=5.0)
        res = run_solver(payload, ["--ve-max-w", "0"])[0]
        self.assertEqual(res["status"], "OPTIMAL_DENSE_FDP")
        self.assertEqual(res["obj"], -1)
        self.assertEqual(res["lb"], -1)
        self.assertEqual(res["x"], "11")

    def test_wmb_early_abort_large_negative_triv_lb_below_neg_inf64(self):
        """Regression for Round-1 F4: early WMB memory abort with lin=-2^61 must report lb <= -2^61."""
        n = 120
        lin = [0] * n
        lin[0] = -(1 << 61)
        edges = [(u, v, 1) for u in range(n) for v in range(u + 1, n)]
        payload = format_problem_budget(n, lin, edges, exact_int=1, mem_mib=1.0, time_s=5.0)
        res = run_solver(payload, ["--ve-max-w", "0", "--dense-max-eff-w", "0", "--wmb-wb", "9"])[0]
        self.assertEqual(res["status"], "MEM_LIMIT")
        self.assertTrue(res["hit_mem_limit"])
        self.assertLessEqual(res["lb"], -(1 << 61))
        self.assertLessEqual(res["lb"], res["obj"])

    def test_float64_high_degeneracy_and_mixed_component_budget_exits_emit_valid_bounds(self):
        """Regression for Round-1 F2: float64 K_70 and disjoint K_17+K_70 emit MEM_LIMIT with non-null valid bounds."""
        # Disjoint K_17 (verts 0..16) and K_70 (verts 17..86), all edge weights +1, lin = -0.5
        n = 87
        lin = [-0.5] * n
        edges = (
            [(u, v, 1.0) for u in range(17) for v in range(u + 1, 17)]
            + [(17 + u, 17 + v, 1.0) for u in range(70) for v in range(u + 1, 70)]
        )
        payload = format_problem_budget(n, lin, edges, exact_int=0, mem_mib=1.0, time_s=5.0)
        res = run_solver(payload)[0]
        self.assertEqual(res["status"], "MEM_LIMIT")
        self.assertTrue(res["hit_mem_limit"])
        self.assertIsNotNone(res["obj"])
        self.assertIsNotNone(res["lb"])
        self.assertIsNotNone(res["x"])
        self.assertLessEqual(res["lb"], res["obj"])
        self.assertLessEqual(res["lb"], -0.5 * n + 1e-12)

    def test_float64_partial_lower_bound_includes_roundoff_in_completed_ve(self):
        # VE loses two unit contributions on the first component. The separate
        # K17 cannot fit, so its partial result needs a safe global lower bound.
        n = 19
        lin = [-(2**53), -1] + [0] * 17
        edges = [(0, 1, -1)] + [(u, v, 1) for u in range(2, n) for v in range(u + 1, n)]
        payload = format_problem_budget(n, lin, edges, exact_int=0, mem_mib=1, time_s=5)
        res = run_solver(payload)[0]
        self.assertEqual(res["status"], "MEM_LIMIT")
        self.assertEqual(res["ve_comps"], 1)
        self.assertLessEqual(res["lb"], -(2**53) - 2)
        self.assertGreaterEqual(res["obj"], -(2**53) - 2)

    def test_partial_primal_rounds_outward_on_isolates_and_ve(self):
        for coeffs, edges in (([-2**53, -3, -3], []), ([-2**53, -3], [(0, 1, -3)])):
            n = len(coeffs) + 17
            lin = coeffs + [0] * 17
            edges += [(i, j, 1) for i in range(len(coeffs), n) for j in range(i+1, n)]
            result = run_solver(format_problem_budget(n, lin, edges, exact_int=0, mem_mib=1, time_s=5))[0]
            self.assertEqual(result["status"], "MEM_LIMIT")
            self.assertLessEqual(result["lb"], -(2**53) - 6)
            self.assertGreaterEqual(result["obj"], eval_qubo(n, lin, edges, list(map(int, result["x"]))))

    def test_float64_tiny_negative_bound_not_truncated_to_zero(self):
        """Regression for Round-1 F4: -1e-16 lower bound must serialize with defaultfloat precision (<= -1e-16)."""
        lin = [0.0, 0.0]
        edges = [(0, 1, -1e-16)]
        # Tiny 1e-9s budget triggers immediate TIME_LIMIT fallback -> lb must remain <= -1e-16
        payload = format_problem_budget(2, lin, edges, exact_int=0, mem_mib=128.0, time_s=1e-9)
        res = run_solver(payload)[0]
        self.assertIn(res["status"], ("TIME_LIMIT", "OPTIMAL_EXACT_VE"))
        self.assertIsNotNone(res["lb"])
        self.assertLessEqual(res["lb"], -1e-16)

    def test_default_cascade_time_limit_does_not_pollute_hit_mem_limit_and_explicit_fw_skip(self):
        """Regression for Round-1 F2: normal Stage 3a/3b -> Stage 4 fallthrough does not falsely set hit_mem_limit."""
        n = 50
        lin, edges = make_random_graph(n, 0.35, seed=808, zero_field=False)
        payload = format_problem_budget(n, lin, edges, mem_mib=256.0, time_s=0.02)
        res = run_solver(payload)[0]
        self.assertEqual(res["status"], "TIME_LIMIT")
        self.assertTrue(res["hit_time_limit"])
        self.assertFalse(res["hit_mem_limit"])
        self.assertIsNotNone(res["obj"])
        self.assertIsNotNone(res["lb"])
        self.assertLessEqual(res["lb"], res["obj"])

        # Explicit --pruned-max-fw below component fw should report SKIPPED_WIDTH, NOT MEM_LIMIT
        n2 = 30
        lin2, edges2 = make_random_graph(n2, 0.65, seed=812, zero_field=False)
        payload2 = format_problem_budget(n2, lin2, edges2, mem_mib=16.0, time_s=5.0)
        res_skip = run_solver(payload2, ["--pruned-max-fw", "5"])[0]
        self.assertEqual(res_skip["status"], "SKIPPED_WIDTH")
        self.assertFalse(res_skip["hit_mem_limit"])

    def test_cli_numeric_validation_rejects_inf_negative_and_garbage(self):
        """Regression for Round-1 F6: non-finite, negative, and malformed numeric CLI args exit non-zero cleanly."""
        bad_invocations = [
            ["--mem-limit-mib", "inf"],
            ["--mem-limit-mib", "nan"],
            ["--mem-limit-mib", "1e20"],
            ["--mem-limit-mib", "-5"],
            ["--mem-limit-mib", "16abc"],
            ["--time-limit-s", "inf"],
            ["--time-limit-s", "0"],
            ["--max-states", "-1"],
            ["--workers", "0"],
            ["--threads", "-2"],
        ]
        for args in bad_invocations:
            proc = subprocess.run([str(BIN)] + args, input="QUIT\n", text=True, capture_output=True, check=False)
            self.assertNotEqual(proc.returncode, 0, f"Expected non-zero exit for {args}")
            self.assertIn("ERROR", proc.stderr, f"Missing ERROR message for {args}")

    def test_scatter_parallel_gather_and_wide_key_branch_coverage_vs_bruteforce(self):
        """Regression for Round-1 F9: verify scatter_steps > 0, parallel_gather_steps > 0, and WideKey exact parity."""
        # 1) Nonzero-field K_7 forces leave_cnt = 7 > 6 at the final step (scatter_steps > 0)
        n_k7 = 7
        rng = random.Random(777)
        lin7 = [rng.randint(-8, 8) for _ in range(n_k7)]
        edges7 = [(u, v, rng.randint(-6, 6) or 1) for u in range(n_k7) for v in range(u + 1, n_k7)]
        opt7 = brute_force_opt(n_k7, lin7, edges7)
        p7 = format_problem_budget(n_k7, lin7, edges7, mem_mib=128.0, time_s=5.0)
        r7 = run_solver(p7, ["--ve-max-w", "0"])[0]
        self.assertEqual(r7["status"], "OPTIMAL_DENSE_FDP")
        self.assertGreater(r7["scatter_steps"], 0)
        self.assertEqual(r7["obj"], opt7)

        # 2) Nonzero-field K_14 has cur_sz >= 4096 during gather steps -> parallel_gather_steps > 0
        n_k14 = 14
        lin14 = [rng.randint(-8, 8) for _ in range(n_k14)]
        edges14 = [(u, v, rng.randint(-5, 5) or 1) for u in range(n_k14) for v in range(u + 1, n_k14)]
        opt14 = brute_force_opt(n_k14, lin14, edges14)
        p14 = format_problem_budget(n_k14, lin14, edges14, mem_mib=128.0, time_s=10.0)
        r14 = run_solver(p14, ["--ve-max-w", "0", "--threads", "4"])[0]
        self.assertEqual(r14["status"], "OPTIMAL_DENSE_FDP")
        self.assertGreater(r14["parallel_gather_steps"], 0)
        self.assertEqual(r14["obj"], opt14)
        serial = run_solver(p14, ["--ve-max-w", "0", "--threads", "1"])[0]
        self.assertEqual(serial["parallel_gather_steps"], 0)
        self.assertEqual(serial["obj"], opt14)

        # 3) --force-wide-key exercises WideKey forward DP vs brute force on non-zf and zf graphs
        for zf in (False, True):
            linw, edgesw = make_random_graph(11, 0.45, seed=911 + int(zf), zero_field=zf)
            optw = brute_force_opt(11, linw, edgesw)
            pw = format_problem_budget(11, linw, edgesw, mem_mib=128.0, time_s=5.0)
            rw = run_solver(pw, ["--ve-max-w", "0", "--dense-max-eff-w", "0", "--wmb-wb", "3", "--force-wide-key"])[0]
            self.assertEqual(rw["status"], "OPTIMAL_PRUNED_DP")
            self.assertTrue(rw["used_wide_key"])
            self.assertEqual(rw["obj"], optw)
            self.assertEqual(rw["lb"], optw)

    def test_unwritable_ckpt_dir_falls_back_gracefully_and_large_path_fast_timeout(self):
        """Regression for Round-1 F1 & F7: bad --ckpt-dir falls back cleanly; large 25k path does not hang O(n^2)."""
        lin, edges = make_random_graph(12, 0.40, seed=555, zero_field=False)
        opt = brute_force_opt(12, lin, edges)
        p = format_problem_budget(12, lin, edges, mem_mib=128.0, time_s=5.0)
        res = run_solver(p, ["--ve-max-w", "0", "--force-ckpt", "--ckpt-dir", "/nonexistent_ckpt_dir_xyz_999"])[0]
        self.assertEqual(res["status"], "OPTIMAL_PRUNED_DP")
        self.assertEqual(res["obj"], opt)

        # 25,000-vertex path with 0.05s budget must not hang in O(n^2) detect_thin_levels or frontier build
        n_big = 25_000
        lin_b, edges_b, _ = make_chain_graph(n_big)
        pb = format_problem_budget(n_big, lin_b, edges_b, mem_mib=16.0, time_s=0.05)
        rb = run_solver(pb, ["--ve-max-w", "0", "--dense-max-eff-w", "0"], timeout=10)[0]
        self.assertIn(rb["status"], ("TIME_LIMIT", "MEM_LIMIT", "OPTIMAL_PRUNED_DP"))
        self.assertIsNotNone(rb["obj"])
        self.assertIsNotNone(rb["lb"])
        self.assertLessEqual(rb["lb"], rb["obj"])

    def test_legacy_problem_zero_width_preserved_vs_negative_auto(self):
        """Regression for Round-1 F8: PROBLEM ve_max_w=0 disables Stage 3a; -1 auto-derives."""
        lin, edges = make_random_graph(10, 0.35, seed=123, zero_field=False)
        opt = brute_force_opt(10, lin, edges)
        p_zero = format_problem(10, lin, edges, exact_int=1, ve_w=0, pruned_fw=-1, wmb_wb=-1, max_states=0, time_s=5.0)
        r_zero = run_solver(p_zero)[0]
        self.assertEqual(r_zero["ve_comps"], 0)
        self.assertEqual(r_zero["obj"], opt)

        p_auto = format_problem(10, lin, edges, exact_int=1, ve_w=-1, pruned_fw=-1, wmb_wb=-1, max_states=0, time_s=5.0)
        r_auto = run_solver(p_auto)[0]
        self.assertEqual(r_auto["status"], "OPTIMAL_EXACT_VE")
        self.assertEqual(r_auto["ve_comps"], 1)
        self.assertEqual(r_auto["obj"], opt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
