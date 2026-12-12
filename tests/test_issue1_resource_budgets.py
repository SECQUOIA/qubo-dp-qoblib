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


if __name__ == "__main__":
    unittest.main(verbosity=2)
