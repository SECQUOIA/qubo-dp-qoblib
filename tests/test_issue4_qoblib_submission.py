#!/usr/bin/env python3
"""Tests for Issue #4: a050 raw-QUBO structural verification, solver guards, and QOBLIB submission cleanup."""

import gzip
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))
sys.path.insert(0, str(REPO_ROOT / "qoblib-submission"))

import portfolio_a050_common as common  # noqa: E402
import generate_qoblib_submission as gen  # noqa: E402


def build_synthetic_portfolio_qs(
    *,
    n_assets: int = 2,
    copies: int = 3,
    T: int = 3,
    C_CASH: int = 3,
    B_MAX: int = 2,
    P7: int = 10_000_000,
    y_rate: int = -10,
    cross_val: int = -4,
    mutate=None,
) -> str:
    """Build a small valid portfolio .qs text with exact penalty decomposition and 3-unit twin symmetry."""
    n_asset_slots = 2 * n_assets * copies
    y_weights = [1, 2, 4]
    s2_weights = [1, 2]
    bsz = n_asset_slots + len(y_weights) + len(s2_weights)
    n = T * bsz

    ac2 = np.zeros(bsz, dtype=np.int64)
    ac3 = np.zeros(bsz, dtype=np.int64)
    for a in range(n_assets):
        for m in range(copies):
            ac2[2 * copies * a + 2 * m] = 1
            ac2[2 * copies * a + 2 * m + 1] = -1
            ac3[2 * copies * a + 2 * m] = 1
            ac3[2 * copies * a + 2 * m + 1] = 1
    y_slots = [(n_asset_slots + idx, w) for idx, w in enumerate(y_weights)]
    s2_slots = [(n_asset_slots + len(y_weights) + idx, w) for idx, w in enumerate(s2_weights)]
    for s, w in y_slots:
        ac2[s] = w
    for s, w in s2_slots:
        ac3[s] = w

    pen_lin_b = P7 * (ac2**2 - 2 * C_CASH * ac2 + ac3**2 - 2 * B_MAX * ac3)
    pen_Q_b = 2 * P7 * (np.outer(ac2, ac2) + np.outer(ac3, ac3))
    np.fill_diagonal(pen_Q_b, 0)

    lin = np.zeros(n, dtype=np.int64)
    Q = {}  # (i, j) with i < j -> expanded q (must be even so .qs v = q // 2 is exact)

    for t in range(T):
        base = t * bsz
        nl = np.zeros(bsz, dtype=np.int64)
        nQ = np.zeros((bsz, bsz), dtype=np.int64)
        for a in range(n_assets):
            for par in (0, 1):
                g = 2 * a + par
                for m in range(copies):
                    nl[2 * copies * a + 2 * m + par] = -50 + 7 * g
                for m1 in range(copies):
                    for m2 in range(m1 + 1, copies):
                        u = 2 * copies * a + 2 * m1 + par
                        v = 2 * copies * a + 2 * m2 + par
                        nQ[u, v] = 6
                        nQ[v, u] = 6
        # Symmetric inter-group non-penalty coupling between group 0 and group 2
        for m1 in range(copies):
            for m2 in range(copies):
                u = 2 * copies * 0 + 2 * m1 + 0
                v = 2 * copies * 1 + 2 * m2 + 0
                nQ[u, v] = 4
                nQ[v, u] = 4
        for s, w in y_slots:
            nl[s] = w * y_rate

        tot_lin = pen_lin_b + nl
        tot_Q = pen_Q_b + nQ
        for s in range(bsz):
            lin[base + s] = tot_lin[s]
        for s1 in range(bsz):
            for s2 in range(s1 + 1, bsz):
                if tot_Q[s1, s2] != 0:
                    Q[(base + s1, base + s2)] = int(tot_Q[s1, s2])

    # Cross-period couplings for adjacent periods on matching asset slots
    for t in range(T - 1):
        for s in range(n_asset_slots):
            Q[(t * bsz + s, (t + 1) * bsz + s)] = cross_val

    offset = T * P7 * (C_CASH**2 + B_MAX**2)
    if mutate is not None:
        mutate(lin, Q, bsz, n_asset_slots, y_slots, s2_slots)

    entries = []
    for i in range(n):
        if lin[i] != 0:
            entries.append((i + 1, i + 1, int(lin[i])))
    for (i, j), q in sorted(Q.items()):
        if q != 0:
            if q % 2 != 0:
                # Encode odd q via a deliberate malformed/test entry? Wait: .qs stores v where q = 2*v;
                # to inject an odd cross_q we'd need a raw override. All standard .qs files have even q = 2*v.
                raise ValueError("Use raw text injection to test odd q")
            entries.append((i + 1, j + 1, q // 2))

    out = [f"# ObjectiveOffset {offset}", f"{n} {len(entries)}"]
    for i, j, v in entries:
        out.append(f"{i} {j} {v}")
    return "\n".join(out) + "\n"


class TestIssue4StructuralVerification(unittest.TestCase):
    def _parse_text(self, qs_text: str, **kwargs):
        with tempfile.NamedTemporaryFile("w", suffix=".qs", delete=False, encoding="utf-8") as f:
            f.write(qs_text)
            tmp_path = f.name
        try:
            return common.parse_and_verify_a050_qubo(tmp_path, n_assets=2, copies=3, **kwargs)
        finally:
            os.unlink(tmp_path)

    def test_valid_synthetic_instance_passes_and_eval_matches(self):
        qs = build_synthetic_portfolio_qs()
        inst = self._parse_text(qs)
        self.assertEqual(inst.T, 3)
        self.assertEqual(inst.C_CASH, 3)
        self.assertEqual(inst.B_MAX, 2)
        k_zero = np.zeros((inst.T, inst.G), dtype=int)
        # All-cash feasible portfolio: y = C_CASH = 3, y_rate = -10 => -30 per period => -90 total
        self.assertEqual(inst.eval_raw_from_k(k_zero), -90)

    def test_rejects_broken_linear_twin_copy_m2(self):
        def mut(lin, Q, bsz, n_asset_slots, y_slots, s2_slots):
            # Copy m=2 of asset 0, par 0 is slot 4 (ignored by old m=0-only readers!)
            lin[4] += 5

        with self.assertRaisesRegex(ValueError, "linear twin symmetry"):
            self._parse_text(build_synthetic_portfolio_qs(mutate=mut))

    def test_rejects_broken_intra_group_quadratic_copy_1_2(self):
        def mut(lin, Q, bsz, n_asset_slots, y_slots, s2_slots):
            # Pair (m=1, m=2) = (2, 4) for group 0 (old code only read (0, 2)!)
            Q[(2, 4)] += 4

        with self.assertRaisesRegex(ValueError, "intra-group quadratic twin symmetry"):
            self._parse_text(build_synthetic_portfolio_qs(mutate=mut))

    def test_rejects_broken_inter_group_quadratic_copy_m2(self):
        def mut(lin, Q, bsz, n_asset_slots, y_slots, s2_slots):
            # Copy m=2 of group 0 (slot 4) to copy m=2 of group 2 (slot 10)
            Q[(4, 10)] += 2

        with self.assertRaisesRegex(ValueError, "inter-group quadratic twin symmetry"):
            self._parse_text(build_synthetic_portfolio_qs(mutate=mut))

    def test_rejects_cross_period_twin_asymmetry(self):
        def mut(lin, Q, bsz, n_asset_slots, y_slots, s2_slots):
            # Change only copy m=2 (slot 4) cross-period coupling between t=0 and t=1
            Q[(4, bsz + 4)] = -8

        with self.assertRaisesRegex(ValueError, "Cross-period twin asymmetry"):
            self._parse_text(build_synthetic_portfolio_qs(mutate=mut))

    def test_rejects_positive_cross_period_coupling(self):
        with self.assertRaisesRegex(ValueError, "Positive cross-period coupling"):
            self._parse_text(build_synthetic_portfolio_qs(cross_val=4))

    def test_rejects_non_adjacent_cross_period_edge(self):
        def mut(lin, Q, bsz, n_asset_slots, y_slots, s2_slots):
            Q[(0, 2 * bsz + 0)] = -2

        with self.assertRaisesRegex(ValueError, "Non-adjacent cross-period edge"):
            self._parse_text(build_synthetic_portfolio_qs(mutate=mut))

    def test_rejects_mismatched_slot_cross_period_edge(self):
        def mut(lin, Q, bsz, n_asset_slots, y_slots, s2_slots):
            Q[(0, bsz + 1)] = -2

        with self.assertRaisesRegex(ValueError, "mismatched slots"):
            self._parse_text(build_synthetic_portfolio_qs(mutate=mut))

    def test_rejects_budget_slack_nonzero_linear_and_quadratic(self):
        def mut_lin(lin, Q, bsz, n_asset_slots, y_slots, s2_slots):
            s_idx = s2_slots[1][0]
            lin[bsz + s_idx] += 3

        with self.assertRaisesRegex(ValueError, "budget slack slot .* non-zero linear"):
            self._parse_text(build_synthetic_portfolio_qs(mutate=mut_lin))

        def mut_q(lin, Q, bsz, n_asset_slots, y_slots, s2_slots):
            s_idx = s2_slots[0][0]
            Q[(2, s_idx)] += 2

        with self.assertRaisesRegex(ValueError, "budget slack slot .* non-zero quadratic"):
            self._parse_text(build_synthetic_portfolio_qs(mutate=mut_q))

    def test_valid_single_period_t1_and_duplicate_entry_aggregation(self):
        # Single period T == 1 and duplicate off-diagonal entries summing to exact expected values
        txt_t1 = build_synthetic_portfolio_qs(T=1)
        inst = self._parse_text(txt_t1)
        self.assertEqual(inst.T, 1)
        self.assertEqual(inst.cross_q.shape, (0, inst.G))

        # Duplicate entry splitting: split first non-zero off-diagonal line into two half-entries
        lines = txt_t1.splitlines()
        new_lines = []
        split_done = False
        for ln in lines:
            if not split_done and ln and not ln.startswith("#"):
                parts = ln.split()
                if len(parts) == 3 and parts[0] != parts[1]:
                    v = int(parts[2])
                    if v % 2 == 0 and v != 0:
                        new_lines.append(f"{parts[0]} {parts[1]} {v // 2}")
                        new_lines.append(f"{parts[0]} {parts[1]} {v // 2}")
                        split_done = True
                        continue
            new_lines.append(ln)
        self.assertTrue(split_done)
        # Update declared entry count in header
        for idx, ln in enumerate(new_lines):
            if ln and not ln.startswith("#"):
                n_s, m_s = ln.split()
                new_lines[idx] = f"{n_s} {int(m_s) + 1}"
                break
        inst_dup = self._parse_text("\n".join(new_lines) + "\n")
        self.assertEqual(inst_dup.T, 1)
        self.assertEqual(inst_dup.infeas_lb, inst.infeas_lb)

    def test_rejects_incorrect_raw_count_even_when_remaining_terms_are_symmetric(self):
        lines = build_synthetic_portfolio_qs(T=2).splitlines()
        # Drop the entire group of three matching cross-period edges.
        kept = [line for line in lines if line.split()[:2] not in [["1", "18"], ["3", "20"], ["5", "22"]]]
        self.assertEqual(len(lines) - len(kept), 3)
        with self.assertRaisesRegex(ValueError, "entry count mismatch"):
            self._parse_text("\n".join(kept))

    def test_rejects_offset_that_erases_single_unit_improvements(self):
        text = build_synthetic_portfolio_qs(T=1)
        with self.assertRaisesRegex(ValueError, "ObjectiveOffset"):
            self._parse_text(f"# ObjectiveOffset {2**57}\n" + text.split("\n", 1)[1])

    def test_rejects_overflow_in_duplicate_diagonal_totals(self):
        lines = build_synthetic_portfolio_qs(T=1).splitlines()
        n, count = map(int, lines[1].split())
        lines[1] = f"{n} {count + 4}"
        lines.extend([f"1 1 {-2**62}"] * 4)
        with self.assertRaisesRegex(ValueError, "coefficient exceeds"):
            self._parse_text("\n".join(lines))

    def test_budget_slack_can_require_a_positive_holding(self):
        import highspy
        import portfolio_a050_exact_oa as oa

        def positive_cost(lin, Q, bsz, n_asset_slots, y_slots, s2_slots):
            lin[:n_asset_slots] += 100

        # Slack weights 1 and 2 encode at most 3. With B_MAX=4, zero holdings are infeasible.
        txt = build_synthetic_portfolio_qs(T=1, n_assets=50, B_MAX=4, y_rate=0, mutate=positive_cost)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "positive.qs"
            path.write_text(txt, encoding="utf-8")
            highspy.Highs.resetGlobalScheduler(True)
            self.addCleanup(highspy.Highs.resetGlobalScheduler, True)
            result = oa.solve_a050_exact_oa(str(path), time_lim_total=5, threads=1)
        self.assertEqual(result["raw_ub"], 50)
        self.assertTrue(result["closed"])

    def test_infeas_branch_caps_global_qubo_lower_bound(self):
        """Regression for Round-1 B2: global QUBO LB must be min(L_OA, L_infeas)."""
        # Build 1-period n_assets=50 synthetic instance where infeasible point beats feasible optimum:
        # B=4, C=10, huge negative non-penalty asset linear (-2e6 on all 300 asset slots -> -6e8 << -P7).
        def mut_huge_neg(lin, Q, bsz, n_asset_slots, y_slots, s2_slots):
            for i in range(n_asset_slots):
                lin[i] -= 2_000_000

        txt = build_synthetic_portfolio_qs(T=1, n_assets=50, B_MAX=4, C_CASH=10, mutate=mut_huge_neg)
        with tempfile.TemporaryDirectory() as td:
            qs_p = Path(td) / "infeas_beats.qs"
            qs_p.write_text(txt, encoding="utf-8")
            import portfolio_a050_exact_oa as oa
            res = oa.solve_a050_exact_oa(str(qs_p), time_lim_total=10.0, threads=4)
            # Infeasible bound is strictly below OA feasible bound: global cert_lb must be capped at infeas_lb!
            self.assertLess(res["infeas_lb"], res["oa_lb"])
            self.assertLessEqual(res["cert_lb"], res["infeas_lb"] + 0.1)
            self.assertFalse(res["closed"])

    def test_rejects_cash_slack_non_proportional_and_quadratic(self):
        def mut_prop(lin, Q, bsz, n_asset_slots, y_slots, s2_slots):
            s_idx = y_slots[1][0]  # weight 2
            lin[s_idx] += 1  # breaks nl == 2 * y_rate

        with self.assertRaisesRegex(ValueError, "violates proportionality"):
            self._parse_text(build_synthetic_portfolio_qs(mutate=mut_prop))

        def mut_q(lin, Q, bsz, n_asset_slots, y_slots, s2_slots):
            s_idx = y_slots[0][0]
            Q[(2, s_idx)] += 2

        with self.assertRaisesRegex(ValueError, "cash slack slot .* non-zero quadratic"):
            self._parse_text(build_synthetic_portfolio_qs(mutate=mut_q))


class TestIssue4BoundsAndSubmissionHygiene(unittest.TestCase):
    def test_floor_bound_toward_negative_infinity(self):
        from decimal import Decimal
        # Negative values must floor away from 0 (more negative), never round toward 0!
        self.assertEqual(common.floor_bound(-417944.6401, 2), -417944.65)
        self.assertEqual(common.floor_bound(-478956.00001, 4), -478956.0001)
        self.assertEqual(common.floor_bound(-100.0, 2), -100.0)
        self.assertEqual(common.floor_bound(12.3499, 2), 12.34)
        # Exact binary float Decimal(val) flooring never rounds upward even by < 1 ULP:
        # binary64(-594866.1417) is -594866.1417000000365..., so exact flooring yields -594866.1418.
        v = -417944.64
        self.assertLessEqual(Decimal(str(common.floor_bound(v, 4))), Decimal(v))
        self.assertEqual(common.floor_bound_decimal(-594866.1417, 4), Decimal("-594866.1418"))
        # Exact Decimal margin arithmetic preserves 0.8583 instead of losing 0.0001 to float subtraction:
        # float(-594866.14169) floors to Decimal("-594866.1417"), and Decimal subtraction gives exact 0.8583!
        cert_dec = common.floor_bound_decimal(-594866.14169, 4)
        self.assertEqual(cert_dec, Decimal("-594866.1417"))
        self.assertEqual(cert_dec - Decimal(-594867), Decimal("0.8583"))
        # Generator conservatively floors unproved bounds
        self.assertEqual(gen.format_floored_bound(-417944.64004, 4), "-417944.6401")

    def test_validate_sub_name_and_safe_overwrite_guard(self):
        def publish_empty(*args, **kwargs):
            with gen.staged_submission_root(*args, **kwargs) as (_, target):
                return target

        self.assertEqual(gen.validate_sub_name("20261214_TwinDP_SpectralOA_BernalGusev"), "20261214_TwinDP_SpectralOA_BernalGusev")
        for bad in ("", ".", "..", "../escape", "a/b", "a\\b", "/tmp/evil", "bad name", "trailing_nl\n"):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                gen.validate_sub_name(bad)

        with tempfile.TemporaryDirectory() as tmpdir:
            created = publish_empty(tmpdir, "valid_sub", flag="--portfolio-dir", overwrite=False)
            sentinel = Path(created) / "keep.txt"
            sentinel.write_text("ok", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                publish_empty(tmpdir, "valid_sub", flag="--portfolio-dir", overwrite=False)
            self.assertTrue(sentinel.exists())
            publish_empty(tmpdir, "valid_sub", flag="--portfolio-dir", overwrite=True)
            self.assertFalse(sentinel.exists())

            # Round-1 B1: symlink to sibling directory must NEVER be deleted via --overwrite!
            sibling = Path(tmpdir) / "existing_sibling"
            sibling.mkdir()
            sib_keep = sibling / "precious.txt"
            sib_keep.write_text("do not delete", encoding="utf-8")
            sym = Path(tmpdir) / "sym_sub"
            sym.symlink_to(sibling)
            with self.assertRaisesRegex(ValueError, "symlink"):
                publish_empty(tmpdir, "sym_sub", flag="--portfolio-dir", overwrite=True)
            self.assertTrue(sib_keep.exists())

            # Dangling symlink must also be rejected even with overwrite=False
            dangling = Path(tmpdir) / "dangling_sub"
            dangling.symlink_to(Path(tmpdir) / "nonexistent_target")
            with self.assertRaisesRegex(ValueError, "symlink"):
                publish_empty(tmpdir, "dangling_sub", flag="--portfolio-dir", overwrite=False)

            # Regular file collision must raise ValueError cleanly (never NotADirectoryError)
            reg_file = Path(tmpdir) / "README.md"
            reg_file.write_text("hello", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-directory"):
                publish_empty(tmpdir, "README.md", flag="--portfolio-dir", overwrite=True)
            self.assertTrue(reg_file.exists())

            # Round-2 B1: symlinked parent directory under qoblib_root must NEVER redirect deletion outside checkout!
            outside_dir = Path(tmpdir) / "outside_precious"
            outside_dir.mkdir()
            ext_sub = outside_dir / "target_sub"
            ext_sub.mkdir()
            ext_file = ext_sub / "vital.txt"
            ext_file.write_text("must survive", encoding="utf-8")
            fake_checkout = Path(tmpdir) / "fake_qoblib"
            (fake_checkout / "06-portfolio").mkdir(parents=True)
            (fake_checkout / "06-portfolio" / "submissions").symlink_to(outside_dir)
            with self.assertRaisesRegex(ValueError, "symlinked parent"):
                publish_empty(
                    str(fake_checkout / "06-portfolio" / "submissions"),
                    "target_sub",
                    flag="--portfolio-dir",
                    overwrite=True,
                    qoblib_root=str(fake_checkout),
                )
            self.assertTrue(ext_file.exists())

            # Round-2 B2: concurrent directory creation without --overwrite must NEVER rmtree!
            from unittest import mock

            race_root = Path(tmpdir) / "race_checkout"
            race_parent = race_root / "06-portfolio" / "submissions"
            race_parent.mkdir(parents=True)
            race_target = race_parent / "race_sub"
            race_keep = race_target / "created_concurrently.txt"

            orig_check = gen.check_submission_root_target

            def racing_check(*args, **kwargs):
                res = orig_check(*args, **kwargs)
                # Simulate another process creating race_target right after pre-validation!
                if not race_target.exists():
                    race_target.mkdir()
                    race_keep.write_text("concurrent", encoding="utf-8")
                return res

            with mock.patch.object(gen, "check_submission_root_target", side_effect=racing_check):
                with self.assertRaises(FileExistsError):
                    publish_empty(
                        str(race_parent),
                        "race_sub",
                        flag="--portfolio-dir",
                        overwrite=False,
                        qoblib_root=str(race_root),
                    )
            self.assertTrue(race_keep.exists())

    def test_archive_cohorts_must_support_published_counts_and_improvements(self):
        import json

        path = REPO_ROOT / "witnesses/qoblib/qoblib_witness_manifest.json"
        manifest = json.loads(path.read_text())
        self.assertEqual(len(gen.validate_archived_portfolio(manifest)), 64)
        new = next(r for r in manifest["portfolio_a050"] if r["newly_closed"])
        replacement = dict(new, raw_cert_lb=new["best_obj"] - 0.25, bound_is_floored=True)
        fresh = [replacement if row is new else row for row in manifest["portfolio_a050"]]
        with self.assertRaisesRegex(ValueError, "differ from the archived submission"):
            gen.validate_archived_portfolio(dict(manifest, portfolio_a050=fresh))
        new["proved_optimal"] = False
        with self.assertRaisesRegex(ValueError, "cohort"):
            gen.validate_archived_portfolio(manifest)
        new["proved_optimal"] = True
        new["prev_gur_lb"] = new["best_obj"]
        with self.assertRaisesRegex(ValueError, "does not improve"):
            gen.validate_archived_portfolio(manifest)

    def test_generation_failure_keeps_both_previous_submissions(self):
        import subprocess
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            output = [
                root / "06-portfolio/submissions" / gen.DEFAULT_PORTFOLIO_DIR,
                root / "07-independentset/submissions" / gen.DEFAULT_MIS_DIR,
            ]
            for target in output:
                target.mkdir(parents=True)
                (target / "previous").write_text("keep")
            script = root / "06-portfolio/misc/lp_sol_to_canonical.py"
            script.parent.mkdir()
            script.touch()
            argv = ["generate", "--qoblib-root", td, "--witness-root", str(REPO_ROOT / "witnesses/qoblib"), "--overwrite"]
            with mock.patch.object(sys, "argv", argv):
                with mock.patch.object(gen.subprocess, "check_call", side_effect=subprocess.CalledProcessError(1, "convert")):
                    with self.assertRaises(subprocess.CalledProcessError):
                        gen.main()
                # Even after the portfolio has been written, a missing MIS model must leave both outputs intact.
                with mock.patch.object(gen, "_write_portfolio_submission"):
                    with self.assertRaisesRegex(FileNotFoundError, "Missing MIS"):
                        gen.main()
            for target in output:
                self.assertEqual((target / "previous").read_text(), "keep")
                self.assertEqual(list(target.parent.iterdir()), [target])

    def test_contradiction_cannot_be_masked_by_decimal_flooring(self):
        with self.assertRaisesRegex(ValueError, "exceeds reconstructed"):
            common.checked_oa_bounds(-99.995, 1000.0, -100, digits=2)
        with self.assertRaisesRegex(ValueError, "exceeds known"):
            common.checked_oa_bounds(-99.995, 1000.0, -99, digits=2, known_ub=-100)

    def test_a050_row_bounds_rejection_floored_flag_and_legacy_infeas_guard(self):
        """Regression for Round-2 B4 & N4: legacy infeas_lb guard, bound_is_floored bypass, and proved rejection."""
        from decimal import Decimal

        # Exact 0.7500 margin with exact dyadic float -100.25:
        # accepted when bound_is_floored=True, rejected when legacy (False) because -0.0001 guard -> 0.7499!
        base_proved = {
            "instance": "a050_synth_proved",
            "best_obj": -100,
            "raw_cert_lb": -100.25,
            "infeas_lb": 8271947.7,
            "proved_optimal": True,
        }
        res_fresh = gen.compute_a050_row_bounds({**base_proved, "bound_is_floored": True})
        self.assertEqual(res_fresh["opt_bound_str"], "-100.0")
        self.assertEqual(res_fresh["safe_margin_dec"], Decimal("0.7500"))
        self.assertEqual(res_fresh["safe_infeas_dec"], Decimal("8271947.7"))

        with self.assertRaisesRegex(ValueError, "fails strict certification guard"):
            gen.compute_a050_row_bounds({**base_proved, "bound_is_floored": False})

        # Legacy spectral infeas_lb=8271947.7 (true 8271947.6987...) must be guarded by -0.1 -> 8271947.6
        res_legacy_ok = gen.compute_a050_row_bounds(
            {**base_proved, "raw_cert_lb": -100.125, "bound_is_floored": False}
        )
        self.assertEqual(res_legacy_ok["safe_infeas_dec"], Decimal("8271947.6"))

        # Low infeas_lb <= best_obj must also reject proved row even if raw_cert_lb is tight
        with self.assertRaisesRegex(ValueError, "fails strict certification guard"):
            gen.compute_a050_row_bounds(
                {**base_proved, "raw_cert_lb": -100.0, "infeas_lb": -100.0, "bound_is_floored": True}
            )

    def test_rejects_lower_bound_above_incumbent_for_proved_and_open_rows(self):
        base = {"instance": "a050_test", "best_obj": -100, "infeas_lb": 1e6}
        for proved, key in ((True, "raw_cert_lb"), (False, "opt_bound")):
            with self.subTest(proved=proved):
                with self.assertRaisesRegex(ValueError, "exceeds incumbent"):
                    gen.compute_a050_row_bounds({**base, "proved_optimal": proved, key: -99})
                with self.assertRaisesRegex(ValueError, "exceeds incumbent"):
                    gen.compute_a050_row_bounds({**base, "proved_optimal": proved, key: -100, "prev_bqp_obj": -101})

    def test_missing_sweep_baseline_and_incomplete_solver_outputs(self):
        import build_qoblib_witnesses as builder
        import sweep_a050_all48 as sweep

        with tempfile.TemporaryDirectory() as td:
            qs = Path(td) / "06-portfolio/models/unconstrained_quadratic_optimization/qs_files/a050_t10_orig_b020"
            qs.mkdir(parents=True)
            (qs / "uqo_a050_t10_orig_b020_l1e-5.qs.xz").touch()
            with self.assertRaisesRegex(ValueError, "Missing portfolio baseline"):
                sweep.open_a050_jobs(td, 1)
        self.assertEqual(
            builder.normalize_portfolio_name("uqo_a050_t10_orig_b020_l1e-5.qs.xz"),
            builder.normalize_portfolio_name("uqo_a050_t10_orig_b020_l0.00001.qs.xz"),
        )
        for field in ("cert_lb", "raw_ub"):
            with self.assertRaisesRegex(ValueError, f"Missing {field}"):
                builder.require_a050_witness({"rel": "mock.qs", "cert_lb": -100, "raw_ub": -100, field: None})

    def test_cached_a050_regeneration_preserves_packaged_bounds(self):
        import json
        from unittest import mock
        import build_qoblib_witnesses as builder

        manifest = REPO_ROOT / "witnesses/qoblib/qoblib_witness_manifest.json"
        rows = {r["instance"]: r for r in json.loads(manifest.read_text())["portfolio_a050"]}
        bqp = {k: {"bqp_obj": r["prev_bqp_obj"], "bqp_status": r["prev_status"]} for k, r in rows.items()}
        gur = {k: {"gur_lb": r["prev_gur_lb"], "gur_time": r["prev_gur_time_s"]} for k, r in rows.items()}

        # Exercise the live model names against the frozen decimal-name caches. Reuse
        # the checked witness objectives so this test needs no external checkout.
        files = [r["rel_qs"].replace("_l0.00001.", "_l1e-5.") for r in rows.values()]

        def archived_objective(path, sol):
            r = rows[builder.normalize_portfolio_name(os.path.basename(path))]
            return r["best_obj"], r["n_vars"], r["nnz_raw"], r["coeff_min"], r["coeff_max"]

        with (
            mock.patch.object(builder.glob, "glob", return_value=files),
            mock.patch.object(builder, "reconstruct_a050_sol_from_k"),
            mock.patch.object(builder, "verify_qs_sol_file", side_effect=archived_objective),
        ):
            rebuilt = builder.build_a050(bqp, gur)
        self.assertEqual(len(rebuilt), 64)
        for r in rebuilt:
            expected = rows[r["instance"]]
            self.assertEqual(gen.compute_a050_row_bounds(r), gen.compute_a050_row_bounds(expected), r["instance"])

    def test_mocked_highs_invalid_status_and_none_bound_cli_formatting(self):
        """Regression for Round-1 B4: invalid HiGHS statuses produce cert_lb=None and format cleanly as N/A."""
        from unittest import mock
        import highspy
        import certify_a050_8 as cert
        import portfolio_a050_exact_oa as oa
        import sweep_a050_all48 as sweep

        class FakeInfo:
            objective_function_value = 12345.0
            mip_dual_bound = 12345.0

        class FakeSol:
            col_value = []

        class FakeHighs:
            def __init__(self):
                self._ncols = 0

            def setOptionValue(self, *args, **kwargs):
                pass

            def passModel(self, lp):
                self._ncols = lp.num_col_

            def addCol(self, *args, **kwargs):
                self._ncols += 1

            def addRow(self, *args, **kwargs):
                pass

            def changeColIntegrality(self, *args, **kwargs):
                pass

            def run(self):
                pass

            def getModelStatus(self):
                return highspy.HighsModelStatus.kModelError

            def getInfo(self):
                return FakeInfo()

            def getSolution(self):
                return FakeSol()

        txt = build_synthetic_portfolio_qs(T=1, n_assets=50, B_MAX=4, C_CASH=10)
        with tempfile.TemporaryDirectory() as td:
            qs_dir = Path(td) / "06-portfolio" / "models" / "unconstrained_quadratic_optimization" / "qs_files"
            qs_dir.mkdir(parents=True)
            qs_p = qs_dir / "mock.qs"
            qs_p.write_text(txt, encoding="utf-8")
            with mock.patch.object(highspy, "Highs", FakeHighs):
                r_cert = cert.certify_one("mock.qs", -100, -200.0, tlim=1.0, qoblib_root=td)
                self.assertIsNone(r_cert["cert_lb"])
                self.assertIsNone(r_cert["raw_ub"])
                self.assertIsNone(r_cert["best_k"])
                self.assertIsNone(r_cert["margin_above_prev_int"])
                self.assertFalse(r_cert["strictly_proved"])
                line = cert.format_cert_summary_line(r_cert)
                self.assertIn("N/A", line)

                r_oa = oa.solve_a050_exact_oa(str(qs_p), time_lim_total=1.0, threads=1)
                self.assertIsNone(r_oa["cert_lb"])
                self.assertIsNone(r_oa["ceil_lb"])
                self.assertFalse(r_oa["closed"])

                # Also verify sweep_a050_all48 returns consistent floored cert_lb / ceil_lb / closed
                with mock.patch.object(sweep, "QOBLIB", td):
                    r_sw = sweep.solve_one(("mock.qs", -100, "TIME_LIMIT", -200.0, 100, 1.0, 1))
                self.assertIsNone(r_sw["cert_lb"])
                self.assertFalse(r_sw["closed"])
                self.assertFalse(r_sw["beats_gur_lb"])

    def test_ceil_lb_and_closed_never_contradict_floored_cert_lb(self):
        """Regression for Round-1 B4 & Round-2 B5: test BOTH sides of 0.75 margin on a FEASIBLE fixture for OA and sweep."""
        from unittest import mock
        import highspy
        import portfolio_a050_exact_oa as oa
        import sweep_a050_all48 as sweep

        # Feasible capacities (C_CASH=3 <= 7, B_MAX=2 <= 3) so all-zeros k=0 is genuinely feasible!
        txt = build_synthetic_portfolio_qs(T=1, n_assets=50, B_MAX=2, C_CASH=3)
        inst = self._parse_text_helper(txt, n_assets=50)
        ub_zero = inst.eval_raw_from_k(common.np.zeros((inst.T, inst.G), dtype=int), raise_on_infeasible=True)
        self.assertLess(abs(ub_zero), 10**9, f"Fixture must yield a finite feasible incumbent, got {ub_zero}")

        def make_fake_highs(target_dual: float):
            class FakeInfo:
                objective_function_value = target_dual
                mip_dual_bound = target_dual

            class FakeSol:
                def __init__(self, n):
                    self.col_value = [0.0] * n

            class FakeHighs:
                def __init__(self):
                    self._ncols = 0
                    self._mip = False

                def setOptionValue(self, *args, **kwargs):
                    pass

                def passModel(self, lp):
                    self._ncols = lp.num_col_

                def addCol(self, *args, **kwargs):
                    self._ncols += 1

                def addRow(self, *args, **kwargs):
                    pass

                def changeColIntegrality(self, *args, **kwargs):
                    self._mip = True

                def run(self):
                    pass

                def getModelStatus(self):
                    return highspy.HighsModelStatus.kOptimal

                def getInfo(self):
                    return FakeInfo()

                def getSolution(self):
                    return FakeSol(self._ncols)

            return FakeHighs

        with tempfile.TemporaryDirectory() as td:
            qs_dir = Path(td) / "06-portfolio" / "models" / "unconstrained_quadratic_optimization" / "qs_files"
            qs_dir.mkdir(parents=True)
            qs_p = qs_dir / "border.qs"
            qs_p.write_text(txt, encoding="utf-8")

            # Below 0.75 margin (LB = UB - 0.995 -> margin = 0.005 < 0.75): must NOT close!
            below_dual = (ub_zero - 0.995) - inst.const_term
            with mock.patch.object(highspy, "Highs", make_fake_highs(below_dual)):
                r_oa_lo = oa.solve_a050_exact_oa(str(qs_p), time_lim_total=5.0, threads=1)
                with mock.patch.object(sweep, "QOBLIB", td):
                    r_sw_lo = sweep.solve_one(("border.qs", ub_zero, "TIME_LIMIT", ub_zero - 100.0, -ub_zero, 5.0, 1))
            self.assertEqual(r_oa_lo["raw_ub"], ub_zero)
            self.assertFalse(r_oa_lo["closed"])
            self.assertLessEqual(r_oa_lo["cert_lb"], ub_zero - 0.995)
            self.assertEqual(r_sw_lo["raw_ub"], ub_zero)
            self.assertFalse(r_sw_lo["closed"])
            self.assertLessEqual(r_sw_lo["cert_lb"], ub_zero - 0.995)

            # Above 0.75 margin (LB = UB - 0.20 -> margin = 0.80 >= 0.75): MUST close!
            above_dual = (ub_zero - 0.20) - inst.const_term
            with mock.patch.object(highspy, "Highs", make_fake_highs(above_dual)):
                r_oa_hi = oa.solve_a050_exact_oa(str(qs_p), time_lim_total=5.0, threads=1)
                with mock.patch.object(sweep, "QOBLIB", td):
                    r_sw_hi = sweep.solve_one(("border.qs", ub_zero, "TIME_LIMIT", ub_zero - 100.0, -ub_zero, 5.0, 1))
            self.assertEqual(r_oa_hi["raw_ub"], ub_zero)
            self.assertTrue(r_oa_hi["closed"])
            self.assertEqual(r_sw_hi["raw_ub"], ub_zero)
            self.assertTrue(r_sw_hi["closed"])

            import certify_a050_8 as cert

            with mock.patch.object(highspy, "Highs", make_fake_highs(ub_zero + 1 - inst.const_term)):
                with self.assertRaisesRegex(ValueError, "exceeds reconstructed incumbent"):
                    cert.certify_one("border.qs", ub_zero, None, tlim=5, qoblib_root=td)
                with self.assertRaisesRegex(ValueError, "exceeds reconstructed incumbent"):
                    oa.solve_a050_exact_oa(str(qs_p), time_lim_total=5, threads=1)
                with self.assertRaisesRegex(ValueError, "exceeds reconstructed incumbent"):
                    sweep.solve_one(("border.qs", ub_zero, "TIME_LIMIT", None, None, 5.0, 1, td))
            with mock.patch.object(highspy, "Highs", make_fake_highs(above_dual)):
                with self.assertRaisesRegex(ValueError, "exceeds known incumbent"):
                    sweep.solve_one(("border.qs", ub_zero, "TIME_LIMIT", None, 1 - ub_zero, 5.0, 1, td))

    def _parse_text_helper(self, text: str, n_assets: int = 50):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tmp.qs"
            p.write_text(text, encoding="utf-8")
            return common.parse_and_verify_a050_qubo(str(p), n_assets=n_assets)

    def test_submission_artifacts_clean_of_placeholders_and_mismatches(self):
        import csv
        import io
        import json

        files_to_check = [
            REPO_ROOT / "qoblib-submission" / "generate_qoblib_submission.py",
            REPO_ROOT / "qoblib-submission" / "generate_qoblib_extended_submission.py",
            REPO_ROOT / "qoblib-submission" / "PR_BODY.md",
            REPO_ROOT / "qoblib-submission" / "PR_DESCRIPTION.md",
            REPO_ROOT / "qoblib-submission" / "PR_EXTENDED_BODY.md",
            REPO_ROOT / "qoblib-submission" / "PR_EXTENDED_DESCRIPTION.md",
            REPO_ROOT / "src" / "python" / "certify_a050_8.py",
        ]
        for fp in files_to_check:
            txt = fp.read_text(encoding="utf-8")
            self.assertNotIn("[PLACEHOLDER:", txt, msg=f"Placeholder remained in {fp.name}")
            self.assertNotIn("without branch-and-bound search", txt, msg=f"Stale B&B claim in {fp.name}")
            self.assertNotIn("mip_abs_gap = 0.20", txt, msg=f"Stale mip_abs_gap in {fp.name}")
            self.assertNotIn("mip_abs_gap=0.20", txt, msg=f"Stale mip_abs_gap in {fp.name}")
            self.assertNotIn('"mip_abs_gap", 0.20', txt, msg=f"Stale setOptionValue 0.20 in {fp.name}")
            self.assertNotIn("20261207", txt, msg=f"Stale 20261207 date in {fp.name}")
            self.assertNotIn("2026-12-07", txt, msg=f"Stale 2026-12-07 ISO date in {fp.name}")
            self.assertNotIn("Dec 7", txt, msg=f"Stale Dec 7 reference in {fp.name}")

        patch_path = REPO_ROOT / "qoblib-submission" / "qoblib_submission.patch.gz"
        with gzip.open(patch_path, "rt", encoding="utf-8") as f:
            patch_txt = f.read()
        self.assertNotIn("[PLACEHOLDER:", patch_txt)
        self.assertNotIn("without branch-and-bound search", patch_txt)
        self.assertNotIn("mip_abs_gap = 0.20", patch_txt)
        self.assertNotIn("20261207", patch_txt)
        self.assertNotIn("2026-12-07", patch_txt)
        self.assertIn("20261214_TwinDP_SpectralOA_BernalGusev", patch_txt)
        self.assertIn("20261214_BitsetDP_BernalGusev", patch_txt)
        self.assertIn("without an independently replayable exact rational dual certificate", patch_txt)
        self.assertIn("Dual-bound-focused", patch_txt)

        # Parse every *_summary.csv added in qoblib_submission.patch.gz and verify conservative bounds!
        manifest = json.loads((REPO_ROOT / "witnesses" / "qoblib" / "qoblib_witness_manifest.json").read_text(encoding="utf-8"))
        manifest_by_live = {}
        for rec in manifest["portfolio_a010"] + manifest["portfolio_a050"]:
            _, po_inst, _, _, _ = gen.to_live_portfolio_names(rec["instance"], rec["group"])
            manifest_by_live[po_inst] = rec
        for rec in manifest["independentset_exact"]:
            manifest_by_live[rec["instance"]] = rec

        csv_rows = {}
        cur_csv = None
        cur_lines = []
        for ln in patch_txt.splitlines():
            if ln.startswith("+++ b/"):
                if cur_csv and cur_lines:
                    rows = list(csv.DictReader(io.StringIO("\n".join(cur_lines))))
                    self.assertEqual(len(rows), 1, cur_csv)
                    csv_rows[rows[0]["Problem"]] = rows[0]
                path_b = ln[6:]
                cur_csv = path_b if path_b.endswith("_summary.csv") else None
                cur_lines = []
            elif cur_csv is not None and ln.startswith("+") and not ln.startswith("+++"):
                cur_lines.append(ln[1:])
        if cur_csv and cur_lines:
            rows = list(csv.DictReader(io.StringIO("\n".join(cur_lines))))
            self.assertEqual(len(rows), 1, cur_csv)
            csv_rows[rows[0]["Problem"]] = rows[0]

        self.assertEqual(len(csv_rows), 158)  # 128 portfolio + 30 MIS
        for prob, row in csv_rows.items():
            rec = manifest_by_live[prob]
            self.assertEqual(row["Date"], "2026-12-14")
            bov = float(row["Best Objective Value"])
            ob = float(row["Optimality Bound"])
            if rec.get("proved_optimal", True):
                self.assertEqual(ob, bov, f"Proved row {prob} OB={ob} != BOV={bov}")
            else:
                expected_ob = float(gen.compute_a050_row_bounds(rec)["opt_bound_str"])
                self.assertEqual(ob, expected_ob, f"Open row {prob} OB={ob} != floored {expected_ob}")
                self.assertLessEqual(ob, float(rec["opt_bound"]), f"Open row {prob} OB={ob} exceeds source bound")
                self.assertEqual(row["Time to Solution"], "N/A")
            # Signed range format must be "<neg_int> - <pos_int>" (negative min for all portfolio & MIS QUBOs)
            cmin_s, cmax_s = row["Coefficients Range"].split(" - ")
            self.assertLess(int(cmin_s), 0, f"Expected negative signed min coeff for {prob}: {row['Coefficients Range']}")
            self.assertGreater(int(cmax_s), 0, f"Expected positive signed max coeff for {prob}: {row['Coefficients Range']}")

        pr_body = (REPO_ROOT / "qoblib-submission" / "PR_BODY.md").read_text(encoding="utf-8")
        self.assertIn("without an independently replayable exact rational dual certificate", pr_body)
        self.assertIn("strictly worse than the archived QOBLIB best-known values", pr_body)
        # Verify published prose statistics match fresh Dantzig submitted rows exactly
        for doc_name, doc_txt in (("PR_BODY.md", pr_body), ("patch", patch_txt)):
            self.assertIn("VALID_MIP_DUAL_STATUSES", doc_txt)
            self.assertIn("HiGHS 1.16.1", doc_txt)
            self.assertIn("0.8508", doc_txt, f"Missing verified min floored margin 0.8508 in {doc_name}")
            self.assertIn("7,706,150.2", doc_txt, f"Missing verified min exclusion gap in {doc_name}")
            self.assertIn("0.0134%", doc_txt, f"Missing verified min open primal gap in {doc_name}")
            self.assertIn("97.7046%", doc_txt, f"Missing verified max open primal gap in {doc_name}")
            self.assertIn("a050_open40_with_k.json", doc_txt, f"Missing open40 archive provenance in {doc_name}")
            self.assertNotIn("0.8581", doc_txt, f"Stale 0.8581 margin remained in {doc_name}")
            self.assertNotIn("0.8582", doc_txt, f"Stale 0.8582 margin remained in {doc_name}")
            self.assertNotIn("5,031%", doc_txt, f"Stale 5,031% gap remained in {doc_name}")

        # Verify PR 2 extended portfolio patch (224 instances: a003-a005, a200, a400)
        ext_patch = REPO_ROOT / "qoblib-submission" / "qoblib_extended_submission.patch.gz"
        with gzip.open(ext_patch, "rt", encoding="utf-8") as f:
            ext_txt = f.read()
        self.assertNotIn("[PLACEHOLDER:", ext_txt)
        self.assertIn("20261214_NetPosOA_TwinDP_BernalGusev", ext_txt)
        self.assertIn("without an independently replayable exact rational dual certificate", ext_txt)
        ext_csv_rows = {}
        cur_csv = None
        cur_lines = []
        for ln in ext_txt.splitlines():
            if ln.startswith("+++ b/"):
                if cur_csv and cur_lines:
                    rows = list(csv.DictReader(io.StringIO("\n".join(cur_lines))))
                    self.assertEqual(len(rows), 1, cur_csv)
                    ext_csv_rows[rows[0]["Problem"]] = rows[0]
                path_b = ln[6:]
                cur_csv = path_b if path_b.endswith("_summary.csv") else None
                cur_lines = []
            elif cur_csv is not None and ln.startswith("+") and not ln.startswith("+++"):
                cur_lines.append(ln[1:])
        if cur_csv and cur_lines:
            rows = list(csv.DictReader(io.StringIO("\n".join(cur_lines))))
            self.assertEqual(len(rows), 1, cur_csv)
            ext_csv_rows[rows[0]["Problem"]] = rows[0]
        self.assertEqual(len(ext_csv_rows), 224)
        for prob, row in ext_csv_rows.items():
            self.assertEqual(row["Date"], "2026-12-14", prob)
            self.assertNotEqual(row["Optimality Bound"], "N/A", f"Missing finite dual bound on {prob}")
            self.assertLessEqual(float(row["Optimality Bound"]), float(row["Best Objective Value"]), prob)

    def test_real_a050_solver_end_to_end_when_qoblib_present(self):
        qoblib_dir = os.environ.get("QOBLIB_DIR")
        if not qoblib_dir or not os.path.isdir(qoblib_dir):
            self.skipTest("QOBLIB_DIR not set; skipping live QOBLIB end-to-end test")
        import certify_a050_8 as cert

        res = cert.certify_one(
            "a050_t10_orig_b020/uqo_a050_t10_orig_b020_l1e-6.qs.xz",
            -499339,
            -499388.0,
            tlim=30.0,
            qoblib_root=qoblib_dir,
        )
        self.assertTrue(res["strictly_proved"])
        self.assertEqual(res["raw_ub"], -499339)
        self.assertGreaterEqual(res["margin_above_prev_int"], 0.75)


if __name__ == "__main__":
    unittest.main(verbosity=2)
