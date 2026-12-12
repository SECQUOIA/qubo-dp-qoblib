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
        # Negative values must floor away from 0 (more negative), never round toward 0!
        self.assertEqual(common.floor_bound(-417944.6401, 2), -417944.65)
        self.assertEqual(common.floor_bound(-478956.00001, 4), -478956.0001)
        self.assertEqual(common.floor_bound(-100.0, 2), -100.0)
        self.assertEqual(common.floor_bound(12.3499, 2), 12.34)

    def test_validate_sub_name_and_safe_overwrite_guard(self):
        self.assertEqual(gen.validate_sub_name("20261211_TwinDP_SpectralOA_BernalGusev"), "20261211_TwinDP_SpectralOA_BernalGusev")
        for bad in ("", ".", "..", "../escape", "a/b", "a\\b", "/tmp/evil", "bad name"):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                gen.validate_sub_name(bad)

        with tempfile.TemporaryDirectory() as tmpdir:
            created = gen.prepare_submission_root(tmpdir, "valid_sub", flag="--portfolio-dir", overwrite=False)
            sentinel = Path(created) / "keep.txt"
            sentinel.write_text("ok", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                gen.prepare_submission_root(tmpdir, "valid_sub", flag="--portfolio-dir", overwrite=False)
            self.assertTrue(sentinel.exists())
            gen.prepare_submission_root(tmpdir, "valid_sub", flag="--portfolio-dir", overwrite=True)
            self.assertFalse(sentinel.exists())

    def test_submission_artifacts_clean_of_placeholders_and_mismatches(self):
        files_to_check = [
            REPO_ROOT / "qoblib-submission" / "generate_qoblib_submission.py",
            REPO_ROOT / "qoblib-submission" / "PR_BODY.md",
            REPO_ROOT / "qoblib-submission" / "PR_DESCRIPTION.md",
            REPO_ROOT / "src" / "python" / "certify_a050_8.py",
        ]
        for fp in files_to_check:
            txt = fp.read_text(encoding="utf-8")
            self.assertNotIn("[PLACEHOLDER:", txt, msg=f"Placeholder remained in {fp.name}")
            self.assertNotIn("without branch-and-bound search", txt, msg=f"Stale B&B claim in {fp.name}")
            self.assertNotIn("mip_abs_gap = 0.20", txt, msg=f"Stale mip_abs_gap in {fp.name}")
            self.assertNotIn("mip_abs_gap=0.20", txt, msg=f"Stale mip_abs_gap in {fp.name}")
            self.assertNotIn("20261207", txt, msg=f"Stale 20261207 date in {fp.name}")
            self.assertNotIn("Dec 7", txt, msg=f"Stale Dec 7 reference in {fp.name}")

        patch_path = REPO_ROOT / "qoblib-submission" / "qoblib_submission.patch.gz"
        with gzip.open(patch_path, "rt", encoding="utf-8") as f:
            patch_txt = f.read()
        self.assertNotIn("[PLACEHOLDER:", patch_txt)
        self.assertNotIn("without branch-and-bound search", patch_txt)
        self.assertNotIn("mip_abs_gap = 0.20", patch_txt)
        self.assertNotIn("20261207", patch_txt)
        self.assertIn("20261211_TwinDP_SpectralOA_BernalGusev", patch_txt)
        self.assertIn("20261211_BitsetDP_BernalGusev", patch_txt)
        self.assertIn("without an independently replayable exact rational dual certificate", patch_txt)
        self.assertIn("Dual-bound-focused", patch_txt)

        pr_body = (REPO_ROOT / "qoblib-submission" / "PR_BODY.md").read_text(encoding="utf-8")
        self.assertIn("without an independently replayable exact rational dual certificate", pr_body)
        self.assertIn("strictly worse than the archived QOBLIB best-known values", pr_body)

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
