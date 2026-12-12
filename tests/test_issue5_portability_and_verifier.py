#!/usr/bin/env python3
"""Tests for Issue #5: portability, Makefile clean safety, witness labels/verifier, and reproducibility provenance."""

import csv
from fractions import Fraction
import gzip
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PY = REPO_ROOT / "src" / "python"
if str(SRC_PY) not in sys.path:
    sys.path.insert(0, str(SRC_PY))


class TestIssue5PortabilityAndHygiene(unittest.TestCase):
    def test_zero_hardcoded_workstation_paths(self):
        scan_roots = [
            REPO_ROOT / "src",
            REPO_ROOT / "Makefile",
            REPO_ROOT / "README.md",
            REPO_ROOT / "pyproject.toml",
            REPO_ROOT / "Project.toml",
            REPO_ROOT / "qoblib-submission",
        ]
        forbidden = re.compile(r"/home/bernalde|d0e3815c")
        hits = []
        for root in scan_roots:
            paths = [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file()]
            for p in paths:
                if p.suffix in {".gz", ".so", ".pyc"} or "__pycache__" in p.parts:
                    continue
                txt = p.read_text(encoding="utf-8", errors="ignore")
                for lineno, ln in enumerate(txt.splitlines(), start=1):
                    if forbidden.search(ln):
                        hits.append(f"{p.relative_to(REPO_ROOT)}:{lineno}: {ln.strip()}")
        self.assertEqual(hits, [], f"Found hardcoded workstation paths:\n" + "\n".join(hits))

    def test_python_and_julia_scripts_import_without_side_effects(self):
        modules = [
            "verify_witnesses",
            "build_qubolib_witnesses",
            "analyze_qubolib_dp_study",
            "launch_qubolib_dp_sweep",
            "cg_tw_dp_mis_v2",
            "portfolio_a050_exact_oa",
            "sweep_a050_all48",
            "certify_a050_8",
            "build_qoblib_witnesses",
        ]
        with tempfile.TemporaryDirectory() as td:
            env = {k: v for k, v in os.environ.items() if k not in ("QOBLIB_DIR", "TWDP_LIB", "QUBOLIB_H5_PATH")}
            env["TWDP_LIB"] = str(Path(td) / "nonexistent_libtwdp.so")
            code = (
                "import importlib, sys; "
                f"sys.path.insert(0, {str(SRC_PY)!r}); "
                f"mods = {modules!r}; "
                "[importlib.import_module(m) for m in mods]; "
                "print('IMPORT_OK', len(mods))"
            )
            proc = subprocess.run(
                [sys.executable, "-O", "-c", code],
                cwd=td,
                env=env,
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn(f"IMPORT_OK {len(modules)}", proc.stdout)
            # No files or directories should be created in cwd on import
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_dependency_manifests_parse_cleanly(self):
        py_cfg = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        deps = py_cfg["project"]["dependencies"]
        for req in ("numpy", "scipy", "highspy"):
            self.assertTrue(any(d.startswith(req) for d in deps), f"Missing {req} in pyproject.toml")
        self.assertIn("h5", py_cfg["project"]["optional-dependencies"])

        jl_cfg = tomllib.loads((REPO_ROOT / "Project.toml").read_text(encoding="utf-8"))
        for pkg in ("HDF5", "JSON", "Printf", "QUBOTools", "QUBOPreprocessing"):
            self.assertIn(pkg, jl_cfg["deps"], f"Missing {pkg} in Project.toml")

    def test_makefile_clean_preserves_custom_build_subdirs(self):
        makefile_txt = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
        self.assertNotIn("rm -rf $(BUILD)", makefile_txt)
        self.assertIn("rm -f $(BINS)", makefile_txt)
        # Dry-run clean in a temporary directory with a custom build/paper_preview file
        with tempfile.TemporaryDirectory() as td:
            tmp_mk = Path(td) / "Makefile"
            tmp_mk.write_text(makefile_txt, encoding="utf-8")
            preview_dir = Path(td) / "build" / "paper_preview"
            preview_dir.mkdir(parents=True)
            keep_file = preview_dir / "draft.pdf"
            keep_file.write_text("keep me", encoding="utf-8")
            dummy_bin = Path(td) / "build" / "exact_dp"
            dummy_bin.write_text("bin", encoding="utf-8")
            subprocess.run(["make", "-C", td, "clean"], check=True, capture_output=True)
            self.assertFalse(dummy_bin.exists())
            self.assertTrue(keep_file.exists(), "make clean deleted unrelated file under build/")

    def test_readme_uses_scientific_lambda_and_documents_auxiliary_artifacts(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("_l0.0001.qs.xz", readme)
        self.assertIn("_l1e-4.qs.xz", readme)
        self.assertIn("qubolib_dp_sweep_raw.jsonl.gz", readme)
        for aux in (
            "bench_real_discopt_results.json",
            "bench_real_scip_results.json",
            "exact_dp.cpp",
            "wmb_qubo.cpp",
            "anytime_frontier_dp_128.cpp",
            "portfolio_a050_exact_oa.py",
            "594f7935e85dcebd5b03cb6d29e9d524c7730833",
        ):
            self.assertIn(aux, readme, f"README.md missing provenance note for {aux}")


class TestIssue5WitnessLabelsAndVerifier(unittest.TestCase):
    def test_qubolib_witness_summary_and_improvements_honest_labels(self):
        summary = json.loads((REPO_ROOT / "witnesses/qubolib/qubolib_witness_summary.json").read_text(encoding="utf-8"))
        self.assertNotIn("total_new_catalogue_proofs", summary)
        self.assertNotIn("new_proofs_float64_ve_non_arxiv", summary)
        self.assertEqual(summary["total_new_solver_optimal_statuses"], 1619)
        self.assertEqual(summary["exact_integer_proofs_total"], 1479)
        self.assertEqual(summary["exact_integer_proofs_non_arxiv"], 605)
        self.assertEqual(summary["exact_integer_proofs_arxiv"], 874)
        self.assertEqual(summary["binary64_ve_statuses_non_arxiv"], 134)
        self.assertEqual(summary["rounded_empty_residual_statuses_non_arxiv"], 6)
        self.assertEqual(
            summary["exact_integer_proofs_total"]
            + summary["binary64_ve_statuses_non_arxiv"]
            + summary["rounded_empty_residual_statuses_non_arxiv"],
            1619,
        )
        self.assertEqual(summary["exact_integer_incumbent_improvements"], 105)
        self.assertEqual(summary["continuous_weight_incumbent_improvements"], 114)

        with open(REPO_ROOT / "witnesses/qubolib/qubolib_219_incumbent_improvements.csv", newline="", encoding="utf-8") as f:
            rdr = csv.DictReader(f)
            self.assertNotIn("new_proven_opt", rdr.fieldnames)
            self.assertNotIn("new_proven_opt_str", rdr.fieldnames)
            for col in ("verified_obj", "verified_obj_str", "exact_int_cert", "certification_tier"):
                self.assertIn(col, rdr.fieldnames)
            rows = list(rdr)
        self.assertEqual(len(rows), 219)
        by_name = {r["name"]: r for r in rows}
        for subopt in ("g000331.txt", "g000468.txt", "g001152.txt", "g001242.txt", "g001897.txt", "g002356.txt"):
            self.assertIn(subopt, by_name)
            self.assertEqual(by_name[subopt]["exact_int_cert"], "False")
            self.assertEqual(by_name[subopt]["certification_tier"], "binary64_ve_solver_status")

    def test_verify_witnesses_rejects_malformed_inputs_under_O(self):
        import verify_witnesses as vw

        with tempfile.TemporaryDirectory() as td:
            # Duplicate x#1
            p_dup = Path(td) / "dup.sol"
            p_dup.write_text("x#1 0\nx#1 1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                vw.read_and_validate_sol_vector(str(p_dup), 2)

            # Non-binary value
            p_nb = Path(td) / "nb.sol"
            p_nb.write_text("x#1 2\nx#2 0\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Non-binary"):
                vw.read_and_validate_sol_vector(str(p_nb), 2)

            # Missing variable
            p_inc = Path(td) / "inc.sol"
            p_inc.write_text("x#1 1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                vw.read_and_validate_sol_vector(str(p_inc), 2)

        with self.assertRaisesRegex(ValueError, "non-binary"):
            vw.validate_bitstring("0120", 4, "bad")
        with self.assertRaisesRegex(ValueError, "expected length"):
            vw.validate_bitstring("010", 4, "short")

        # Synthetic HDF5-like dict verifies exact Fraction evaluation on both bool and spin domains (with self-loops)
        class FakeScalar:
            def __init__(self, v):
                self._v = v

            def __getitem__(self, key):
                return self._v

        class FakeArr:
            def __init__(self, arr):
                self._arr = arr

            def __getitem__(self, key):
                return self._arr

        fake_h5_bool = {
            "instances/1/model/form": {
                "dimension": FakeScalar(2),
                "domain": FakeScalar(b"bool"),
                "scale": FakeScalar(2.0),
                "offset": FakeScalar(3.0),
                "linear/i": FakeArr([1, 2]),
                "linear/v": FakeArr([-5.0, 1.5]),
                "quadratic/i": FakeArr([1, 1]),
                "quadratic/j": FakeArr([1, 2]),
                "quadratic/v": FakeArr([0.5, 4.0]),
            }
        }
        # x=[1, 1]: 2 * (3 + (-5 + 1.5) + 0.5 + 4) = 2 * 4 = 8
        self.assertEqual(vw.eval_h5_native_exact(fake_h5_bool, 1, [1, 1]), Fraction(8))

        fake_h5_spin = {
            "instances/2/model/form": {
                "dimension": FakeScalar(2),
                "domain": FakeScalar(b"spin"),
                "scale": FakeScalar(1.0),
                "offset": FakeScalar(1.0),
                "linear/i": FakeArr([1]),
                "linear/v": FakeArr([3.0]),
                "quadratic/i": FakeArr([1, 1]),
                "quadratic/j": FakeArr([1, 2]),
                "quadratic/v": FakeArr([2.0, -4.0]),
            }
        }
        # x=[1, 0] -> s=[+1, -1]; spin self-loop (1,1)=2 adds +2*s1^2=+2; 1 + 3*(+1) + 2 + (-4)*(+1)*(-1) = 10
        self.assertEqual(vw.eval_h5_native_exact(fake_h5_spin, 2, [1, 0]), Fraction(10))

        # CLI archive-integrity check under -O must print honest scope labels and NEVER claim "1619 new proofs verified"
        proc = subprocess.run(
            [sys.executable, "-O", str(SRC_PY / "verify_witnesses.py"), "--repo-root", str(REPO_ROOT)],
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertNotIn("1619 new proofs verified", proc.stdout)
        self.assertIn("archive integrity only", proc.stdout)
        self.assertIn("1479 exact-integer proofs", proc.stdout)
        self.assertIn("134 binary64 VE", proc.stdout)
        self.assertIn("6 rounded empty-residual", proc.stdout)


class TestIssue5ProvenanceResumeMISAndPatch(unittest.TestCase):
    def test_raw_sweep_archive_and_cohort_integrity(self):
        gz_path = REPO_ROOT / "results" / "qubolib_dp_sweep_raw.jsonl.gz"
        coh_path = REPO_ROOT / "results" / "qubolib_dp_sweep_cohort_ids.tsv"
        self.assertTrue(gz_path.is_file())
        self.assertTrue(coh_path.is_file())
        with open(coh_path, newline="", encoding="utf-8") as f:
            coh_ids = [int(r["instance_id"]) for r in csv.DictReader(f, delimiter="\t")]
        self.assertEqual(len(coh_ids), 3975)
        seen = set()
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                seen.add(int(r["instance_id"]))
        self.assertEqual(seen, set(coh_ids))

    def test_launcher_resume_config_mismatch_rejected_unless_forced(self):
        import launch_qubolib_dp_sweep as launcher

        with tempfile.TemporaryDirectory() as td:
            bin_p = Path(td) / "qubo_dp_unified"
            jl_p = Path(td) / "worker.jl"
            bin_p.write_bytes(b"binary-v1")
            jl_p.write_text("# worker v1\n", encoding="utf-8")
            run_dir = Path(td) / "run"
            run_dir.mkdir()

            cfg1 = launcher.build_run_config(
                dp_bin=str(bin_p), worker_jl=str(jl_p),
                prep_budget="5.0", ve_max_w="22", pruned_max_fw="48",
                wmb_wb="10", max_states="500000", dp_tl="6.0", save_witness="1",
            )
            # Legacy prior records without config file must be refused unless forced
            with self.assertRaisesRegex(RuntimeError, "provenance metadata"):
                launcher.validate_or_write_resume_config(run_dir, cfg1, has_prior_records=True, force_resume=False)

            # Fresh run writes config cleanly; identical resume succeeds
            launcher.validate_or_write_resume_config(run_dir, cfg1, has_prior_records=False)
            launcher.validate_or_write_resume_config(run_dir, cfg1, has_prior_records=True)

            # Mutated binary or changed hyperparameter must fail unless forced
            bin_p.write_bytes(b"binary-v2")
            cfg2 = launcher.build_run_config(
                dp_bin=str(bin_p), worker_jl=str(jl_p),
                prep_budget="5.0", ve_max_w="22", pruned_max_fw="48",
                wmb_wb="10", max_states="500000", dp_tl="6.0", save_witness="1",
            )
            with self.assertRaisesRegex(RuntimeError, "dp_bin_sha256"):
                launcher.validate_or_write_resume_config(run_dir, cfg2, has_prior_records=True, force_resume=False)
            launcher.validate_or_write_resume_config(run_dir, cfg2, has_prior_records=True, force_resume=True)

    def test_mis_dual_certificate_exact_replay_and_metadata_fix(self):
        import cg_tw_dp_mis_v2 as mis

        mis_json = json.loads((REPO_ROOT / "results" / "mis_open11_certified_lp.json").read_text(encoding="utf-8"))
        self.assertNotIn("W<=12", mis_json["method"])
        self.assertIn("W in {8, 10}", mis_json["method"])

        # Synthetic 5-cycle + isolated triangle (alpha = 2 + 1 = 3):
        # 5-cycle {0,1,2,3,4} (odd cycle bound 2) + triangle {5,6,7} (TW subgraph exact MWIS = 100000)
        adj = [
            {1, 4}, {0, 2}, {1, 3}, {2, 4}, {3, 0},
            {6, 7}, {5, 7}, {5, 6},
        ]
        D = 100000
        cert = {
            "n": 8,
            "D": D,
            "cliques": [],
            "odd_cycles": [{"verts": [0, 1, 2, 3, 4], "y": D}],
            "tw_subgraphs": [{"verts": [5, 6, 7], "mu": [D, D, D], "val_int": D}],
            "deficits": [0] * 8,
            "cert_num": 2 * D + D,
            "cert_int": 3,
        }
        self.assertEqual(mis.verify_mis_dual_certificate(8, adj, cert, verify_tw_exact=True), 3)

        # Under-claimed TW subgraph bound must be rejected
        bad_tw = json.loads(json.dumps(cert))
        bad_tw["tw_subgraphs"][0]["val_int"] = D - 1
        bad_tw["cert_num"] -= 1
        bad_tw["cert_int"] = bad_tw["cert_num"] // D
        with self.assertRaisesRegex(ValueError, "Invalid tw_subgraph MWIS bound"):
            mis.verify_mis_dual_certificate(8, adj, bad_tw, verify_tw_exact=True)

        # Fake clique containing a non-edge must be rejected
        bad_clq = {
            "n": 8,
            "D": D,
            "cliques": [{"verts": [0, 2], "y": D}],
            "odd_cycles": [],
            "tw_subgraphs": [],
            "deficits": [0, D, 0, D, D, D, D, D],
            "cert_num": 7 * D,
            "cert_int": 7,
        }
        with self.assertRaisesRegex(ValueError, "Non-edge"):
            mis.verify_mis_dual_certificate(8, adj, bad_clq, verify_tw_exact=True)

    def test_qoblib_manifest_summary_parity(self):
        import build_qoblib_witnesses as bq

        manifest = json.loads((REPO_ROOT / "witnesses/qoblib/qoblib_witness_manifest.json").read_text(encoding="utf-8"))
        # Build synthetic bqp map matching manifest statuses to verify summary key parity
        bqp = {}
        for r in manifest["portfolio_a010"] + manifest["portfolio_a050"]:
            bqp[r["instance"]] = {"live_status": "best known"}
        computed = bq.compute_manifest_summary(
            manifest["portfolio_a010"], manifest["portfolio_a050"], manifest["independentset_exact"], bqp
        )
        self.assertEqual(set(computed.keys()), set(manifest["summary"].keys()))
        for k in (
            "portfolio_total",
            "portfolio_a010_proved",
            "portfolio_a050_proved",
            "portfolio_total_newly_closed",
            "independentset_exact_proved",
            "portfolio_a010_infeas_margin_min",
            "portfolio_a050_infeas_margin_min",
        ):
            self.assertEqual(computed[k], manifest["summary"][k], f"Summary mismatch on {k}")

    def test_discopt_patch_hunks_and_fixes(self):
        patch_txt = (REPO_ROOT / "src/patches/discopt_boolean_levels_wmb_prune.patch").read_text(encoding="utf-8")
        self.assertIn("594f7935e85dcebd5b03cb6d29e9d524c7730833", patch_txt)
        self.assertIn("pruned_memory = max_states * 64 + (1 << (w_b + 1)) * 16 + 2**26", patch_txt)
        self.assertIn("math.nextafter(bnd_f, -math.inf)", patch_txt)
        self.assertIn("math.nextafter(bnd_f, math.inf)", patch_txt)
        self.assertIn("bound_valid=bound_is_valid", patch_txt)

        # Verify every unified diff hunk line count is exact
        lines = patch_txt.splitlines()
        i = 0
        hunks = 0
        while i < len(lines):
            m = re.match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", lines[i])
            if m:
                hunks += 1
                old_n = int(m.group(2)) if m.group(2) is not None else 1
                new_n = int(m.group(4)) if m.group(4) is not None else 1
                i += 1
                o = n = 0
                while i < len(lines) and not lines[i].startswith("@@ ") and not lines[i].startswith("diff --git "):
                    c = lines[i][:1]
                    if c == " ":
                        o += 1
                        n += 1
                    elif c == "-":
                        o += 1
                    elif c == "+":
                        n += 1
                    i += 1
                self.assertEqual((o, n), (old_n, new_n), f"Unified diff hunk {hunks} line count mismatch")
            else:
                i += 1
        self.assertEqual(hunks, 8)

        # Verify directed rounding invariant on non-dyadic Fractions (1/3 and -1/3) for both min (+1) and max (-1)
        for sign in (+1, -1):
            for lb_rat in (Fraction(1, 3), Fraction(-1, 3), Fraction(2**53 + 1, 1)):
                bnd_rat = sign * lb_rat
                bnd_f = float(bnd_rat)
                if sign > 0 and Fraction(bnd_f) > bnd_rat:
                    bnd_f = math.nextafter(bnd_f, -math.inf)
                elif sign < 0 and Fraction(bnd_f) < bnd_rat:
                    bnd_f = math.nextafter(bnd_f, math.inf)
                if sign > 0:
                    self.assertLessEqual(Fraction(bnd_f), bnd_rat)
                else:
                    self.assertGreaterEqual(Fraction(bnd_f), bnd_rat)


if __name__ == "__main__":
    unittest.main(verbosity=2)
