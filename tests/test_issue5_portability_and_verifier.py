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
import unittest

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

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
            REPO_ROOT / "REPORT.md",
            REPO_ROOT / "pyproject.toml",
            REPO_ROOT / "Project.toml",
            REPO_ROOT / "qoblib-submission",
            REPO_ROOT / "paper-integration",
            REPO_ROOT / "tests",
            REPO_ROOT / "witnesses",
            REPO_ROOT / "results",
        ]
        forbidden = re.compile("/home/" + "bernalde|" + "d0e3815" + "c")
        hits = []
        for root in scan_roots:
            paths = [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file()]
            for p in paths:
                if p.suffix in {".gz", ".so", ".pyc", ".pdf", ".png"} or "__pycache__" in p.parts:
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
        extra_py_scripts = [
            REPO_ROOT / "paper-integration" / "generate_dp_synergy_latex.py",
            REPO_ROOT / "qoblib-submission" / "generate_qoblib_submission.py",
        ]
        with tempfile.TemporaryDirectory() as td:
            env = {k: v for k, v in os.environ.items() if k not in ("QOBLIB_DIR", "TWDP_LIB", "QUBOLIB_H5_PATH")}
            env["TWDP_LIB"] = str(Path(td) / "nonexistent_libtwdp.so")
            code = "\n".join([
                "import importlib, importlib.util, sys",
                f"sys.path.insert(0, {str(SRC_PY)!r})",
                f"mods = {modules!r}",
                "for m in mods:",
                "    importlib.import_module(m)",
                f"extra = {[str(p) for p in extra_py_scripts]!r}",
                "for i, p in enumerate(extra):",
                "    spec = importlib.util.spec_from_file_location(f'_extra_{i}', p)",
                "    mod = importlib.util.module_from_spec(spec)",
                "    spec.loader.exec_module(mod)",
                "print('IMPORT_OK', len(mods) + len(extra))",
            ])
            proc = subprocess.run(
                [sys.executable, "-O", "-c", code],
                cwd=td,
                env=env,
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn(f"IMPORT_OK {len(modules) + len(extra_py_scripts)}", proc.stdout)
            # No files or directories should be created in cwd on import
            self.assertEqual(list(Path(td).iterdir()), [])

        # Every Julia driver must guard top-level main() behind abspath(PROGRAM_FILE) == @__FILE__
        jl_files = sorted((REPO_ROOT / "src" / "julia").glob("*.jl"))
        self.assertGreaterEqual(len(jl_files), 3)
        for jl_p in jl_files:
            txt = jl_p.read_text(encoding="utf-8")
            self.assertIn(
                "abspath(PROGRAM_FILE) == @__FILE__",
                txt,
                f"{jl_p.relative_to(REPO_ROOT)} missing top-level PROGRAM_FILE guard",
            )
            self.assertIsNone(
                re.search(r"^main\s*\(\)\s*$", txt, flags=re.MULTILINE),
                f"{jl_p.relative_to(REPO_ROOT)} calls bare top-level main()",
            )

    def test_dependency_manifests_parse_cleanly(self):
        py_cfg = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        deps = py_cfg["project"]["dependencies"]
        for req in ("numpy", "scipy", "highspy"):
            self.assertTrue(any(d.startswith(req) for d in deps), f"Missing {req} in pyproject.toml")
        self.assertIn("h5", py_cfg["project"]["optional-dependencies"])
        self.assertEqual(py_cfg.get("tool", {}).get("setuptools", {}).get("packages"), [])

        jl_cfg = tomllib.loads((REPO_ROOT / "Project.toml").read_text(encoding="utf-8"))
        for pkg in ("HDF5", "JSON", "Printf", "QUBOTools", "QUBOPreprocessing"):
            self.assertIn(pkg, jl_cfg["deps"], f"Missing {pkg} in Project.toml")
        self.assertEqual(jl_cfg["deps"]["HDF5"], "f67ccb44-e63f-5c2f-98bd-6dc0ccc4ba2f")
        self.assertEqual(jl_cfg["compat"]["QUBOPreprocessing"], "0.2.3")
        self.assertEqual(jl_cfg["compat"]["QUBOTools"], "0.16.4")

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
        self.assertEqual(summary["total_new_solver_optimal_statuses"], 1610)
        self.assertEqual(summary["exact_integer_proofs_total"], 1470)
        self.assertEqual(summary["exact_integer_proofs_non_arxiv"], 596)
        self.assertEqual(summary["exact_integer_proofs_arxiv"], 874)
        self.assertEqual(summary["binary64_ve_statuses_non_arxiv"], 134)
        self.assertEqual(summary["rounded_empty_residual_statuses_non_arxiv"], 6)
        self.assertEqual(
            summary["exact_integer_proofs_total"]
            + summary["binary64_ve_statuses_non_arxiv"]
            + summary["rounded_empty_residual_statuses_non_arxiv"],
            1610,
        )
        self.assertEqual(summary["exact_integer_incumbent_improvements"], 106)
        self.assertEqual(summary["continuous_weight_incumbent_improvements"], 114)

        with open(REPO_ROOT / "witnesses/qubolib/qubolib_220_incumbent_improvements.csv", newline="", encoding="utf-8") as f:
            rdr = csv.DictReader(f)
            self.assertNotIn("new_proven_opt", rdr.fieldnames)
            self.assertNotIn("new_proven_opt_str", rdr.fieldnames)
            for col in ("verified_obj", "verified_obj_str", "exact_int_cert", "certification_tier"):
                self.assertIn(col, rdr.fieldnames)
            rows = list(rdr)
        self.assertEqual(len(rows), 220)
        by_name = {r["name"]: r for r in rows}
        for subopt in ("g000265.txt", "g000331.txt", "g000468.txt", "g001152.txt", "g001242.txt", "g001897.txt", "g002356.txt"):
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

        # Unsupported domain and out-of-range HDF5 indices must raise ValueError
        bad_dom = {
            "instances/3/model/form": {
                **fake_h5_bool["instances/1/model/form"],
                "domain": FakeScalar(b"ising"),
            }
        }
        with self.assertRaisesRegex(ValueError, "unsupported domain"):
            vw.eval_h5_native_exact(bad_dom, 3, [1, 0])

        bad_lin_idx = {
            "instances/4/model/form": {
                **fake_h5_bool["instances/1/model/form"],
                "linear/i": FakeArr([0, 2]),
            }
        }
        with self.assertRaisesRegex(ValueError, "out-of-range linear index"):
            vw.eval_h5_native_exact(bad_lin_idx, 4, [1, 0])

        bad_quad_idx = {
            "instances/5/model/form": {
                **fake_h5_bool["instances/1/model/form"],
                "quadratic/j": FakeArr([1, 3]),
            }
        }
        with self.assertRaisesRegex(ValueError, "out-of-range quadratic indices"):
            vw.eval_h5_native_exact(bad_quad_idx, 5, [1, 0])

        # Verify resolve_qs_path in both decimal <-> scientific directions, plus verify_qs_sol / verify_gph_sol
        import lzma
        with tempfile.TemporaryDirectory() as td:
            sci_qs = Path(td) / "a010_t10_orig_b004_l1e-4.qs.xz"
            with lzma.open(sci_qs, "wt", encoding="utf-8") as f:
                f.write("# ObjectiveOffset 10\n2 3\n1 1 -3\n2 2 2\n1 2 -1\n")
            dec_qs = Path(td) / "a010_t10_orig_b004_l0.0005.qs.xz"
            with lzma.open(dec_qs, "wt", encoding="utf-8") as f:
                f.write("# ObjectiveOffset 0\n2 1\n1 1 5\n")
            self.assertEqual(vw.resolve_qs_path(td, "a010_t10_orig_b004_l0.0001.qs.xz"), str(sci_qs))
            self.assertEqual(vw.resolve_qs_path(td, "a010_t10_orig_b004_l5e-4.qs.xz"), str(dec_qs))

            sol_ok = Path(td) / "ok.sol"
            sol_ok.write_text("x#1 1\nx#2 1\n", encoding="utf-8")
            # 10 + (-3) + 2 + 2*(-1) = 7
            self.assertEqual(vw.verify_qs_sol(str(sci_qs), str(sol_ok)), 7)

            gph_p = Path(td) / "g.gph"
            gph_p.write_text("p edge 2 1\ne 1 2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "edge conflict"):
                vw.verify_gph_sol(str(gph_p), str(sol_ok))
            sol_mis = Path(td) / "mis.sol"
            sol_mis.write_text("x#1 1\nx#2 0\n", encoding="utf-8")
            self.assertEqual(vw.verify_gph_sol(str(gph_p), str(sol_mis)), 1)

        # CLI archive-integrity check under -O must print honest scope labels and NEVER claim "1610 new proofs verified"
        proc = subprocess.run(
            [sys.executable, "-O", str(SRC_PY / "verify_witnesses.py"), "--repo-root", str(REPO_ROOT)],
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertNotIn("1610 new proofs verified", proc.stdout)
        self.assertIn("archive integrity only", proc.stdout)
        self.assertIn("1470 exact-integer proofs", proc.stdout)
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

    def test_autobudget_companion_archive_and_summary_integrity(self):
        import collections
        import importlib.util
        import analyze_qubolib_dp_study as study

        base_gz = REPO_ROOT / "results" / "qubolib_dp_sweep_raw.jsonl.gz"
        auto_gz = REPO_ROOT / "results" / "qubolib_dp_sweep_autobudget_raw.jsonl.gz"
        auto_sum_path = REPO_ROOT / "results" / "qubolib_dp_study_autobudget_summary.json"
        auto_metrics_path = REPO_ROOT / "results" / "qubolib_dp_autobudget_metrics.json"
        coh_path = REPO_ROOT / "results" / "qubolib_dp_sweep_cohort_ids.tsv"

        self.assertTrue(auto_gz.is_file())
        self.assertTrue(auto_sum_path.is_file())
        self.assertTrue(auto_metrics_path.is_file())

        with open(coh_path, newline="", encoding="utf-8") as f:
            coh_rows = list(csv.DictReader(f, delimiter="\t"))
        coh_ids = [int(r["instance_id"]) for r in coh_rows]
        col_of = {int(r["instance_id"]): r["collection"] for r in coh_rows}
        self.assertEqual(len(coh_ids), 3975)

        auto_recs, auto_errs = study.ingest_sweep_records(study.load_raw_sweep_records(str(auto_gz)))
        self.assertEqual(len(auto_errs), 0)
        self.assertEqual(set(auto_recs.keys()), set(coh_ids))

        # Verify zero SKIPPED_WIDTH / BOUND_ONLY exits and uniform 1024 MiB derived budgets
        auto_status_counts = {m: collections.Counter() for m in ("raw", "strong", "weak")}
        auto_np_status_counts = {m: collections.Counter() for m in ("raw", "strong", "weak")}
        wide_key_runs = {m: 0 for m in ("raw", "strong", "weak")}
        wide_key_opt = {m: 0 for m in ("raw", "strong", "weak")}
        disk_ckpt_runs = {m: 0 for m in ("raw", "strong", "weak")}
        disk_ckpt_opt = {m: 0 for m in ("raw", "strong", "weak")}
        inram_dense_opt = {m: 0 for m in ("raw", "strong", "weak")}
        for iid, rec in auto_recs.items():
            is_np = not col_of[iid].startswith("arXiv")
            for mode in ("raw", "strong", "weak"):
                md = rec[mode]
                auto_status_counts[mode][md["status"]] += 1
                if is_np:
                    auto_np_status_counts[mode][md["status"]] += 1
                self.assertNotIn(md["status"], ("SKIPPED_WIDTH", "BOUND_ONLY"), f"id={iid} {mode}")
                if md["status"] != "OPTIMAL_PREPROCESSED" and not (md["status"] == "NUMERICAL" and md.get("n") == 0):
                    self.assertEqual(md["mem_limit_mib"], 1024.0)
                    self.assertEqual(md["derived_ve_max_w"], 25)
                    self.assertEqual(md["derived_dense_max_eff_w"], 25)
                    self.assertEqual(md["derived_max_states"], 5368709)
                    self.assertEqual(md["derived_wmb_wb"], 10)
                if md.get("used_wide_key"):
                    wide_key_runs[mode] += 1
                    if study.is_opt(md):
                        wide_key_opt[mode] += 1
                if md.get("used_disk_ckpt"):
                    disk_ckpt_runs[mode] += 1
                    if study.is_opt(md):
                        disk_ckpt_opt[mode] += 1
                if md["status"] == "OPTIMAL_DENSE_FDP" and not md.get("used_disk_ckpt"):
                    inram_dense_opt[mode] += 1

        # Verify cross-sweep exact-integer AND continuous-weight parity across all mode pairs
        base_recs = study.load_sweep_records(str(base_gz))
        base_status_counts = {m: collections.Counter() for m in ("raw", "strong", "weak")}
        base_np_status_counts = {m: collections.Counter() for m in ("raw", "strong", "weak")}
        exact_pairs = non_exact_pairs = 0
        max_non_exact_rel = 0.0
        for iid in coh_ids:
            is_np = not col_of[iid].startswith("arXiv")
            for mb in ("raw", "strong", "weak"):
                bm = base_recs[iid][mb]
                base_status_counts[mb][bm["status"]] += 1
                if is_np:
                    base_np_status_counts[mb][bm["status"]] += 1
                if not study.is_opt(bm):
                    continue
                for ma in ("raw", "strong", "weak"):
                    am = auto_recs[iid][ma]
                    if not study.is_opt(am):
                        continue
                    if study.is_strict_exact_opt(bm) and study.is_strict_exact_opt(am):
                        exact_pairs += 1
                        fb = study.parse_exact_rational(bm.get("obj_verified_str"))
                        fa = study.parse_exact_rational(am.get("obj_verified_str"))
                        self.assertIsNotNone(fb, f"Missing/unparseable base exact rational on id={iid} {mb}")
                        self.assertIsNotNone(fa, f"Missing/unparseable auto exact rational on id={iid} {ma}")
                        self.assertEqual(fb, fa, f"Cross-sweep exact mismatch on id={iid} {mb} vs {ma}")
                    else:
                        non_exact_pairs += 1
                        vb, va = float(bm["obj_verified"]), float(am["obj_verified"])
                        rel = abs(vb - va) / max(1.0, abs(vb), abs(va))
                        max_non_exact_rel = max(max_non_exact_rel, rel)
                        self.assertLessEqual(rel, 1e-5, f"Cross-sweep continuous diff {rel} on id={iid} {mb} vs {ma}")

        base_summary = json.loads((REPO_ROOT / "results" / "qubolib_dp_study_summary.json").read_text(encoding="utf-8"))
        summary = json.loads(auto_sum_path.read_text(encoding="utf-8"))
        self.assertEqual(summary["total_loaded"], 3975)
        self.assertEqual(summary["missing"], 0)
        self.assertEqual(summary["audit"]["worker_errors"], 0)
        self.assertEqual(summary["audit"]["verify_failures"], 0)
        self.assertEqual(summary["audit"]["cross_mode_exact_mismatches"], 0)
        self.assertEqual(summary["audit"]["qubolib_opt_conflicts"], 0)
        self.assertEqual(len(summary["audit"]["strict_improvements"]), 104)
        self.assertEqual(summary["non_arxiv_bucket"]["raw_opt"], 778)
        self.assertEqual(summary["non_arxiv_bucket"]["str_opt"], 931)
        self.assertEqual(summary["non_arxiv_bucket"]["wk_opt"], 966)
        self.assertEqual(summary["non_arxiv_bucket"]["raw_only_vs_wk"], 8)
        self.assertEqual(summary["all_bucket"]["raw_opt"], 1658)
        self.assertEqual(summary["all_bucket"]["str_opt"], 1811)
        self.assertEqual(summary["all_bucket"]["wk_opt"], 1846)
        self.assertEqual(summary["all_bucket"]["new_cat_proofs_any"], 1495)

        # Verify ALL frozen Section 6.3 metrics JSON blocks against recomputed archive telemetry
        metrics = json.loads(auto_metrics_path.read_text(encoding="utf-8"))
        self.assertEqual(metrics["protocol"]["mem_limit_mib"], 1024)
        self.assertEqual(metrics["protocol"]["num_shards"], 16)
        self.assertEqual(metrics["protocol"]["derived_limits"]["derived_max_states"], 5368709)
        self.assertEqual(metrics["status_histograms"]["fixed_all"], {m: dict(sorted(base_status_counts[m].items())) for m in ("raw", "strong", "weak")})
        self.assertEqual(metrics["status_histograms"]["auto_all"], {m: dict(sorted(auto_status_counts[m].items())) for m in ("raw", "strong", "weak")})
        self.assertEqual(metrics["status_histograms"]["fixed_non_planted"], {m: dict(sorted(base_np_status_counts[m].items())) for m in ("raw", "strong", "weak")})
        self.assertEqual(metrics["status_histograms"]["auto_non_planted"], {m: dict(sorted(auto_np_status_counts[m].items())) for m in ("raw", "strong", "weak")})
        self.assertEqual(metrics["status_histograms"]["totals_11925_runs"], {
            "fixed_skipped_width": sum(base_status_counts[m]["SKIPPED_WIDTH"] for m in ("raw", "strong", "weak")),
            "fixed_bound_only": sum(base_status_counts[m]["BOUND_ONLY"] for m in ("raw", "strong", "weak")),
            "auto_skipped_width": sum(auto_status_counts[m]["SKIPPED_WIDTH"] for m in ("raw", "strong", "weak")),
            "auto_bound_only": sum(auto_status_counts[m]["BOUND_ONLY"] for m in ("raw", "strong", "weak")),
            "auto_time_limit": sum(auto_status_counts[m]["TIME_LIMIT"] for m in ("raw", "strong", "weak")),
            "auto_mem_limit": sum(auto_status_counts[m]["MEM_LIMIT"] for m in ("raw", "strong", "weak")),
            "auto_numerical": sum(auto_status_counts[m]["NUMERICAL"] for m in ("raw", "strong", "weak")),
        })
        self.assertEqual(metrics["non_planted_completions_including_numerical"]["raw"], 931)
        self.assertEqual(metrics["non_planted_completions_including_numerical"]["strong"], 1105)
        self.assertEqual(metrics["non_planted_completions_including_numerical"]["weak"], 1140)
        self.assertEqual(metrics["engine_features"]["wide_key_runs"], wide_key_runs)
        self.assertEqual(metrics["engine_features"]["wide_key_optimal"], wide_key_opt)
        self.assertEqual(metrics["engine_features"]["disk_ckpt_runs"], disk_ckpt_runs)
        self.assertEqual(metrics["engine_features"]["disk_ckpt_optimal"], disk_ckpt_opt)
        self.assertEqual(metrics["engine_features"]["in_ram_dense_fdp_optimal"], inram_dense_opt)
        for m in ("raw", "strong", "weak"):
            gained = [i for i in coh_ids if study.is_opt(auto_recs[i][m]) and not study.is_opt(base_recs[i][m])]
            lost = [i for i in coh_ids if not study.is_opt(auto_recs[i][m]) and study.is_opt(base_recs[i][m])]
            g_np = [i for i in gained if not col_of[i].startswith("arXiv")]
            l_np = [i for i in lost if not col_of[i].startswith("arXiv")]
            self.assertEqual(metrics["mode_transitions_vs_fixed"][m], {
                "gained_all": len(gained),
                "lost_all": len(lost),
                "net_all": len(gained) - len(lost),
                "gained_non_planted": len(g_np),
                "lost_non_planted": len(l_np),
                "net_non_planted": len(g_np) - len(l_np),
                "empty_residual_solve_gained": sum(auto_recs[i][m]["status"] == "OPTIMAL_PREPROCESSED" for i in gained),
                "empty_residual_solve_lost": sum(base_recs[i][m]["status"] == "OPTIMAL_PREPROCESSED" for i in lost),
                "solved_dp_to_empty_residual": sum(
                    base_recs[i][m]["status"] != "OPTIMAL_PREPROCESSED" and study.is_opt(base_recs[i][m]) and auto_recs[i][m]["status"] == "OPTIMAL_PREPROCESSED"
                    for i in coh_ids
                ),
                "solved_empty_residual_to_dp": sum(
                    base_recs[i][m]["status"] == "OPTIMAL_PREPROCESSED" and auto_recs[i][m]["status"] != "OPTIMAL_PREPROCESSED" and study.is_opt(auto_recs[i][m])
                    for i in coh_ids
                ),
            })
        self.assertEqual(metrics["cross_sweep_parity_all_mode_pairs"]["exact_overlap_pairs"], exact_pairs)
        self.assertEqual(metrics["cross_sweep_parity_all_mode_pairs"]["non_exact_overlap_pairs"], non_exact_pairs)
        self.assertEqual(metrics["cross_sweep_parity_all_mode_pairs"]["exact_mismatches"], 0)
        self.assertEqual(metrics["cross_sweep_parity_all_mode_pairs"]["non_exact_diffs_gt_1e5"], 0)
        self.assertAlmostEqual(metrics["cross_sweep_parity_all_mode_pairs"]["max_non_exact_rel_diff"], max_non_exact_rel, places=18)
        tiers = metrics["unflagged_certification_tiers_canonical"]
        self.assertEqual(tiers["sweep_total"], 1495)
        self.assertEqual(tiers["sweep_total_including_numerical"], 1639)
        self.assertEqual(tiers["exact_integer_proof_sweep"], 1495)
        self.assertEqual(tiers["exact_integer_proof_non_planted"], 615)
        self.assertEqual(tiers["exact_integer_proof_planted"], 880)
        self.assertEqual(tiers["exact_integer_proof_with_openmp_qplib"], 1501)
        self.assertEqual(tiers["binary64_ve_exact_residual"], 0)
        self.assertEqual(tiers["binary64_ve_rounded_residual"], 0)
        self.assertEqual(tiers["binary64_ve_total"], 0)
        self.assertEqual(tiers["rounded_empty_residual"], 0)
        self.assertEqual(tiers["exact_integer_proof_non_planted"] + tiers["exact_integer_proof_planted"], tiers["exact_integer_proof_sweep"])
        self.assertEqual(tiers["binary64_ve_exact_residual"] + tiers["binary64_ve_rounded_residual"], tiers["binary64_ve_total"])
        self.assertEqual(tiers["exact_integer_proof_sweep"] + tiers["binary64_ve_total"] + tiers["rounded_empty_residual"], 1495)

        imp_b = {row[0] for row in base_summary["audit"]["strict_improvements"]}
        imp_a = {row[0] for row in summary["audit"]["strict_improvements"]}
        si_blk = metrics["strict_improvements_vs_fixed"]
        self.assertEqual(si_blk["fixed_sweep"], len(imp_b))
        self.assertEqual(si_blk["auto_sweep"], len(imp_a))
        self.assertEqual(si_blk["added_count"], len(imp_a - imp_b))
        self.assertEqual(si_blk["lost_count"], len(imp_b - imp_a))
        self.assertEqual([r["instance_id"] for r in si_blk["added_instances"]], sorted(imp_a - imp_b))

        gen_path = REPO_ROOT / "paper-integration" / "generate_dp_synergy_latex.py"
        spec = importlib.util.spec_from_file_location("gen_dp_synergy_latex_ab", str(gen_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        recomputed_auto = mod.compute_metrics_from_sweep(str(auto_gz), str(coh_path))
        self.check_sweep_metrics(recomputed_auto, metrics["computed_metrics"])

    def test_launcher_resume_config_mismatch_rejected_unless_forced(self):
        import launch_qubolib_dp_sweep as launcher

        # Validate --mem-limit-mib canonical normalization and error rejection
        for empty_or_zero in (None, "", "   ", "0", "0.0", " 0.0 "):
            self.assertIsNone(launcher.normalize_mem_limit_mib(empty_or_zero))
        self.assertEqual(launcher.normalize_mem_limit_mib("1024"), "1024")
        self.assertEqual(launcher.normalize_mem_limit_mib("1024.0"), "1024")
        self.assertEqual(launcher.normalize_mem_limit_mib(" 1024 "), "1024")
        self.assertEqual(launcher.normalize_mem_limit_mib("512.5"), "512.5")
        for bad in ("-1", "nan", "inf", "-inf", "1e20", "1024MiB"):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad!r}"):
                launcher.normalize_mem_limit_mib(bad)

        with tempfile.TemporaryDirectory() as td:
            bin_p = Path(td) / "qubo_dp_unified"
            jl_p = Path(td) / "worker.jl"
            bin_p.write_bytes(b"binary-v1")
            jl_p.write_text("# worker v1\n", encoding="utf-8")
            run_dir = Path(td) / "run"
            run_dir.mkdir()

            h5_p = Path(td) / "archive.h5"
            h5_p.write_bytes(b"h5-v1")
            with self.assertRaises(ValueError):
                launcher.build_run_config(
                    dp_bin=str(bin_p), worker_jl=str(jl_p),
                    prep_budget="5.0", ve_max_w="22", pruned_max_fw="48",
                    wmb_wb="10", max_states="500000", dp_tl="6.0", save_witness="1",
                    h5_path=str(h5_p), num_shards=0,
                )

            cfg1 = launcher.build_run_config(
                dp_bin=str(bin_p), worker_jl=str(jl_p),
                prep_budget="5.0", ve_max_w="22", pruned_max_fw="48",
                wmb_wb="10", max_states="500000", dp_tl="6.0", save_witness="1",
                h5_path=str(h5_p),
            )
            self.assertIn("h5_size_bytes", cfg1)
            self.assertIn("project_toml_sha256", cfg1)
            # Legacy prior records without config file must be refused unless forced
            with self.assertRaisesRegex(RuntimeError, "provenance metadata"):
                launcher.validate_or_write_resume_config(run_dir, cfg1, has_prior_records=True, force_resume=False)

            # Fresh run writes config cleanly; identical resume succeeds
            launcher.validate_or_write_resume_config(run_dir, cfg1, has_prior_records=False)
            launcher.validate_or_write_resume_config(run_dir, cfg1, has_prior_records=True)

            # Mutated binary or changed h5 archive size must fail unless forced
            bin_p.write_bytes(b"binary-v2")
            cfg2 = launcher.build_run_config(
                dp_bin=str(bin_p), worker_jl=str(jl_p),
                prep_budget="5.0", ve_max_w="22", pruned_max_fw="48",
                wmb_wb="10", max_states="500000", dp_tl="6.0", save_witness="1",
                h5_path=str(h5_p),
            )
            with self.assertRaisesRegex(RuntimeError, "dp_bin_sha256"):
                launcher.validate_or_write_resume_config(run_dir, cfg2, has_prior_records=True, force_resume=False)
            launcher.validate_or_write_resume_config(run_dir, cfg2, has_prior_records=True, force_resume=True)

            # Establish auto-budget baseline, verify "1024.0" matches "1024", then isolate mem_limit_mib & num_shards mismatches
            cfg3 = launcher.build_run_config(
                dp_bin=str(bin_p), worker_jl=str(jl_p),
                prep_budget="5.0", ve_max_w="0", pruned_max_fw="0",
                wmb_wb="0", max_states="0", dp_tl="6.0", save_witness="1",
                h5_path=str(h5_p), mem_limit_mib="1024", num_shards=6,
            )
            self.assertEqual(cfg3["mem_limit_mib"], "1024")
            self.assertEqual(cfg3["num_shards"], 6)
            launcher.validate_or_write_resume_config(run_dir, cfg3, has_prior_records=True, force_resume=True)

            cfg3_equiv = launcher.build_run_config(
                dp_bin=str(bin_p), worker_jl=str(jl_p),
                prep_budget="5.0", ve_max_w="0", pruned_max_fw="0",
                wmb_wb="0", max_states="0", dp_tl="6.0", save_witness="1",
                h5_path=str(h5_p), mem_limit_mib="1024.0", num_shards=6,
            )
            launcher.validate_or_write_resume_config(run_dir, cfg3_equiv, has_prior_records=True, force_resume=False)

            cfg_mem_only = launcher.build_run_config(
                dp_bin=str(bin_p), worker_jl=str(jl_p),
                prep_budget="5.0", ve_max_w="0", pruned_max_fw="0",
                wmb_wb="0", max_states="0", dp_tl="6.0", save_witness="1",
                h5_path=str(h5_p), mem_limit_mib="512", num_shards=6,
            )
            with self.assertRaisesRegex(RuntimeError, r"\(mem_limit_mib: prior='1024' vs current='512'\)"):
                launcher.validate_or_write_resume_config(run_dir, cfg_mem_only, has_prior_records=True, force_resume=False)

            cfg4 = launcher.build_run_config(
                dp_bin=str(bin_p), worker_jl=str(jl_p),
                prep_budget="5.0", ve_max_w="0", pruned_max_fw="0",
                wmb_wb="0", max_states="0", dp_tl="6.0", save_witness="1",
                h5_path=str(h5_p), mem_limit_mib="1024", num_shards=12,
            )
            with self.assertRaisesRegex(RuntimeError, r"\(num_shards: prior=6 vs current=12\)"):
                launcher.validate_or_write_resume_config(run_dir, cfg4, has_prior_records=True, force_resume=False)

            # Verify CLI subprocess rejects --num-shards 0 and invalid --mem-limit-mib before creating run_dir
            cli_dir = Path(td) / "cli_reject"
            for bad_args in (["--num-shards", "0"], ["--mem-limit-mib", "-1"], ["--mem-limit-mib", "nan"]):
                proc = subprocess.run(
                    [
                        sys.executable, "-O", str(SRC_PY / "launch_qubolib_dp_sweep.py"),
                        "--h5-path", str(h5_p), "--dp-bin", str(bin_p), "--worker-jl", str(jl_p),
                        "--run-dir", str(cli_dir), *bad_args,
                    ],
                    text=True, capture_output=True, check=False,
                )
                self.assertNotEqual(proc.returncode, 0, f"Expected non-zero exit for {bad_args}")
                self.assertIn("ValueError", proc.stderr)
                self.assertFalse(cli_dir.exists(), f"CLI created run_dir on invalid args {bad_args}")

    def test_mis_dual_certificate_exact_replay_and_metadata_fix(self):
        import cg_tw_dp_mis_v2 as mis

        mis_json = json.loads((REPO_ROOT / "results" / "mis_open11_certified_lp.json").read_text(encoding="utf-8"))
        self.assertNotIn("W<=12", mis_json["method"])
        self.assertIn("W in {8, 10}", mis_json["method"])
        report_txt = (REPO_ROOT / "REPORT.md").read_text(encoding="utf-8")
        self.assertNotIn(r"W \le 12", report_txt)
        self.assertIn(r"W \in \{8, 10\}", report_txt)

        # Synthetic 5-cycle + isolated triangle (alpha = 2 + 1 = 3):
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

        # Adversarial 90-vertex path (nv=90, treewidth=1 <= W_tw=10) with high-weight non-adjacent vertices:
        # exact VE must solve this in milliseconds without exponential 2^30 blowup.
        n_path = 90
        p_adj = [set() for _ in range(n_path)]
        for i in range(n_path - 1):
            p_adj[i].add(i + 1)
            p_adj[i + 1].add(i)
        p_weights = [1] * n_path
        for k in range(30):
            p_weights[3 * k + 1] = 100 - k
        # Exact linear DP reference on the path
        dp0, dp1 = 0, p_weights[0]
        for i in range(1, n_path):
            dp0, dp1 = max(dp0, dp1), dp0 + p_weights[i]
        expected_path_mwis = max(dp0, dp1)
        got_path_mwis = mis.exact_mwis_branch_and_bound(list(range(n_path)), p_adj, p_weights)
        self.assertEqual(got_path_mwis, expected_path_mwis)

        path_cert = {
            "n": n_path,
            "D": 1,
            "cliques": [],
            "odd_cycles": [],
            "tw_subgraphs": [{"verts": list(range(n_path)), "mu": p_weights, "val_int": expected_path_mwis}],
            "deficits": [0] * n_path,
            "cert_num": expected_path_mwis,
            "cert_int": expected_path_mwis,
        }
        self.assertEqual(mis.verify_mis_dual_certificate(n_path, p_adj, path_cert, verify_tw_exact=True), expected_path_mwis)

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

        # Missing odd-cycle edge, negative multiplier, coverage deficit violation, and cert_num mismatch
        bad_odd = json.loads(json.dumps(cert))
        bad_odd["odd_cycles"][0]["verts"] = [0, 2, 1, 3, 4]
        with self.assertRaisesRegex(ValueError, "Missing odd-cycle edge"):
            mis.verify_mis_dual_certificate(8, adj, bad_odd, verify_tw_exact=True)

        bad_neg = json.loads(json.dumps(cert))
        bad_neg["odd_cycles"][0]["y"] = -1
        with self.assertRaisesRegex(ValueError, "Negative"):
            mis.verify_mis_dual_certificate(8, adj, bad_neg, verify_tw_exact=True)

        bad_cov = json.loads(json.dumps(cert))
        bad_cov["odd_cycles"][0]["y"] = D - 1
        bad_cov["cert_num"] = 2 * (D - 1) + D
        bad_cov["cert_int"] = bad_cov["cert_num"] // D
        with self.assertRaisesRegex(ValueError, "Dual feasibility violated"):
            mis.verify_mis_dual_certificate(8, adj, bad_cov, verify_tw_exact=True)

        bad_num = json.loads(json.dumps(cert))
        bad_num["cert_num"] += 1
        with self.assertRaisesRegex(ValueError, "cert_num mismatch"):
            mis.verify_mis_dual_certificate(8, adj, bad_num, verify_tw_exact=True)

    def test_qoblib_baseline_loader_and_manifest_summary_parity(self):
        import build_qoblib_witnesses as bq
        import sweep_a050_all48 as sw48

        # Synthetic live QOBLIB fixture with po_-prefixed rows AND diverging live_status vs MIP_Schicker status
        with tempfile.TemporaryDirectory() as td:
            sol_readme = Path(td) / "06-portfolio" / "solutions" / "README.md"
            sol_readme.parent.mkdir(parents=True)
            sol_readme.write_text(
                "| Instance | Best Known | Status | Source | Date |\n"
                "| :------- | ---------: | :----- | :----- | :--- |\n"
                "| po_a050_t10_orig_b020_l1e-6 | -499339 | best known | reference | - |\n"
                "| a050_t10_orig_b020_l1e-5 | -478956 | best known | reference | - |\n"
                "| a010_t10_orig_b004_l0 | -110541 | optimal | reference | - |\n",
                encoding="utf-8",
            )
            sub_dir = Path(td) / "06-portfolio" / "submissions" / "20250819_MIP_Schicker" / "g1" / "r1"
            sub_dir.mkdir(parents=True)
            (sub_dir / "batch_summary.csv").write_text(
                "Problem,Best Objective Value,Optimality Bound,Total Runtime,# Successful Runs\n"
                "po_a050_t10_orig_b020_l1e-6,-499339,-499388.0,8.57,1\n"
                "po_a050_t10_orig_b020_l1e-5,-478956,-486617.2,3600.0,0\n"
                "po_a010_t10_orig_b004_l0,-110541,-110541.0,1.2,1\n",
                encoding="utf-8",
            )
            bqp_loaded, gur_loaded = bq.load_qoblib_portfolio_baselines(td)
            self.assertEqual(bqp_loaded["a050_t10_orig_b020_l1e-06"]["live_status"], "best known")
            self.assertEqual(bqp_loaded["a050_t10_orig_b020_l1e-06"]["bqp_status"], "OPTIMAL")
            self.assertEqual(bqp_loaded["a050_t10_orig_b020_l1e-05"]["bqp_status"], "TIME_LIMIT")
            self.assertEqual(bqp_loaded["a010_t10_orig_b004_l0.0"]["live_status"], "optimal")
            self.assertEqual(bqp_loaded["a010_t10_orig_b004_l0.0"]["bqp_status"], "OPTIMAL")
            self.assertEqual(len(gur_loaded), 3)

            sw_bqp, _, sw_gur = sw48.load_portfolio_baselines(td)
            self.assertEqual(sw_bqp[(50, 10, "orig", 20, 1e-6)], (-499339, "OPTIMAL"))
            self.assertEqual(sw_bqp[(50, 10, "orig", 20, 1e-5)], (-478956, "TIME_LIMIT"))
            self.assertIn((50, 10, "orig", 20, 1e-6), sw_gur)
            self.assertIn((50, 10, "orig", 20, 1e-5), sw_gur)

        manifest = json.loads((REPO_ROOT / "witnesses/qoblib/qoblib_witness_manifest.json").read_text(encoding="utf-8"))
        # Construct bqp map with exact 22 proved instances marked "optimal" in live QOBLIB
        bqp = {}
        opt_marked = 0
        for r in manifest["portfolio_a010"] + manifest["portfolio_a050"]:
            if r["proved_optimal"] and opt_marked < manifest["summary"]["portfolio_live_solutions_optimal"]:
                bqp[r["instance"]] = {"live_status": "optimal"}
                opt_marked += 1
            else:
                bqp[r["instance"]] = {"live_status": "best known"}
        computed = bq.compute_manifest_summary(
            manifest["portfolio_a010"], manifest["portfolio_a050"], manifest["independentset_exact"], bqp
        )
        self.assertEqual(len(computed), 14)
        self.assertEqual(computed, manifest["summary"])

    def check_sweep_metrics(self, actual, frozen, abs_tol=1e-14):
        # Python 3.12 changed float summation. Keep counts and keys exact.
        self.assertEqual(actual.keys(), frozen.keys())
        for key, expected in frozen.items():
            if isinstance(expected, dict):
                self.check_sweep_metrics(actual[key], expected, abs_tol)
            elif isinstance(expected, float):
                self.assertTrue(math.isclose(actual[key], expected, rel_tol=1e-12, abs_tol=abs_tol),
                                f"{key}: {actual[key]} != {expected}")
            else:
                self.assertEqual(actual[key], expected, key)

    def test_latex_generator_recomputes_from_archived_jsonl_gz(self):
        import importlib.util

        gen_path = REPO_ROOT / "paper-integration" / "generate_dp_synergy_latex.py"
        spec = importlib.util.spec_from_file_location("gen_dp_synergy_latex", str(gen_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        recomputed = mod.compute_metrics_from_sweep(
            str(REPO_ROOT / "results" / "qubolib_dp_sweep_raw.jsonl.gz"),
            str(REPO_ROOT / "results" / "qubolib_dp_sweep_cohort_ids.tsv"),
        )
        frozen = json.loads((REPO_ROOT / "results" / "dp_synergy_computed_metrics.json").read_text(encoding="utf-8"))
        # The baseline publishes six decimal places.
        self.check_sweep_metrics(recomputed, frozen, abs_tol=5.01e-7)

        # Verify subprocess execution under python3 -O reproduces committed macros and tabular bodies byte-identically
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            subprocess.run(
                [sys.executable, "-O", str(gen_path), "--out-dir", str(out_dir)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                (out_dir / "dp_synergy_macros.tex").read_text(encoding="utf-8"),
                (REPO_ROOT / "paper-integration" / "dp_synergy_macros.tex").read_text(encoding="utf-8"),
            )
            for tbl in ("dp_collection_table.tex", "dp_speedup_table.tex", "dp_guard_ablation_table.tex"):
                self.assertEqual(
                    (out_dir / "tables" / tbl).read_text(encoding="utf-8"),
                    (REPO_ROOT / "paper-integration" / "tables" / tbl).read_text(encoding="utf-8"),
                )

            # Synthetic recompute_census_dedup test + missing-column rejection on cohort-only TSV
            wit_gz = out_dir / "dp_wit.jsonl.gz"
            with gzip.open(wit_gz, "wt", encoding="utf-8") as f:
                f.write(json.dumps({
                    "instance_id": 1, "collection": "mqlib", "family": "Rudy", "name": "g1.txt",
                    "sense": "max", "mode": "raw", "status": "OPTIMAL_EXACT_VE",
                    "exact_int": True, "residual_exact": True, "strict_incumbent_improvement": False,
                    "obj_verified": 10.0, "obj_verified_str": "10//1",
                }) + "\n")
                f.write(json.dumps({
                    "instance_id": 2, "collection": "mqlib", "family": "Rudy", "name": "g2.txt",
                    "sense": "max", "mode": "raw", "status": "OPTIMAL_EXACT_VE",
                    "exact_int": False, "residual_exact": True, "strict_incumbent_improvement": False,
                    "obj_verified": 9.9, "obj_verified_str": "99//10",
                }) + "\n")
                f.write(json.dumps({
                    "instance_id": 3, "collection": "mqlib", "family": "Rudy", "name": "g3.txt",
                    "sense": "max", "mode": "weak", "status": "OPTIMAL_EXACT_VE",
                    "exact_int": True, "residual_exact": True, "strict_incumbent_improvement": False,
                    "obj_verified": 20.0, "obj_verified_str": "20//1",
                }) + "\n")
            par_csv = out_dir / "parent.csv"
            par_csv.write_text(
                "instance_id,global_optimal,objective_exact\n"
                "1,true,10//1\n"
                "2,true,10//1\n",
                encoding="utf-8",
            )
            cens_tsv = out_dir / "census.tsv"
            cens_tsv.write_text(
                "instance_id\tcollection\tfamily\tn_orig\tm_orig\thistorical_n_weak\n"
                "1\tmqlib\tRudy\t10\t20\t0\n"
                "2\tmqlib\tRudy\t12\t24\t0\n"
                "3\tmqlib\tOther\t50\t1000\t100\n",
                encoding="utf-8",
            )
            syn = mod.recompute_census_dedup(str(wit_gz), str(par_csv), str(cens_tsv))
            self.assertEqual(syn["overlap_with_parent_census"], 2)
            self.assertEqual(syn["overlap_exact_int_exact_matches"], 1)
            self.assertEqual(syn["overlap_float_ve_disagreements_count"], 1)
            self.assertEqual(syn["outside_census_non_planted_exact_int"], 1)
            self.assertEqual(syn["mqlib_selection_only_via_historical_n_weak"], 1)

            with self.assertRaisesRegex(ValueError, "census_all_9294.tsv"):
                mod.recompute_census_dedup(
                    str(wit_gz), str(par_csv), str(REPO_ROOT / "results" / "qubolib_dp_sweep_cohort_ids.tsv")
                )

    def test_discopt_patch_hunks_and_fixes(self):
        patch_txt = (REPO_ROOT / "src/patches/discopt_boolean_levels_wmb_prune.patch").read_text(encoding="utf-8")
        self.assertIn("594f7935e85dcebd5b03cb6d29e9d524c7730833", patch_txt)
        self.assertIn("w_b > 20 || max_states == 0", patch_txt)
        self.assertIn("if lb0 > incumbent {", patch_txt)
        self.assertIn("MAX_HISTORY_ENTRIES", patch_txt)
        self.assertIn("pruned_memory = max_states * 64 + n * (1 << min(w_b, 20)) * 8 + 2**29 + 2**26", patch_txt)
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
