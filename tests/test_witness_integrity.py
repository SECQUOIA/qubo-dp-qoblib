"""Regression tests for the frozen witness archives and their rebuild paths."""
import contextlib
import csv
import gzip
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "python"))
import build_qubolib_witnesses as builder
import verify_witnesses as verifier


class TestWitnessIntegrity(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = self.root / "witnesses"
        shutil.copytree(ROOT / "witnesses", self.archive)

    def assert_invalid(self, message):
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, message):
            verifier.verify_repository_witnesses(self.root)

    def test_csv_numbers_must_match_archived_witness(self):
        path = self.archive / "qubolib/qubolib_220_incumbent_improvements.csv"
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        original = next(r for r in rows if r["instance_id"] == "5811")
        for key, changed in (("verified_obj", "924.0"), ("qubolib_prev_best", "919.0")):
            with self.subTest(field=key):
                with path.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(original))
                    writer.writeheader()
                    writer.writerows({**r, key: changed} if r is original else r for r in rows)
                self.assert_invalid(f"CSV {key} mismatch")

    def test_qplib_manifest_must_agree_with_qubolib_baseline(self):
        path = self.archive / "qplib_open11/qplib_open11_manifest.json"
        rows = json.loads(path.read_text())
        next(r for r in rows if r["instance_id"] == 5811)["qubolib_prev_best"] = 923
        path.write_text(json.dumps(rows))
        self.assert_invalid("QPLIB id=5811: inconsistent improvement metadata")

    def test_proofs_require_an_optimal_status_and_boolean_flags(self):
        path = self.archive / "qubolib/qubolib_1610_new_proofs.jsonl.gz"
        with gzip.open(path, "rt") as f:
            first, tail = json.loads(next(f)), f.read()
        for change, message in (
            ({"status": "TIMEOUT"}, "Unsupported certification"),
            ({"exact_int": "false"}, "JSON booleans"),
            ({"certification_tier": None}, "certification_tier"),
            ({"strict_incumbent_improvement": True}, "strict_incumbent_improvement"),
        ):
            with self.subTest(change=change):
                with gzip.open(path, "wt", compresslevel=1) as f:
                    f.write(json.dumps({**first, **change}) + "\n" + tail)
                self.assert_invalid(message)

    def test_manifest_rejects_duplicate_instances(self):
        path = self.archive / "qoblib/qoblib_witness_manifest.json"
        manifest = json.loads(path.read_text())
        mis = manifest["independentset_exact"]
        mis[0] = mis[1]
        path.write_text(json.dumps(manifest))
        self.assert_invalid("Duplicate QOBLIB instance")

    def test_failed_rebuild_preserves_previous_output(self):
        previous = self.archive / "qplib_open11/qplib_open11_manifest.json"
        previous.write_text("previous result")
        invalid = self.root / "incomplete.jsonl"
        invalid.write_text('{"instance_id": 1, "status": "ERROR_WORKER"}\n')
        with patch.object(builder, "load_metadata", return_value=({}, {}, {})), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "Expected 3975"):
                builder.build_packages(
                    sweep_input=invalid, qplib11_path=ROOT / "results/qplib_open11_exact_openmp.jsonl",
                    index_db="", out_root=self.archive,
                )
        self.assertEqual(previous.read_text(), "previous result")

    def test_rebuild_checks_double_pass_baselines_before_publication(self):
        source = ROOT / "results/qplib_open11_exact_openmp.jsonl"
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        info = {r["instance_id"]: dict(best_val=r["qubolib_best"], proven_opt=False) for r in rows}
        info[5811]["best_val"] = 923
        with patch.object(builder, "load_metadata", return_value=({}, {}, info)), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "baseline disagrees with catalogue on 5811"):
                builder.build_packages(
                    sweep_input=ROOT / "results/qubolib_dp_sweep_raw.jsonl.gz", qplib11_path=source,
                    index_db="", out_root=self.archive,
                )

    def test_filtered_mis_run_keeps_full_summary(self):
        import cg_tw_dp_mis_v2 as mis

        name = "sloane_1dc_64"
        models = self.root / "07-independentset/models/binary_unconstrained/qs_files"
        models.mkdir(parents=True)
        (models / f"{name}.qs.xz").touch()
        result = dict(n=64, clq_ub=12, odd_ub=11, best_lag=10, cert_int=10, total_ms=5)
        args = ["mis", "--qoblib-dir", str(self.root), "--instances", name]
        with (
            patch.object(sys, "argv", args),
            patch.object(mis, "REPO_ROOT", self.root),
            patch.object(mis, "solve_mis_master", return_value=result),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            mis.main()
        subset = self.root / "build/mis_subset_certified_lp.json"
        self.assertEqual(json.loads(subset.read_text())["hard_closed_6"][0]["instance"], name)
        for directory in ("results", "build"):
            self.assertFalse((self.root / directory / "mis_open11_certified_lp.json").exists())
