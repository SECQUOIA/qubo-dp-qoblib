"""Sweep failure, retry and provenance regressions without a solver or Julia."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

SRC = Path(__file__).resolve().parents[1] / "src" / "python"
sys.path.insert(0, str(SRC))

import analyze_qubolib_dp_study as study
import launch_qubolib_dp_sweep as launcher


class TestSweepReliability(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.run_dir = self.root / "run"
        self.cohort = self.root / "cohort.tsv"
        self.cohort.write_text("instance_id\tn_orig\tcollection\tfamily\n1\t2\tqplib\ttest\n")
        self.fake = self.root / "fake-julia"
        self.fake.write_text(
            '#!/bin/sh\n'
            'echo "$QUBO_DP_THREADS $QUBO_DP_WORKERS $QUBO_DP_MEM_LIMIT_MIB"\n'
            'printf "%s\\n" "$WORKER_OUTPUT" > "$7"\n'
        )
        self.fake.chmod(0o700)
        self.h5 = self.root / "archive.h5"
        self.h5.write_bytes(b"abc")

    def launch(self, *rows):
        env = dict(os.environ, QUBOLIB_CENSUS_TSV="", QUBO_DP_THREADS="8", QUBO_DP_WORKERS="9",
                   QUBO_DP_MEM_LIMIT_MIB="128.0", WORKER_OUTPUT="\n".join(map(json.dumps, rows)))
        return subprocess.run(
            [sys.executable, str(SRC / "launch_qubolib_dp_sweep.py"), "--cohort-tsv", self.cohort,
             "--run-dir", self.run_dir, "--num-shards", "1", "--julia-bin", self.fake,
             "--worker-jl", self.fake, "--dp-bin", self.fake, "--h5-path", self.h5],
            text=True, capture_output=True, env=env, timeout=15,
        )

    def test_failure_is_retried_and_changed_cohort_cannot_reuse_results(self):
        failure = self.launch({"instance_id": 1, "status": "ERROR_WORKER"})
        self.assertEqual(failure.returncode, 1, failure.stderr)
        self.assertIn("0/1 done", failure.stdout)
        self.assertEqual((self.run_dir / "shard_00.log").read_text().strip(), "1 1 128")
        modes = {mode: {"status": "TIME_LIMIT", "obj_dp": 1.0, "obj_verified": 1.0, "verify_diff": 0.0}
                 for mode in ("raw", "strong", "weak")}
        retry = self.launch({"instance_id": 1, **modes})
        self.assertEqual(retry.returncode, 0, retry.stderr)
        self.assertIn("1/1 done", retry.stdout)
        stale = self.run_dir / "shard_00_old.jsonl"
        stale.write_text(json.dumps({"instance_id": 1, **modes, "stale": True}) + "\n")
        self.assertNotIn("stale", study.load_sweep_records(self.run_dir)[1])

        self.cohort.write_text("instance_id\tn_orig\tcollection\tfamily\n2\t2\tqplib\ttest\n")
        changed = self.launch()
        self.assertNotEqual(changed.returncode, 0)
        self.assertIn("cohort_ids_sha256", changed.stderr)
        self.assertIn("1\t2\tqplib", (self.run_dir / "cohort_ids.tsv").read_text())
        self.assertEqual(set(study.load_sweep_records(self.run_dir)), {1})

    def test_literal_run_directory_and_same_size_archive_change(self):
        self.run_dir = self.root / "run[1]"
        self.run_dir.mkdir()
        sibling = self.root / "run1"
        sibling.mkdir()
        files = (sibling / "shard_00.log", self.run_dir / "shard_00.jsonl.gz")
        for f in files:
            f.write_bytes(b"keep")
        self.assertEqual(self.launch().returncode, 1)
        self.assertEqual([f.read_bytes() for f in files], [b"keep", b"keep"])
        self.h5.write_bytes(b"abd")
        self.assertIn("h5_sha256", self.launch().stderr)

    def test_partial_records_and_foreign_ids_do_not_complete_a_shard(self):
        modes = {mode: {"status": "OPTIMAL_EXACT_VE", "obj_dp": 1.0, "obj_verified": 1.0, "verify_diff": 0.0}
                 for mode in ("raw", "strong", "weak")}
        result = self.launch({"instance_id": 2, **modes})
        self.assertEqual(result.returncode, 1)
        self.assertIn("missing IDs=[1]", result.stderr)
        path = self.run_dir / "shard_00.jsonl"
        with path.open("ab") as f:
            for row in ({"instance_id": 1, "raw": modes["raw"]},
                        {"instance_id": 1, **modes, "weak": {}},
                        {"instance_id": 1, **modes, "strong": {"status": "ERROR_OVERFLOW"}}):
                f.write(json.dumps(row).encode() + b"\n")
            f.write(b'{"instance_id":1,"raw":')
        self.assertEqual([iid for iid, _ in launcher.completed_rows(path)], [2])
        (self.run_dir / launcher.CONFIG_FILENAME).unlink()
        self.assertIn("without sweep_run_config.json", self.launch().stderr)
        self.assertTrue(path.exists())

    def test_numerical_candidates_are_completed_but_never_optimal(self):
        candidate = {"status": "NUMERICAL", "obj_dp": 1.0, "obj_verified": 1.0, "verify_diff": 0.0}
        self.assertFalse(study.is_opt(candidate))
        self.assertFalse(study.is_strict_exact_opt(candidate))
        record = dict.fromkeys(("raw", "strong", "weak"), candidate)
        path = self.root / "shard_00.jsonl"
        invalid = [
            {"verify_diff": 1.0}, {"verify_diff": "bad"}, {"verify_diff": None},
            {"verify_diff": -1.0}, {"verify_diff": float("nan")}, {"obj_dp": 2.0},
            {"obj_verified_str": "1//0"}, {"lb": 1.0}, {"lb_dp": 1.0},
            {"status": "OPTIMAL_PREPROCESSED", "exact_int": True, "residual_exact": True,
             "verify_diff_exact": 1.0},
        ]
        with path.open("w") as out:
            print(json.dumps({"instance_id": 1, **record}), file=out)
            for iid, bad in enumerate(invalid, 2):
                print(json.dumps({"instance_id": iid, **record, "raw": {**candidate, **bad}}), file=out)
        self.assertEqual([iid for iid, _ in launcher.completed_rows(path)], [1])
        self.assertEqual(set(study.load_sweep_records(path)), {1})

    def test_error_only_analysis_writes_audit(self):
        db = self.root / "index.db"
        with sqlite3.connect(db) as con:
            con.executescript("""
                CREATE TABLE Instances(instance, sense, name);
                CREATE TABLE Solutions(instance, value, optimal);
                CREATE TABLE SolutionRecords(instance, qubo_value, proven_optimal);
            """)
        con.close()
        raw = self.root / "errors.jsonl"
        raw.write_text('{"instance_id":1,"status":"ERROR_WORKER"}\n')
        summary = self.root / "audit.json"
        result = subprocess.run(
            [sys.executable, str(SRC / "analyze_qubolib_dp_study.py"), "--cohort-tsv", self.cohort,
             "--db-path", db, "--sweep-input", raw, "--out-json", summary, "--census-tsv", ""],
            text=True, capture_output=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        audit = json.loads(summary.read_text())
        self.assertEqual((audit["total_loaded"], audit["missing"], audit["audit"]["worker_errors"]), (0, 1, 1))

    def test_ambiguous_study_directory_and_missing_exactness_flags(self):
        (self.root / "shard_00.jsonl").touch()
        (self.root / "study.jsonl.gz").touch()
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            study.load_sweep_records(self.root)
        mode = {"status": "OPTIMAL_EXACT_VE", "exact_int": True}
        self.assertTrue(study.is_opt(mode))
        self.assertFalse(study.is_strict_exact_opt(mode))
        self.assertFalse(study.is_strict_exact_opt({**mode, "residual_exact": "false"}))
        self.assertTrue(study.is_strict_exact_opt({**mode, "residual_exact": True}))


if __name__ == "__main__":
    unittest.main()
