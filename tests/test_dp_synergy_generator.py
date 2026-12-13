"""Regression checks for the paper's census comparisons and sweep selection."""
import gzip
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "paper-integration" / "generate_dp_synergy_latex.py"
spec = importlib.util.spec_from_file_location("dp_synergy", GENERATOR)
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)


class PaperCensusTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.witness = Path(scratch.name) / "dp.jsonl.gz"
        self.parent = Path(scratch.name) / "parent.csv"
        self.parent.write_text("instance_id,global_optimal,objective_exact\n1,true,1//1\n")
        self.census = Path(scratch.name) / "census.tsv"
        self.census.write_text("collection\tfamily\tn_orig\tm_orig\thistorical_n_weak\n")

    def recompute(self, **changes):
        witness = dict(instance_id=1, collection="mqlib", mode="weak", sense="min",
                       status="OPTIMAL_EXACT_VE", exact_int=False, residual_exact=True,
                       name="test", strict_incumbent_improvement=False, obj_verified_str="0//1")
        with gzip.open(self.witness, "wt") as f:
            f.write(json.dumps(witness | changes) + "\n")
        return generator.recompute_census_dedup(self.witness, self.parent, self.census)

    def test_incomplete_parent_census_cannot_replace_paper_outputs(self):
        self.parent.write_text("instance_id,global_optimal,objective_exact\n")
        out = self.parent.parent / "paper"
        result = subprocess.run(
            [sys.executable, "-O", str(GENERATOR), "--out-dir", out, "--recompute-dedup", self.parent,
             "--census-tsv", self.census], text=True, capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("frozen paper breakdown", result.stderr)
        self.assertFalse(out.exists())

    def test_rejects_disagreement_on_integer_and_rounded_empty_witnesses(self):
        with self.assertRaisesRegex(ValueError, "disagrees with the census optimum"):
            self.recompute(exact_int=True, obj_verified_str="2//1")
        with self.assertRaisesRegex(ValueError, "disagrees with the census optimum"):
            self.recompute(status="OPTIMAL_PREPROCESSED", residual_exact=False)

    def test_disagreement_direction_uses_exact_rationals(self):
        # Both fractions round to 1 in binary64.
        below, above = "18014398509481983//18014398509481984", "18014398509481985//18014398509481984"
        for sense, better, worse in (("min", below, above), ("max", above, below)):
            with self.subTest(sense=sense):
                with self.assertRaisesRegex(ValueError, "not strictly worse"):
                    self.recompute(sense=sense, obj_verified_str=better)
                counts = self.recompute(sense=sense, obj_verified_str=worse)
                self.assertEqual(counts["overlap_float_ve_disagreements_count"], 1)

    def test_rounded_empty_outside_census_does_not_count_as_variable_elimination(self):
        for status, expected in (("OPTIMAL_PREPROCESSED", 0), ("OPTIMAL_EXACT_VE", 1)):
            counts = self.recompute(instance_id=2, status=status, residual_exact=False)
            self.assertEqual(counts["outside_census_non_planted_rounded_ve"], expected)


class PaperSweepTests(unittest.TestCase):
    def test_paper_only_accepts_matching_fixed_cutoff_sweep(self):
        results = ROOT / "results"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "paper"
            cmd = [sys.executable, "-O", str(GENERATOR), "--out-dir", str(out), "--sweep-dir"]
            for path, reason in (
                (results, "Ambiguous sweep directory"),
                (results / "qubolib_dp_sweep_autobudget_raw.jsonl.gz", "fixed-cutoff"),
            ):
                failure = subprocess.run([*cmd, str(path)], text=True, capture_output=True)
                self.assertNotEqual(failure.returncode, 0)
                self.assertIn(reason, failure.stderr)
                self.assertFalse(out.exists())
            subprocess.run([*cmd, str(results / "qubolib_dp_sweep_raw.jsonl.gz")],
                           check=True, capture_output=True)
            table = Path("tables") / "dp_speedup_table.tex"
            self.assertEqual((out / table).read_bytes(), (GENERATOR.parent / table).read_bytes())
