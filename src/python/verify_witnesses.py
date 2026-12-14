#!/usr/bin/env python3
"""
Standalone exact verifier for the witness packages in witnesses/.

Clearly separates three verification scopes:
  1. Archive integrity: file presence, manifest schema, sequential binary alphabets
     (x#1..x#n with values in {0, 1}, no missing/duplicate indices).
  2. Primal evaluation: exact arbitrary-precision integer evaluation against raw
     QOBLIB 06-portfolio (.qs.xz) and 07-independentset (.gph) models (--qoblib-dir),
     and exact Fraction evaluation against QUBOLib archive.h5 (--h5-path) for all
     11 QPLIB open instances and all 1,619 QUBOLib witnesses.
  3. Optimality certification: NOT re-proved by this script; solver status tiers
     (exact-integer proofs vs. binary64 VE solver statuses vs. rounded empty residuals)
     are reported transparently from archive metadata.
"""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import gzip
import json
import lzma
import math
import os


def classify_certification_tier(status: str, exact_int: bool, residual_exact: bool) -> str:
    """Classify a retained witness after accounting for any rounding at export."""
    if not isinstance(exact_int, bool) or not isinstance(residual_exact, bool):
        raise ValueError("exact_int and residual_exact must be JSON booleans")
    if exact_int and residual_exact and status in {
        "OPTIMAL_EXACT_VE", "OPTIMAL_DENSE_FDP", "OPTIMAL_PRUNED_DP", "OPTIMAL_PREPROCESSED",
        "OPTIMAL_THIN_LEVEL_OPENMP", "OPTIMAL_EMPTY", "OPTIMAL_TRIVIAL",
    }:
        return "exact_integer_proof"
    if status == "OPTIMAL_PREPROCESSED" and not residual_exact:
        return "rounded_empty_residual"
    if status == "OPTIMAL_EXACT_VE" and (not exact_int or not residual_exact):
        return "binary64_ve_solver_status" if residual_exact else "binary64_ve_rounded_residual"
    raise ValueError(f"Unsupported certification metadata: {status=}, {exact_int=}, {residual_exact=}")


def is_strict_improvement(sense: str, objective: float, previous: float | None) -> bool:
    if sense not in ("min", "max"):
        raise ValueError(f"Invalid objective sense {sense!r}")
    if previous is None:
        return False
    if not math.isfinite(previous):
        raise ValueError(f"Invalid previous best {previous!r}")
    eps = 1e-5 * max(1.0, abs(previous))
    return objective < previous - eps if sense == "min" else objective > previous + eps


def improvement_row(record: dict) -> dict:
    """Project a verified witness onto the improvement CSV schema."""
    return {
        **{k: record[k] for k in ("instance_id", "collection", "family", "name", "n", "sense", "qubolib_prev_best")},
        "verified_obj": record["obj_verified"],
        "verified_obj_str": record["obj_verified_str"],
        "mode": record["mode"],
        "status": record["status"],
        "exact_int_cert": record["certification_tier"] == "exact_integer_proof",
        "certification_tier": record["certification_tier"],
    }


def _parse_exact_int_token(tok: str) -> int:
    s = tok.strip()
    try:
        return int(s)
    except ValueError:
        fr = Fraction(s)
        if fr.denominator != 1:
            raise ValueError(f"Expected exact integer token, got {tok!r}")
        return int(fr.numerator)


def parse_exact_rational(val_str: str | None) -> Fraction | None:
    if val_str is None:
        return None
    s = str(val_str).strip()
    if not s:
        return None
    try:
        if "//" in s:
            num, den = s.split("//", 1)
            return Fraction(int(num.strip()), int(den.strip()))
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def read_and_validate_sol_vector(sol_path: str, n: int) -> list[int]:
    """Read an x#1..x#n binary .sol file, rejecting duplicates, gaps, out-of-range, or non-binary values."""
    if n < 0:
        raise ValueError(f"Invalid variable count n={n}")
    x: list[int | None] = [None] * n
    seen = 0
    with open(sol_path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            toks = s.split()
            if len(toks) != 2 or not toks[0].startswith("x#"):
                raise ValueError(f"Malformed line {lineno} in {sol_path}: {line!r}")
            try:
                idx_1 = int(toks[0][2:])
            except ValueError as exc:
                raise ValueError(f"Invalid variable index at line {lineno} in {sol_path}: {toks[0]!r}") from exc
            idx = idx_1 - 1
            if idx < 0 or idx >= n:
                raise ValueError(f"Out-of-range variable index x#{idx_1} (n={n}) at line {lineno} in {sol_path}")
            if toks[1] not in ("0", "1"):
                raise ValueError(f"Non-binary value {toks[1]!r} for x#{idx_1} at line {lineno} in {sol_path}")
            if x[idx] is not None:
                raise ValueError(f"Duplicate variable index x#{idx_1} at line {lineno} in {sol_path}")
            x[idx] = 1 if toks[1] == "1" else 0
            seen += 1
    if seen != n or any(v is None for v in x):
        raise ValueError(f"Incomplete assignment in {sol_path}: found {seen}/{n} distinct variables")
    return [int(v) for v in x]  # type: ignore[arg-type]


def validate_bitstring(x_orig: object, n: int, label: str) -> list[int]:
    """Validate that `x_orig` is a length-n binary string strictly over {'0', '1'}."""
    if not isinstance(x_orig, str):
        raise ValueError(f"{label}: expected binary string x_orig, got {type(x_orig).__name__}")
    if len(x_orig) != n:
        raise ValueError(f"{label}: expected length {n}, got {len(x_orig)}")
    bad = set(x_orig) - {"0", "1"}
    if bad:
        raise ValueError(f"{label}: non-binary characters in x_orig: {sorted(bad)!r}")
    return [1 if ch == "1" else 0 for ch in x_orig]


def verify_qs_sol(qs_xz_path: str, sol_path: str) -> int:
    offset = 0
    n = 0
    lin: dict[int, int] = {}
    quad: list[tuple[int, int, int]] = []
    entries = 0
    with lzma.open(qs_xz_path, "rt", encoding="utf-8") as f:
        got_hdr = False
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                if "ObjectiveOffset" in s:
                    offset = _parse_exact_int_token(s.split()[-1])
                continue
            toks = s.split()
            if not got_hdr:
                if len(toks) < 2:
                    raise ValueError(f"Malformed .qs header in {qs_xz_path}: {line!r}")
                n, expected_entries = int(toks[0]), int(toks[1])
                got_hdr = True
            else:
                if len(toks) < 3:
                    raise ValueError(f"Malformed .qs entry in {qs_xz_path}: {line!r}")
                i, j, v = int(toks[0]) - 1, int(toks[1]) - 1, _parse_exact_int_token(toks[2])
                entries += 1
                if i < 0 or i >= n or j < 0 or j >= n:
                    raise ValueError(f"Out-of-range .qs index ({i+1}, {j+1}) in {qs_xz_path}")
                if v == 0:
                    continue
                if i == j:
                    lin[i] = lin.get(i, 0) + v
                else:
                    quad.append((i, j, 2 * v))
    if not got_hdr:
        raise ValueError(f"Missing header in {qs_xz_path}")
    if entries != expected_entries:
        raise ValueError(f"Expected {expected_entries} entries in {qs_xz_path}, got {entries}")
    x = read_and_validate_sol_vector(sol_path, n)
    acc = offset
    for i, c in lin.items():
        if x[i]:
            acc += c
    for i, j, q in quad:
        if x[i] and x[j]:
            acc += q
    return acc


def verify_gph_sol(gph_path: str, sol_path: str) -> int:
    n = 0
    edges: list[tuple[int, int]] = []
    with open(gph_path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("c"):
                continue
            toks = s.split()
            if toks[0] == "p":
                n = int(toks[2])
            elif toks[0] == "e":
                edges.append((int(toks[1]) - 1, int(toks[2]) - 1))
    if n <= 0:
        raise ValueError(f"Missing/invalid problem line in {gph_path}")
    x = read_and_validate_sol_vector(sol_path, n)
    for u, v in edges:
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"Out-of-range edge ({u + 1}, {v + 1}) in {gph_path}")
        if x[u] == 1 and x[v] == 1:
            raise ValueError(f"Independent-set edge conflict ({u + 1}, {v + 1}) in {sol_path}")
    return sum(x)


def eval_h5_native_exact(h5_file, instance_id: int, x_bits: list[int]) -> Fraction:
    """Evaluate a native QUBOLib archive.h5 model on boolean witness `x_bits` in exact Fraction arithmetic.

    Matches `run_qubolib_dp_worker.jl:read_native_tuple` + `eval_native_exact`:
      - For `domain == "bool"`: uses `x_i in {0, 1}`, self-loops `(u == v)` add to linear term.
      - For `domain == "spin"`: maps `s_i = 2 * x_i - 1 in {-1, +1}`, self-loops `(u == v)` add to offset (`s_i^2 == 1`).
      - Returns `Fraction(scale) * (Fraction(offset) + sum_i L_i * z_i + sum_{u < v} Q_{uv} * z_u * z_v)`.
    """
    fg = h5_file[f"instances/{instance_id}/model/form"]
    n = int(fg["dimension"][()])
    if len(x_bits) != n:
        raise ValueError(f"HDF5 instance {instance_id}: witness length {len(x_bits)} != dimension {n}")
    raw_dom = fg["domain"][()]
    domain = raw_dom.decode("utf-8") if isinstance(raw_dom, (bytes, bytearray)) else str(raw_dom)
    if domain not in ("bool", "spin"):
        raise ValueError(f"HDF5 instance {instance_id}: unsupported domain {domain!r}")
    scale_raw = float(fg["scale"][()])
    offset_raw = float(fg["offset"][()])
    if not (math.isfinite(scale_raw) and math.isfinite(offset_raw)):
        raise ValueError(f"HDF5 instance {instance_id}: non-finite scale/offset")
    scale = Fraction(scale_raw)
    acc = Fraction(offset_raw)

    z = [2 * b - 1 for b in x_bits] if domain == "spin" else list(x_bits)

    li = fg["linear/i"][:]
    lv = fg["linear/v"][:]
    if len(li) != len(lv):
        raise ValueError(f"HDF5 instance {instance_id}: linear/i length {len(li)} != linear/v length {len(lv)}")
    for idx_1, val in zip(li, lv):
        idx = int(idx_1) - 1
        if not (0 <= idx < n):
            raise ValueError(f"HDF5 instance {instance_id}: out-of-range linear index {int(idx_1)} (n={n})")
        val_f = float(val)
        if not math.isfinite(val_f):
            raise ValueError(f"HDF5 instance {instance_id}: non-finite linear value at {int(idx_1)}")
        zv = z[idx]
        if zv:
            acc += Fraction(val_f) * zv

    qi = fg["quadratic/i"][:]
    qj = fg["quadratic/j"][:]
    qv = fg["quadratic/v"][:]
    if not (len(qi) == len(qj) == len(qv)):
        raise ValueError(
            f"HDF5 instance {instance_id}: quadratic array lengths mismatch ({len(qi)}, {len(qj)}, {len(qv)})"
        )
    for u_1, v_1, val in zip(qi, qj, qv):
        u = int(u_1) - 1
        v = int(v_1) - 1
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError(
                f"HDF5 instance {instance_id}: out-of-range quadratic indices ({int(u_1)}, {int(v_1)}) (n={n})"
            )
        val_f = float(val)
        if not math.isfinite(val_f):
            raise ValueError(f"HDF5 instance {instance_id}: non-finite quadratic value at ({int(u_1)}, {int(v_1)})")
        if u == v:
            if domain == "spin":
                acc += Fraction(val_f)
            elif z[u]:
                acc += Fraction(val_f)
        else:
            prod = z[u] * z[v]
            if prod:
                acc += Fraction(val_f) * prod

    return scale * acc


def resolve_qs_path(qs_root: str, rel_qs: str) -> str:
    p = os.path.join(qs_root, rel_qs)
    if os.path.isfile(p):
        return p
    # Live ZIB-AOPT/QOBLIB main (55384509a6) uses scientific lambda tokens; support both directions.
    repl = [
        ("_l0.000001.qs.xz", "_l1e-6.qs.xz"),
        ("_l0.00001.qs.xz", "_l1e-5.qs.xz"),
        ("_l0.00005.qs.xz", "_l5e-5.qs.xz"),
        ("_l0.0001.qs.xz", "_l1e-4.qs.xz"),
        ("_l0.0005.qs.xz", "_l5e-4.qs.xz"),
        ("_l0.001.qs.xz", "_l1e-3.qs.xz"),
        ("_l0.01.qs.xz", "_l1e-2.qs.xz"),
    ]
    for a, b in repl:
        if rel_qs.endswith(a):
            p2 = os.path.join(qs_root, rel_qs[: -len(a)] + b)
            if os.path.isfile(p2):
                return p2
        elif rel_qs.endswith(b):
            p2 = os.path.join(qs_root, rel_qs[: -len(b)] + a)
            if os.path.isfile(p2):
                return p2
    raise FileNotFoundError(f"Could not locate {rel_qs} under {qs_root}")


def verify_repository_witnesses(repo_root: str, *, qoblib_dir: str | None = None, h5_path: str | None = None) -> dict:
    wdir = os.path.join(repo_root, "witnesses")
    report: dict = {"scopes_verified": ["archive_integrity"]}

    # 1. QOBLIB manifest + raw file / archive-integrity check
    with open(os.path.join(wdir, "qoblib/qoblib_witness_manifest.json"), encoding="utf-8") as f:
        qob_manifest = json.load(f)
    p_all = qob_manifest["portfolio_a010"] + qob_manifest["portfolio_a050"]
    mis_all = qob_manifest["independentset_exact"]
    for family, count in (("portfolio_a010", 64), ("portfolio_a050", 64), ("independentset_exact", 30)):
        if len(qob_manifest[family]) != count:
            raise ValueError(f"Expected {count} QOBLIB {family} entries, got {len(qob_manifest[family])}")
    for key in ("instance", "sol_rel"):
        if len({r[key] for r in p_all + mis_all}) != len(p_all) + len(mis_all):
            raise ValueError(f"Duplicate QOBLIB {key} in witness manifest")

    if qoblib_dir:
        qs_root = os.path.join(qoblib_dir, "06-portfolio/models/unconstrained_quadratic_optimization/qs_files")
        for r in p_all:
            sol_p = os.path.join(wdir, "qoblib", r["sol_rel"])
            qs_p = resolve_qs_path(qs_root, r["rel_qs"])
            val = verify_qs_sol(qs_p, sol_p)
            if val != r["best_obj"]:
                raise ValueError(f"Portfolio primal mismatch on {r['instance']}: {val} != {r['best_obj']}")
        gph_root = os.path.join(qoblib_dir, "07-independentset/instances")
        for r in mis_all:
            sol_p = os.path.join(wdir, "qoblib", r["sol_rel"])
            gph_p = os.path.join(gph_root, f"{r['instance']}.gph")
            sz = verify_gph_sol(gph_p, sol_p)
            if sz != r["best_obj"]:
                raise ValueError(f"MIS primal mismatch on {r['instance']}: {sz} != {r['best_obj']}")
        report["scopes_verified"].append("qoblib_primal_evaluation")
        print(
            f"PASS [primal evaluation] QOBLIB raw models: {len(p_all)}/128 06-portfolio (.qs.xz) + "
            f"{len(mis_all)} 07-independentset (.gph) exact integer primal objectives matched"
        )
    else:
        for r in p_all + mis_all:
            sol_p = os.path.join(wdir, "qoblib", r["sol_rel"])
            if not os.path.isfile(sol_p):
                raise FileNotFoundError(f"Missing QOBLIB witness file: {sol_p}")
            read_and_validate_sol_vector(sol_p, int(r["n_vars"]))
        print(
            f"PASS [archive integrity only] QOBLIB witness files: {len(p_all)} portfolio + {len(mis_all)} MIS "
            "valid sequential binary .sol files (pass --qoblib-dir to evaluate primal objectives against raw models)"
        )

    h5_handle = None
    if h5_path:
        try:
            import h5py  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "--h5-path requires h5py (install with `pip install '.[h5]'` or `uv run --with h5py`)"
            ) from exc
        h5_handle = h5py.File(h5_path, "r")
        report["scopes_verified"].append("qubolib_h5_primal_evaluation")

    try:
        # 2. QPLIB open 11 check (strict sequential binary alphabet + optional exact HDF5 primal evaluation)
        with open(os.path.join(wdir, "qplib_open11/qplib_open11_manifest.json"), encoding="utf-8") as f:
            q11 = json.load(f)
        if len(q11) != 11:
            raise ValueError(f"Expected 11 QPLIB open11 entries, got {len(q11)}")
        if len({int(r["instance_id"]) for r in q11}) != 11 or len({r["sol_file"] for r in q11}) != 11:
            raise ValueError("Duplicate QPLIB open11 instance or solution file")
        for r in q11:
            if r.get("double_pass_verified") is not True:
                raise ValueError(f"QPLIB entry {r.get('name')} missing double_pass_verified=True")
            sol_p = os.path.join(wdir, "qplib_open11", r["sol_file"])
            x_vec = read_and_validate_sol_vector(sol_p, int(r["n"]))
            expected = parse_exact_rational(r.get("exact_opt_str"))
            if expected is None or float(expected) != r["exact_opt"]:
                raise ValueError(f"QPLIB {r['name']}: invalid or inconsistent exact_opt_str={r.get('exact_opt_str')!r}")
            if h5_handle is not None:
                v_exact = eval_h5_native_exact(h5_handle, int(r["instance_id"]), x_vec)
                if v_exact != expected:
                    raise ValueError(f"QPLIB {r['name']} HDF5 primal mismatch: {v_exact} != {expected}")
        if h5_handle is not None:
            print(
                "PASS [archive integrity + HDF5 primal evaluation] QPLIB open11: "
                "11/11 sequential binary .sol files matched exact Rational native objectives in archive.h5 "
                "(optimality relies on archived double-pass metadata, not re-proved here)"
            )
        else:
            print(
                "PASS [archive integrity only] QPLIB open11: 11/11 valid sequential binary .sol files "
                "(pass --h5-path to re-evaluate native objectives; optimality is not re-proved by this script)"
            )

        # 3. QUBOLib 1,610 solver-reported optimal witnesses check (v0.2.3 fixed-cutoff + 6 OpenMP QPLIB)
        q11_by_id = {int(r["instance_id"]): r for r in q11}
        seen_ids: set[int] = set()
        tier_counts = Counter()
        arxiv_tiers = Counter()
        by_collection = Counter()
        beyond_zero = 0
        improvements: dict[int, dict] = {}
        archive = os.path.join(wdir, "qubolib/qubolib_1610_new_proofs.jsonl.gz")
        with gzip.open(archive, "rt", encoding="utf-8") as gz:
            for lineno, line in enumerate(gz, start=1):
                r = json.loads(line)
                iid = int(r["instance_id"])
                if iid in seen_ids:
                    raise ValueError(f"Duplicate QUBOLib instance_id {iid} at line {lineno}")
                seen_ids.add(iid)
                x_vec = validate_bitstring(r.get("x_orig"), int(r["n"]), f"QUBOLib id={iid} line={lineno}")
                tier = classify_certification_tier(r.get("status"), r.get("exact_int"), r.get("residual_exact"))
                if r.get("certification_tier") != tier:
                    raise ValueError(f"QUBOLib id={iid}: certification_tier={r.get('certification_tier')!r} != {tier!r}")
                expected_fr = parse_exact_rational(r.get("obj_verified_str"))
                if expected_fr is None or r["obj_verified"] != float(expected_fr):
                    raise ValueError(f"QUBOLib id={iid}: malformed or inconsistent obj_verified_str")
                if h5_handle is not None:
                    v_exact = eval_h5_native_exact(h5_handle, iid, x_vec)
                    if v_exact != expected_fr:
                        raise ValueError(
                            f"QUBOLib exact primal mismatch on id={iid} ({r.get('name')}): {v_exact} != {expected_fr}"
                        )
                improved = is_strict_improvement(r["sense"], float(expected_fr), r["qubolib_prev_best"])
                if r.get("strict_incumbent_improvement") is not improved:
                    raise ValueError(f"QUBOLib id={iid}: inconsistent strict_incumbent_improvement")
                q = q11_by_id.pop(iid, None)
                if q is not None:
                    previous = r["qubolib_prev_best"]
                    if (q["sense"] != r["sense"] or r["sense"] != "max"
                            or parse_exact_rational(q["exact_opt_str"]) != expected_fr
                            or previous is None or q["qubolib_prev_best"] != previous
                            or q["strict_improvement"] is not (q["exact_opt"] > previous + 1e-6)
                            or q["improvement_delta"] != round(q["exact_opt"] - previous, 6)):
                        raise ValueError(f"QPLIB id={iid}: inconsistent improvement metadata")
                if improved:
                    improvements[iid] = improvement_row(r)

                key = "binary64_ve_exact_residual" if tier == "binary64_ve_solver_status" else tier
                tier_counts[key] += 1
                if r["collection"].startswith("arXiv"):
                    arxiv_tiers[key] += 1
                by_collection[r["collection"]] += 1
                beyond_zero += r["beyond_zero_residual"]
        if q11_by_id:
            raise ValueError(f"Missing QPLIB instances in QUBOLib archive: {sorted(q11_by_id)}")
        cnt = len(seen_ids)
        if cnt != 1610:
            raise ValueError(f"Expected 1610 QUBOLib witness records, got {cnt}")

        # 4. Every strict improvement must appear once, with the values computed from that witness.
        if len(improvements) != 220:
            raise ValueError(f"Expected 220 strict improvements, got {len(improvements)}")
        imp_csv = os.path.join(wdir, "qubolib/qubolib_220_incumbent_improvements.csv")
        with open(imp_csv, newline="", encoding="utf-8") as f:
            rdr = csv.DictReader(f)
            if rdr.fieldnames != list(next(iter(improvements.values()))):
                raise ValueError("Unexpected incumbent improvement CSV schema")
            seen_imp_ids: set[int] = set()
            for row in rdr:
                iid = int(row["instance_id"])
                if iid in seen_imp_ids or iid not in improvements:
                    raise ValueError(f"Duplicate or unexpected incumbent improvement id={iid}")
                seen_imp_ids.add(iid)
                for field, value in improvements[iid].items():
                    if row[field] != str(value):
                        raise ValueError(f"CSV {field} mismatch on id={iid}: {row[field]!r} != {value!r}")
        if seen_imp_ids != improvements.keys():
            raise ValueError(f"Missing incumbent improvement IDs: {sorted(improvements.keys() - seen_imp_ids)}")

        with open(os.path.join(wdir, "qubolib/qubolib_witness_summary.json"), encoding="utf-8") as f:
            qsum = json.load(f)
        non_arxiv = tier_counts - arxiv_tiers
        imp_exact_cnt = sum(row["exact_int_cert"] for row in improvements.values())
        imp_families = Counter(f"{row['collection']}:{row['family']}" for row in improvements.values())
        expected_summary = {
            "total_new_solver_optimal_statuses": cnt,
            "solver_optimal_statuses_non_arxiv": sum(non_arxiv.values()),
            "exact_integer_proofs_total": tier_counts["exact_integer_proof"],
            "exact_integer_proofs_non_arxiv": non_arxiv["exact_integer_proof"],
            "exact_integer_proofs_arxiv": arxiv_tiers["exact_integer_proof"],
            "binary64_ve_statuses_non_arxiv": non_arxiv["binary64_ve_exact_residual"] + non_arxiv["binary64_ve_rounded_residual"],
            "binary64_ve_exact_residual_non_arxiv": non_arxiv["binary64_ve_exact_residual"],
            "binary64_ve_rounded_residual_non_arxiv": non_arxiv["binary64_ve_rounded_residual"],
            "rounded_empty_residual_statuses_non_arxiv": non_arxiv["rounded_empty_residual"],
            "continuous_weight_statuses_non_arxiv": sum(non_arxiv.values()) - non_arxiv["exact_integer_proof"],
            "statuses_beyond_zero_residual": beyond_zero,
            "total_strict_incumbent_improvements": len(improvements),
            "exact_integer_incumbent_improvements": imp_exact_cnt,
            "continuous_weight_incumbent_improvements": len(improvements) - imp_exact_cnt,
            "by_collection": dict(by_collection),
            "improvements_by_collection_family": dict(imp_families),
            "proofs_gz_bytes": os.path.getsize(archive),
        }
        for k, exp_v in expected_summary.items():
            if qsum.get(k) != exp_v:
                raise ValueError(f"qubolib_witness_summary.json mismatch on {k!r}: {qsum.get(k)!r} != {exp_v!r}")

        tier_str = (
            f"{tier_counts['exact_integer_proof']} exact-integer proofs, "
            f"{tier_counts['binary64_ve_exact_residual'] + tier_counts['binary64_ve_rounded_residual']} "
            f"binary64 VE solver statuses ({tier_counts['binary64_ve_exact_residual']} exact residual, "
            f"{tier_counts['binary64_ve_rounded_residual']} rounded residual), "
            f"{tier_counts['rounded_empty_residual']} rounded empty-residual statuses"
        )
        if h5_handle is not None:
            print(
                f"PASS [archive integrity + HDF5 primal evaluation] QUBOLib witness archive: "
                f"{cnt}/1610 binary witnesses matched native archive.h5 objectives "
                f"({tier_str}; optimality proofs are NOT re-verified by this script); "
                f"220 incumbent improvement rows checked"
            )
        else:
            print(
                f"PASS [archive integrity only] QUBOLib witness archive: {cnt}/1610 valid binary witness strings "
                f"({tier_str}; pass --h5-path to re-evaluate native objectives; optimality proofs are NOT re-verified here); "
                f"220 incumbent improvement rows checked"
            )
        report["qoblib_portfolio"] = len(p_all)
        report["qoblib_mis"] = len(mis_all)
        report["qplib_open11"] = len(q11)
        report["qubolib_witnesses"] = cnt
        report["qubolib_tiers"] = tier_counts
        report["qubolib_improvements"] = len(improvements)
        return report
    finally:
        if h5_handle is not None:
            h5_handle.close()


def main():
    ap = argparse.ArgumentParser(
        description="Verify archive integrity and (optionally) exact primal objectives for all retained witnesses."
    )
    ap.add_argument("--repo-root", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
    ap.add_argument("--qoblib-dir", default=os.environ.get("QOBLIB_DIR"), help="Path to local QOBLIB checkout for raw .qs.xz / .gph primal checks")
    ap.add_argument("--h5-path", default=os.environ.get("QUBOLIB_H5_PATH"), help="Path to QUBOLib archive.h5 for exact native QPLIB/QUBOLib primal evaluation (requires h5py)")
    args = ap.parse_args()
    verify_repository_witnesses(args.repo_root, qoblib_dir=args.qoblib_dir, h5_path=args.h5_path)


if __name__ == "__main__":
    main()
