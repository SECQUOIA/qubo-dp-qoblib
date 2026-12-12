#!/usr/bin/env python3
"""
Builds and verifies QPLIB (11 open sporttournament30..50) and QUBOLib
(1,619 solver-reported optimal statuses + 219 verified strict incumbent improvements)
witness packages from the completed sweep (JSONL directory or .jsonl.gz archive)
and OpenMP double-pass outputs.
"""
import argparse
import csv
import glob
import gzip
import json
import os
from pathlib import Path
import sqlite3
from collections import Counter

REPO_ROOT = Path(__file__).resolve().parents[2]


def is_opt(m: dict) -> bool:
    return bool(m and str(m.get("status", "")).startswith("OPTIMAL"))


def classify_certification_tier(status: str, exact_int: bool, residual_exact: bool) -> str:
    """Distinguish exact-integer proofs from binary64 VE and rounded empty-residual statuses."""
    if exact_int and residual_exact:
        return "exact_integer_proof"
    if status == "OPTIMAL_PREPROCESSED" and not residual_exact:
        return "rounded_empty_residual"
    if not residual_exact:
        return "binary64_ve_rounded_residual"
    return "binary64_ve_solver_status"


def load_sweep_records(sweep_input: str) -> dict[int, dict]:
    """Load deduplicated sweep records from a .jsonl.gz file, a single .jsonl file, or a directory."""
    p = Path(sweep_input)
    recs: dict[int, dict] = {}
    if p.is_file():
        files = [p]
    elif p.is_dir():
        gz_files = sorted(p.glob("*.jsonl.gz"))
        jl_files = sorted(p.glob("*.jsonl"))
        files = jl_files if jl_files else gz_files
    else:
        raise FileNotFoundError(f"Sweep input path not found: {sweep_input}")

    for fp in files:
        opener = gzip.open if fp.name.endswith(".gz") else open
        with opener(fp, "rt", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                r = json.loads(s)
                if "instance_id" in r and "raw" in r:
                    recs[int(r["instance_id"])] = r
    return recs


def load_metadata(index_db: str, cohort_tsv: str | None = None, census_tsv: str | None = None):
    fam_map: dict[int, tuple[str, str, str, int, int]] = {}
    meta_tsv = census_tsv if (census_tsv and os.path.isfile(census_tsv)) else cohort_tsv
    if meta_tsv and os.path.isfile(meta_tsv):
        with open(meta_tsv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                iid = int(row["instance_id"])
                fam_map[iid] = (
                    row.get("collection", ""),
                    row.get("family", row.get("subcollection", "")),
                    row.get("name", ""),
                    int(row["n_orig"]),
                    int(row.get("m_orig", 0)),
                )

    con = sqlite3.connect(index_db)
    try:
        inst_meta = {}
        for iid, col, nm, dim, sense, dom in con.execute(
            "SELECT instance, collection, name, dimension, sense, domain FROM instances"
        ):
            inst_meta[iid] = {
                "collection": col,
                "name": nm,
                "n": dim,
                "sense": sense,
                "domain": dom,
            }
        sol_info = {
            iid: {"proven_opt": False, "opt_val": None, "best_val": None}
            for iid in inst_meta
        }
        for iid, val, opt in con.execute("SELECT instance, value, optimal FROM Solutions WHERE value IS NOT NULL"):
            if iid not in inst_meta:
                continue
            si = sol_info[iid]
            sense = inst_meta[iid]["sense"]
            if opt == 1:
                si["proven_opt"] = True
                si["opt_val"] = float(val)
            if si["best_val"] is None:
                si["best_val"] = float(val)
            elif (sense == "min" and float(val) < si["best_val"]) or (
                sense == "max" and float(val) > si["best_val"]
            ):
                si["best_val"] = float(val)
        for iid, qval, popt in con.execute(
            "SELECT instance, qubo_value, proven_optimal FROM SolutionRecords WHERE qubo_value IS NOT NULL"
        ):
            if iid not in inst_meta:
                continue
            si = sol_info[iid]
            sense = inst_meta[iid]["sense"]
            if popt == 1:
                si["proven_opt"] = True
                if si["opt_val"] is None:
                    si["opt_val"] = float(qval)
            if si["best_val"] is None:
                si["best_val"] = float(qval)
            elif (sense == "min" and float(qval) < si["best_val"]) or (
                sense == "max" and float(qval) > si["best_val"]
            ):
                si["best_val"] = float(qval)
    finally:
        con.close()
    return fam_map, inst_meta, sol_info


def build_packages(
    *,
    sweep_input: str,
    qplib11_path: str,
    index_db: str,
    out_root: str,
    cohort_tsv: str | None = None,
    census_tsv: str | None = None,
) -> dict:
    fam_map, inst_meta, sol_info = load_metadata(index_db, cohort_tsv=cohort_tsv, census_tsv=census_tsv)

    # 1. QPLIB open 11 double-pass witnesses
    qplib11_dir = os.path.join(out_root, "qplib_open11")
    os.makedirs(qplib11_dir, exist_ok=True)
    qplib11 = {}
    qplib11_manifest = []
    with open(qplib11_path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            r = json.loads(s)
            if r.get("double_pass_verified") is not True:
                raise ValueError(f"QPLIB open11 record {r.get('name')} not double_pass_verified")
            x = r["x_orig"]
            if len(x) != r["n"] or not set(x).issubset({"0", "1"}):
                raise ValueError(f"Invalid bitstring in QPLIB open11 record {r.get('name')}")
            iid = int(r["instance_id"])
            qplib11[iid] = r
            stem = r["name"].replace(".qplib", "")
            sol_path = os.path.join(qplib11_dir, f"{stem}_solution.sol")
            with open(sol_path, "w", encoding="utf-8") as sf:
                sf.write(f"# {r['name']} ({r['alias']})\n")
                sf.write(f"# Double-pass verified exact optimum = {r['exact_opt']}\n")
                for i, ch in enumerate(x):
                    sf.write(f"x#{i + 1} {ch}\n")
            qplib11_manifest.append({
                "instance_id": iid,
                "name": r["name"],
                "alias": r["alias"],
                "n": r["n"],
                "m": r["m"],
                "sense": "max",
                "exact_opt": r["exact_opt"],
                "exact_opt_str": r["exact_opt_str"],
                "qubolib_prev_best": r["qubolib_best"],
                "strict_improvement": (r["exact_opt"] > r["qubolib_best"] + 1e-6),
                "improvement_delta": round(r["exact_opt"] - r["qubolib_best"], 6),
                "fw_pass1": r["fw1"],
                "fw_pass2": r["fw2"],
                "threads": r["threads"],
                "total_s": r["total_s"],
                "double_pass_verified": True,
                "sol_file": f"{stem}_solution.sol",
            })
    qplib11_manifest.sort(key=lambda x: x["n"])
    if len(qplib11_manifest) != 11:
        raise ValueError(f"Expected 11 QPLIB open11 records, got {len(qplib11_manifest)}")
    with open(os.path.join(qplib11_dir, "qplib_open11_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(qplib11_manifest, f, indent=2)
    print(f"QPLIB open11: 11/11 exported, improvements={sum(r['strict_improvement'] for r in qplib11_manifest)}")

    # 2. Load all 3,975 sweep records
    recs = load_sweep_records(sweep_input)
    if len(recs) != 3975:
        raise ValueError(f"Expected 3975 sweep recs, got {len(recs)}")

    qubo_dir = os.path.join(out_root, "qubolib")
    os.makedirs(qubo_dir, exist_ok=True)

    new_proofs = []
    improvements = []
    col_counts: Counter = Counter()
    imp_fam_counts: Counter = Counter()

    for iid, r in sorted(recs.items()):
        si = sol_info[iid]
        im = inst_meta[iid]
        col = im["collection"]
        name = im["name"]
        sense = r["sense"]
        fam = fam_map[iid][1] if iid in fam_map else ""

        rr, rs, rw = r["raw"], r["strong"], r["weak"]
        ro, so, wo = is_opt(rr), is_opt(rs), is_opt(rw)
        in_q11 = iid in qplib11

        if not (ro or so or wo or in_q11):
            continue

        if in_q11 and not (ro or so or wo):
            q = qplib11[iid]
            chosen = {
                "mode": "openmp_double_pass_thin_level",
                "status": "OPTIMAL_THIN_LEVEL_OPENMP",
                "exact_int": True,
                "residual_exact": True,
                "obj_verified": float(q["exact_opt"]),
                "obj_verified_str": q["exact_opt_str"],
                "prep_s": 0.0,
                "dp_s": float(q["total_s"]),
                "x_orig": q["x_orig"],
            }
        else:
            candidates = []
            for mname, md in (("raw", rr), ("weak", rw), ("strong", rs)):
                if not is_opt(md):
                    continue
                is_zero = md["status"] == "OPTIMAL_PREPROCESSED"
                is_ex_int = bool(md.get("exact_int")) or is_zero
                is_res_ex = (mname == "raw") or bool(md.get("residual_exact", True))
                prio = (
                    1 if (is_ex_int and is_res_ex) else 0,
                    1 if is_res_ex else 0,
                    1 if mname == "raw" else (0.5 if mname == "weak" else 0.2),
                )
                candidates.append((prio, mname, md, is_ex_int and is_res_ex))
            candidates.sort(key=lambda t: t[0], reverse=True)
            _, mname, md, strict_ex = candidates[0]
            x_orig = md.get("x_orig")
            if x_orig is None or len(x_orig) != r["n_orig"]:
                raise ValueError(f"Missing/invalid x_orig on {iid} ({mname})")
            chosen = {
                "mode": mname,
                "status": md["status"],
                "exact_int": bool(strict_ex),
                "residual_exact": bool((mname == "raw") or md.get("residual_exact", True)),
                "obj_verified": float(md["obj_verified"]),
                "obj_verified_str": str(md.get("obj_verified_str", md["obj_verified"])),
                "prep_s": float(md.get("prep_s", 0.0)),
                "dp_s": float(md.get("dp_s", 0.0)),
                "x_orig": x_orig,
            }
            if in_q11 and abs(chosen["obj_verified"] - float(qplib11[iid]["exact_opt"])) >= 1e-6:
                raise ValueError(f"QPLIB open11 mismatch on {iid}")

        cert_tier = classify_certification_tier(chosen["status"], chosen["exact_int"], chosen["residual_exact"])

        cat_best = si["best_val"]
        is_imp = False
        if cat_best is not None:
            eps = 1e-5 * max(1.0, abs(cat_best))
            is_imp = (
                (chosen["obj_verified"] < cat_best - eps)
                if sense == "min"
                else (chosen["obj_verified"] > cat_best + eps)
            )

        if is_imp:
            if si["proven_opt"]:
                raise ValueError(f"Conflict with proven_opt on {iid}!")
            improvements.append({
                "instance_id": iid,
                "collection": col,
                "family": fam,
                "name": name,
                "n": r["n_orig"],
                "sense": sense,
                "qubolib_prev_best": cat_best,
                "verified_obj": chosen["obj_verified"],
                "verified_obj_str": chosen["obj_verified_str"],
                "mode": chosen["mode"],
                "status": chosen["status"],
                "exact_int_cert": (cert_tier == "exact_integer_proof"),
                "certification_tier": cert_tier,
            })
            imp_fam_counts[(col, fam)] += 1

        if not si["proven_opt"]:
            beyond_zero = (rs["status"] != "OPTIMAL_PREPROCESSED") and (rw["status"] != "OPTIMAL_PREPROCESSED")
            rec_out = {
                "instance_id": iid,
                "collection": col,
                "family": fam,
                "name": name,
                "n": r["n_orig"],
                "m": r["m_orig"],
                "sense": sense,
                "domain": r["domain"],
                "qubolib_prev_best": cat_best,
                "strict_incumbent_improvement": is_imp,
                "beyond_zero_residual": beyond_zero,
                "certification_tier": cert_tier,
                **chosen,
            }
            new_proofs.append(rec_out)
            col_counts[col] += 1

    proofs_gz = os.path.join(qubo_dir, "qubolib_1619_new_proofs.jsonl.gz")
    with open(proofs_gz, "wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=9, mtime=0) as gz:
            for rec in new_proofs:
                gz.write((json.dumps(rec) + "\n").encode("utf-8"))

    imp_csv = os.path.join(qubo_dir, "qubolib_219_incumbent_improvements.csv")
    with open(imp_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(improvements[0].keys()))
        w.writeheader()
        w.writerows(improvements)

    non_arxiv = [r for r in new_proofs if not r["collection"].startswith("arXiv")]
    arxiv = [r for r in new_proofs if r["collection"].startswith("arXiv")]
    exact_int_non_arxiv = sum(1 for r in non_arxiv if r["certification_tier"] == "exact_integer_proof")
    exact_int_arxiv = sum(1 for r in arxiv if r["certification_tier"] == "exact_integer_proof")
    bin64_exact_res = sum(1 for r in non_arxiv if r["certification_tier"] == "binary64_ve_solver_status")
    bin64_rounded_res = sum(1 for r in non_arxiv if r["certification_tier"] == "binary64_ve_rounded_residual")
    rounded_empty = sum(1 for r in non_arxiv if r["certification_tier"] == "rounded_empty_residual")
    bin64_ve_total = bin64_exact_res + bin64_rounded_res
    cont_total = bin64_ve_total + rounded_empty

    summary = {
        "total_new_solver_optimal_statuses": len(new_proofs),
        "solver_optimal_statuses_non_arxiv": len(non_arxiv),
        "exact_integer_proofs_total": exact_int_non_arxiv + exact_int_arxiv,
        "exact_integer_proofs_non_arxiv": exact_int_non_arxiv,
        "exact_integer_proofs_arxiv": exact_int_arxiv,
        "continuous_weight_statuses_non_arxiv": cont_total,
        "binary64_ve_statuses_non_arxiv": bin64_ve_total,
        "binary64_ve_exact_residual_non_arxiv": bin64_exact_res,
        "binary64_ve_rounded_residual_non_arxiv": bin64_rounded_res,
        "rounded_empty_residual_statuses_non_arxiv": rounded_empty,
        "statuses_beyond_zero_residual": sum(1 for r in new_proofs if r["beyond_zero_residual"]),
        "total_strict_incumbent_improvements": len(improvements),
        "exact_integer_incumbent_improvements": sum(1 for r in improvements if r["exact_int_cert"]),
        "continuous_weight_incumbent_improvements": sum(1 for r in improvements if not r["exact_int_cert"]),
        "by_collection": dict(col_counts),
        "improvements_by_collection_family": {f"{k[0]}:{k[1]}": v for k, v in sorted(imp_fam_counts.items())},
        "proofs_gz_bytes": os.path.getsize(proofs_gz),
    }
    with open(os.path.join(qubo_dir, "qubolib_witness_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    if len(new_proofs) != 1619:
        raise ValueError(f"Expected 1619, got {len(new_proofs)}")
    if len(improvements) != 219:
        raise ValueError(f"Expected 219, got {len(improvements)}")
    print("QUBOLib SUMMARY:", json.dumps(summary, indent=2))
    print(
        "EXACT COUNT CHECK PASSED: 1619 solver-reported optimal statuses "
        f"({exact_int_non_arxiv + exact_int_arxiv} exact-integer proofs, "
        f"{bin64_ve_total} binary64 VE, {rounded_empty} rounded empty-residual), "
        "219 verified strict incumbent improvements."
    )
    return summary


def main():
    ap = argparse.ArgumentParser(description="Build QPLIB and QUBOLib witness archives with honest tier labels.")
    ap.add_argument(
        "--sweep-input",
        default=os.environ.get("QUBOLIB_SWEEP_INPUT", str(REPO_ROOT / "results" / "qubolib_dp_sweep_raw.jsonl.gz")),
        help="Path to raw sweep .jsonl.gz archive or directory of shard *.jsonl files",
    )
    ap.add_argument(
        "--qplib11",
        default=os.environ.get("QPLIB11_JSONL", str(REPO_ROOT / "results" / "qplib_open11_exact_openmp.jsonl")),
        help="Path to qplib_open11_exact_openmp.jsonl",
    )
    ap.add_argument(
        "--index-db",
        default=os.environ.get("QUBOLIB_INDEX_DB"),
        required=not bool(os.environ.get("QUBOLIB_INDEX_DB")),
        help="Path to QUBOLib index.db (or set QUBOLIB_INDEX_DB)",
    )
    ap.add_argument(
        "--cohort-tsv",
        default=os.environ.get("QUBOLIB_COHORT_TSV", str(REPO_ROOT / "results" / "qubolib_dp_sweep_cohort_ids.tsv")),
        help="Path to cohort TSV mapping instance_id -> collection/family",
    )
    ap.add_argument(
        "--census-tsv",
        default=os.environ.get("QUBOLIB_CENSUS_TSV"),
        help="Optional census_all_9294.tsv path (overrides --cohort-tsv if provided)",
    )
    ap.add_argument(
        "--out-root",
        default=str(REPO_ROOT / "witnesses"),
        help="Output witness root directory (default: witnesses/)",
    )
    args = ap.parse_args()
    build_packages(
        sweep_input=args.sweep_input,
        qplib11_path=args.qplib11,
        index_db=args.index_db,
        out_root=args.out_root,
        cohort_tsv=args.cohort_tsv,
        census_tsv=args.census_tsv,
    )


if __name__ == "__main__":
    main()
