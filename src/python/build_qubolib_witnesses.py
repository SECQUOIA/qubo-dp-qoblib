#!/usr/bin/env python3
"""
Builds and verifies clean QPLIB (11 open sporttournament30..50) and QUBOLib
(1,619 new catalogue optimality proofs + 219 strict incumbent improvements)
witness packages from the completed sweep and OpenMP double-pass outputs.
"""
import csv
import glob
import gzip
import json
import os
import sqlite3
from collections import Counter

SCRATCH = "/home/bernalde/.gemini/antigravity/brain/d0e3815c-3791-4c5f-8bb4-654ab12b2349/scratch"
SWEEP_DIR = os.path.join(SCRATCH, "qubolib_dp_sweep")
QPLIB11_PATH = os.path.join(SCRATCH, "qplib_open11_exact_openmp.jsonl")
INDEX_DB = "/home/bernalde/.julia/artifacts/db23630c10bf992c60033093eb46067fad78ccaa/index.db"
CENSUS_TSV = "/home/bernalde/repos/qubo-preprocessing-benchmarks/paper/data/followup_census_20261104/frozen_inputs/census_all_9294.tsv"
OUT_ROOT = os.path.join(SCRATCH, "witness_staging")


def is_opt(m: dict) -> bool:
    return bool(m and str(m.get("status", "")).startswith("OPTIMAL"))


def load_metadata():
    fam_map = {}
    with open(CENSUS_TSV, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            iid = int(row["instance_id"])
            fam_map[iid] = (
                row.get("collection", ""),
                row.get("family", row.get("subcollection", "")),
                row.get("name", ""),
                int(row["n_orig"]),
                int(row["m_orig"]),
            )
    con = sqlite3.connect(INDEX_DB)
    # Use sense from instances table to pick best catalogue value accurately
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
    sol_info = {}
    for iid in inst_meta:
        sol_info[iid] = {"proven_opt": False, "opt_val": None, "best_val": None}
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
        else:
            if (sense == "min" and float(val) < si["best_val"]) or (
                sense == "max" and float(val) > si["best_val"]
            ):
                si["best_val"] = float(val)
    for iid, qval, popt in con.execute("SELECT instance, qubo_value, proven_optimal FROM SolutionRecords WHERE qubo_value IS NOT NULL"):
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
        else:
            if (sense == "min" and float(qval) < si["best_val"]) or (
                sense == "max" and float(qval) > si["best_val"]
            ):
                si["best_val"] = float(qval)
    return fam_map, inst_meta, sol_info


def main():
    fam_map, inst_meta, sol_info = load_metadata()

    # 1. QPLIB open 11 double-pass witnesses
    qplib11_dir = os.path.join(OUT_ROOT, "qplib_open11")
    os.makedirs(qplib11_dir, exist_ok=True)
    qplib11 = {}
    qplib11_manifest = []
    with open(QPLIB11_PATH) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            r = json.loads(s)
            assert r["double_pass_verified"] is True
            x = r["x_orig"]
            assert len(x) == r["n"] and set(x).issubset({"0", "1"})
            iid = int(r["instance_id"])
            qplib11[iid] = r
            stem = r["name"].replace(".qplib", "")
            sol_path = os.path.join(qplib11_dir, f"{stem}_solution.sol")
            with open(sol_path, "w") as sf:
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
    assert len(qplib11_manifest) == 11
    with open(os.path.join(qplib11_dir, "qplib_open11_manifest.json"), "w") as f:
        json.dump(qplib11_manifest, f, indent=2)
    print(f"QPLIB open11: 11/11 exported, improvements={sum(r['strict_improvement'] for r in qplib11_manifest)}")

    # 2. Load all 3,975 sweep records
    from analyze_qubolib_dp_study import is_worker_error_record
    recs = {}
    for p in sorted(glob.glob(os.path.join(SWEEP_DIR, "*.jsonl"))):
        with open(p) as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                r = json.loads(s)
                if not is_worker_error_record(r):
                    recs[int(r["instance_id"])] = r
    if len(recs) != 3975:
        raise ValueError(f"Expected 3975 completed sweep records, got {len(recs)}")

    qubo_dir = os.path.join(OUT_ROOT, "qubolib")
    os.makedirs(qubo_dir, exist_ok=True)

    new_proofs = []
    improvements = []
    col_counts = Counter()
    imp_fam_counts = Counter()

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

        # Select strongest proof witness:
        #   1) OpenMP double-pass exact QPLIB proof (if not already solved in sweep, or always prefer double-pass for open11!)
        #   2) Any sweep mode with exact_int=True & residual_exact=True & OPTIMAL (prefer weak -> strong -> raw, or raw if zero rounding)
        #   3) Otherwise any OPTIMAL sweep mode (float64 VE)
        chosen = None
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
            # Prefer exact integer proof (especially raw if exact_int, else weak/strong if residual_exact & exact_int)
            candidates = []
            for mname, md in (("raw", rr), ("weak", rw), ("strong", rs)):
                if not is_opt(md):
                    continue
                is_zero = md["status"] == "OPTIMAL_PREPROCESSED"
                is_ex_int = bool(md.get("exact_int")) or is_zero
                is_res_ex = md.get("residual_exact") is True
                # Priority score: exact_int & res_exact first, then raw/weak/strong
                prio = (
                    1 if (is_ex_int and is_res_ex) else 0,
                    1 if is_res_ex else 0,
                    1 if mname == "raw" else (0.5 if mname == "weak" else 0.2),
                )
                candidates.append((prio, mname, md, is_ex_int and is_res_ex))
            candidates.sort(key=lambda t: t[0], reverse=True)
            _, mname, md, strict_ex = candidates[0]
            x_orig = md.get("x_orig")
            assert x_orig is not None and len(x_orig) == r["n_orig"], f"Missing x_orig on {iid} ({mname})"
            chosen = {
                "mode": mname,
                "status": md["status"],
                "exact_int": bool(strict_ex),
                "residual_exact": md.get("residual_exact") is True,
                "obj_verified": float(md["obj_verified"]),
                "obj_verified_str": str(md.get("obj_verified_str", md["obj_verified"])),
                "prep_s": float(md.get("prep_s", 0.0)),
                "dp_s": float(md.get("dp_s", 0.0)),
                "x_orig": x_orig,
            }
            # Also if in qplib11, assert exact match with double-pass!
            if in_q11:
                assert abs(chosen["obj_verified"] - float(qplib11[iid]["exact_opt"])) < 1e-6

        # Check strict incumbent improvement vs QUBOLib best_val
        cat_best = si["best_val"]
        is_imp = False
        if cat_best is not None:
            eps = 1e-5 * max(1.0, abs(cat_best))
            is_imp = (chosen["obj_verified"] < cat_best - eps) if sense == "min" else (chosen["obj_verified"] > cat_best + eps)

        if is_imp:
            # Verify no conflict with proven_opt
            assert not si["proven_opt"], f"Conflict with proven_opt on {iid}!"
            improvements.append({
                "instance_id": iid,
                "collection": col,
                "family": fam,
                "name": name,
                "n": r["n_orig"],
                "sense": sense,
                "qubolib_prev_best": cat_best,
                "new_proven_opt": chosen["obj_verified"],
                "new_proven_opt_str": chosen["obj_verified_str"],
                "mode": chosen["mode"],
                "status": chosen["status"],
                "exact_int_cert": chosen["exact_int"],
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
                **chosen,
            }
            new_proofs.append(rec_out)
            col_counts[col] += 1

    # Write gzipped JSONL of all 1,619 new proofs (with full verified bitstrings!)
    proofs_gz = os.path.join(qubo_dir, "qubolib_1619_new_proofs.jsonl.gz")
    with gzip.open(proofs_gz, "wt", encoding="utf-8") as gz:
        for rec in new_proofs:
            gz.write(json.dumps(rec) + "\n")

    # Write CSV of all 219 strict incumbent improvements
    imp_csv = os.path.join(qubo_dir, "qubolib_219_incumbent_improvements.csv")
    with open(imp_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(improvements[0].keys()))
        w.writeheader()
        w.writerows(improvements)

    summary = {
        "total_new_catalogue_proofs": len(new_proofs),
        "new_proofs_non_arxiv": sum(1 for r in new_proofs if not r["collection"].startswith("arXiv")),
        "new_proofs_arxiv": sum(1 for r in new_proofs if r["collection"].startswith("arXiv")),
        "new_proofs_beyond_zero_residual": sum(1 for r in new_proofs if r["beyond_zero_residual"]),
        "new_proofs_strict_exact_int_non_arxiv": sum(
            1 for r in new_proofs if (not r["collection"].startswith("arXiv")) and r["exact_int"]
        ),
        "new_proofs_float64_ve_non_arxiv": sum(
            1 for r in new_proofs if (not r["collection"].startswith("arXiv")) and (not r["exact_int"])
        ),
        "total_strict_incumbent_improvements": len(improvements),
        "by_collection": dict(col_counts),
        "improvements_by_collection_family": {f"{k[0]}:{k[1]}": v for k, v in sorted(imp_fam_counts.items())},
        "proofs_gz_bytes": os.path.getsize(proofs_gz),
    }
    with open(os.path.join(qubo_dir, "qubolib_witness_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("QUBOLib SUMMARY:", json.dumps(summary, indent=2))
    assert len(new_proofs) == 1619, f"Expected 1619, got {len(new_proofs)}"
    assert len(improvements) == 219, f"Expected 219, got {len(improvements)}"
    print("EXACT COUNT CHECK PASSED: 1619 new proofs, 219 strict incumbent improvements!")


if __name__ == "__main__":
    main()
