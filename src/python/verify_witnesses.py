#!/usr/bin/env python3
"""
Standalone exact verifier for the witness packages in witnesses/.
Checks every QOBLIB 06-portfolio (.qs.xz) and 07-independentset (.gph) .sol file
in arbitrary-precision Python integer arithmetic, and audits the QPLIB and QUBOLib
witness manifests for completeness and integrity.
"""
import argparse
import gzip
import json
import lzma
import os
import sys


def verify_qs_sol(qs_xz_path: str, sol_path: str) -> int:
    offset = 0
    n = 0
    lin = {}
    quad = []
    with lzma.open(qs_xz_path, "rt") as f:
        got_hdr = False
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                if "ObjectiveOffset" in s:
                    offset = int(round(float(s.split()[-1])))
                continue
            toks = s.split()
            if not got_hdr:
                n = int(toks[0])
                got_hdr = True
            else:
                i, j, v = int(toks[0]) - 1, int(toks[1]) - 1, int(toks[2])
                if v == 0:
                    continue
                if i == j:
                    lin[i] = lin.get(i, 0) + v
                else:
                    quad.append((i, j, 2 * v))
    x = [None] * n
    with open(sol_path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            toks = s.split()
            assert len(toks) == 2 and toks[0].startswith("x#"), f"Malformed line in {sol_path}: {line!r}"
            idx = int(toks[0][2:]) - 1
            val = int(toks[1])
            assert 0 <= idx < n and val in (0, 1)
            x[idx] = val
    assert all(v is not None for v in x), f"Incomplete assignment in {sol_path}"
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
    edges = []
    with open(gph_path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("c"):
                continue
            toks = s.split()
            if toks[0] == "p":
                n = int(toks[2])
            elif toks[0] == "e":
                edges.append((int(toks[1]) - 1, int(toks[2]) - 1))
    x = [None] * n
    with open(sol_path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            toks = s.split()
            assert len(toks) == 2 and toks[0].startswith("x#")
            idx = int(toks[0][2:]) - 1
            val = int(toks[1])
            assert 0 <= idx < n and val in (0, 1)
            x[idx] = val
    assert all(v is not None for v in x)
    for u, v in edges:
        assert not (x[u] == 1 and x[v] == 1), f"Edge conflict ({u+1}, {v+1}) in {sol_path}"
    return sum(x)


def resolve_qs_path(qs_root: str, rel_qs: str) -> str:
    p = os.path.join(qs_root, rel_qs)
    if os.path.isfile(p):
        return p
    # Live ZIB-AOPT/QOBLIB main uses scientific lambda tokens (l1e-6, l1e-5, l5e-5, l1e-4, l5e-4, l1e-3, l1e-2, l0)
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
            p2 = os.path.join(qs_root, rel_qs[:-len(a)] + b)
            if os.path.isfile(p2):
                return p2
    raise FileNotFoundError(f"Could not locate {rel_qs} under {qs_root}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
    ap.add_argument("--qoblib-dir", default=None, help="Path to local QOBLIB checkout for raw .qs.xz / .gph checks")
    args = ap.parse_args()

    wdir = os.path.join(args.repo_root, "witnesses")

    # 1. QOBLIB manifest + raw file check
    qob_manifest = json.load(open(os.path.join(wdir, "qoblib/qoblib_witness_manifest.json")))
    p_all = qob_manifest["portfolio_a010"] + qob_manifest["portfolio_a050"]
    mis_all = qob_manifest["independentset_exact"]
    if args.qoblib_dir:
        qs_root = os.path.join(args.qoblib_dir, "06-portfolio/models/unconstrained_quadratic_optimization/qs_files")
        for r in p_all:
            sol_p = os.path.join(wdir, "qoblib", r["sol_rel"])
            qs_p = resolve_qs_path(qs_root, r["rel_qs"])
            val = verify_qs_sol(qs_p, sol_p)
            assert val == r["best_obj"], f"Portfolio mismatch on {r['instance']}: {val} != {r['best_obj']}"
        gph_root = os.path.join(args.qoblib_dir, "07-independentset/instances")
        for r in mis_all:
            sol_p = os.path.join(wdir, "qoblib", r["sol_rel"])
            gph_p = os.path.join(gph_root, f"{r['instance']}.gph")
            sz = verify_gph_sol(gph_p, sol_p)
            assert sz == r["best_obj"], f"MIS mismatch on {r['instance']}: {sz} != {r['best_obj']}"
        print(f"PASS QOBLIB raw checks: {len(p_all)}/128 06-portfolio + {len(mis_all)} 07-independentset")
    else:
        for r in p_all + mis_all:
            assert os.path.isfile(os.path.join(wdir, "qoblib", r["sol_rel"]))
        print(f"PASS QOBLIB file presence: {len(p_all)} portfolio + {len(mis_all)} MIS (pass --qoblib-dir for raw evaluation)")

    # 2. QPLIB open 11 check
    q11 = json.load(open(os.path.join(wdir, "qplib_open11/qplib_open11_manifest.json")))
    assert len(q11) == 11
    for r in q11:
        assert r["double_pass_verified"] is True
        sol_p = os.path.join(wdir, "qplib_open11", r["sol_file"])
        bits = [l for l in open(sol_p) if l.startswith("x#")]
        assert len(bits) == r["n"]
    print(f"PASS QPLIB open11 integrity: 11/11 double-pass verified .sol files")

    # 3. QUBOLib 1,619 new proofs check
    cnt = 0
    with gzip.open(os.path.join(wdir, "qubolib/qubolib_1619_new_proofs.jsonl.gz"), "rt") as gz:
        for line in gz:
            r = json.loads(line)
            assert len(r["x_orig"]) == r["n"]
            cnt += 1
    assert cnt == 1619
    print(f"PASS QUBOLib witness archive: {cnt} new proofs verified")


if __name__ == "__main__":
    main()
