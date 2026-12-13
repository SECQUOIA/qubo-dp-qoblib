#!/usr/bin/env python3
"""
Safe, single-instance-locked, memory-bounded launcher for the 3,975-instance
QUBOLib + QOBLIB Raw vs. Strong vs. Weak DP sweep.
  - Exclusive fcntl.flock lock prevents duplicate launchers.
  - Validates solver binary SHA-256 and sweep hyperparameters on resume so mixed
    configurations are never silently merged (unless --force-resume is passed).
  - Preserves & deduplicates all previously completed valid JSONL records.
  - Runs 6 workers (staggered 2s startup, --heap-size-hint=800M, GC + malloc_trim).
  - Live /proc/meminfo watchdog throttles (SIGSTOP/SIGCONT) if MemAvailable < 7 GiB
    and aborts cleanly if < 3.5 GiB; cleans up all children on exit/SIGTERM.
"""
import argparse
import atexit
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter

from analyze_qubolib_dp_study import is_complete_record

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILENAME = "sweep_run_config.json"


def completed_rows(path: Path):
    """Yield validated IDs and original JSON bytes, skipping interrupted writes."""
    if not path.is_file():
        return
    with path.open("rb") as f:
        for line in f:
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if is_complete_record(row):
                yield row["instance_id"], line.rstrip()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def normalize_mem_limit_mib(raw: str | float | int | None) -> str | None:
    """Validate and canonically normalize an optional per-worker memory budget in MiB.

    Returns None for auto-detect (None, empty/whitespace, or 0); raises ValueError on
    non-numeric, negative, non-finite, or >1e9 inputs.
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        val = float(s)
    except ValueError as exc:
        raise ValueError(f"Invalid --mem-limit-mib value (expected finite number in [0, 1e9]): {raw!r}") from exc
    if not math.isfinite(val) or val < 0.0 or val > 1.0e9:
        raise ValueError(f"Invalid --mem-limit-mib value (expected finite number in [0, 1e9]): {raw!r}")
    if val == 0.0:
        return None
    if val.is_integer():
        return str(int(val))
    return f"{val:.12g}"


def build_run_config(
    *,
    dp_bin: str,
    worker_jl: str,
    prep_budget: str,
    ve_max_w: str,
    pruned_max_fw: str,
    wmb_wb: str,
    max_states: str,
    dp_tl: str,
    save_witness: str,
    h5_path: str | None = None,
    project_toml: str | None = None,
    mem_limit_mib: str | None = None,
    num_shards: int | None = None,
    cohort_ids: set[int] | None = None,
) -> dict:
    cfg = {
        "dp_bin_sha256": sha256_file(dp_bin),
        "worker_jl_sha256": sha256_file(worker_jl),
        "prep_budget": str(prep_budget),
        "ve_max_w": str(ve_max_w),
        "pruned_max_fw": str(pruned_max_fw),
        "wmb_wb": str(wmb_wb),
        "max_states": str(max_states),
        "dp_tl": str(dp_tl),
        "save_witness": str(save_witness),
        "dp_threads": 1,
    }
    if cohort_ids is not None:
        cfg["cohort_ids_sha256"] = hashlib.sha256(json.dumps(sorted(cohort_ids)).encode()).hexdigest()
    ckpt_dir = os.environ.get("QUBO_DP_CKPT_DIR")
    if ckpt_dir:
        cfg["ckpt_dir"] = str(Path(ckpt_dir).resolve())
    norm_mem = normalize_mem_limit_mib(mem_limit_mib)
    if norm_mem is not None:
        cfg["mem_limit_mib"] = norm_mem
    if num_shards is not None:
        if int(num_shards) < 1:
            raise ValueError(f"Invalid --num-shards value (expected integer >= 1): {num_shards!r}")
        cfg["num_shards"] = int(num_shards)
    if h5_path:
        h5_resolved = str(Path(h5_path).resolve())
        cfg["h5_path"] = h5_resolved
        if os.path.isfile(h5_resolved):
            cfg["h5_size_bytes"] = os.path.getsize(h5_resolved)
            cfg["h5_sha256"] = sha256_file(h5_resolved)
    proj_file = Path(project_toml) if project_toml else (REPO_ROOT / "Project.toml")
    if proj_file.is_file():
        cfg["project_toml_sha256"] = sha256_file(proj_file)
    manifest = proj_file.with_name("Manifest.toml")
    if manifest.is_file():
        cfg["manifest_toml_sha256"] = sha256_file(manifest)
    return cfg


def validate_or_write_resume_config(
    run_dir: str | Path,
    current_config: dict,
    *,
    has_prior_records: bool,
    force_resume: bool = False,
) -> None:
    """Ensure resumed sweep runs match prior solver binary hashes and hyperparameters."""
    cfg_path = Path(run_dir) / CONFIG_FILENAME
    history = []
    if cfg_path.is_file():
        prior = json.loads(cfg_path.read_text(encoding="utf-8"))
        history = prior.pop("prior_configs", [])
        mismatches = {
            k: (prior.get(k), current_config.get(k))
            for k in sorted(set(prior) | set(current_config))
            if prior.get(k) != current_config.get(k)
        }
        if mismatches and not force_resume:
            details = ", ".join(f"{k}: prior={v[0]!r} vs current={v[1]!r}" for k, v in mismatches.items())
            raise RuntimeError(
                f"Refusing to resume in {run_dir}: solver binary or sweep configuration changed "
                f"({details}). Pass --force-resume to override."
            )
        if mismatches and has_prior_records:
            history.append(prior)
    elif has_prior_records and not force_resume:
        raise RuntimeError(
            f"Refusing to resume in {run_dir}: found existing completed JSONL records without "
            f"{CONFIG_FILENAME} provenance metadata. Pass --force-resume to override."
        )
    elif has_prior_records:
        history.append(None)
    if history:
        current_config = {**current_config, "prior_configs": history}
    tmp_cfg = cfg_path.with_suffix(".json.tmp")
    tmp_cfg.write_text(json.dumps(current_config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_cfg, cfg_path)


def mem_avail_gib() -> float:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        return 100.0
    return 100.0


def build_cohort(census_tsv: str) -> tuple[list[tuple[int, int, str, str]], Counter]:
    with open(census_tsv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    selected: list[tuple[int, int, str, str]] = []
    arxiv_extra: Counter = Counter()
    by_col: Counter = Counter()
    for r in rows:
        col = r["collection"]
        fam = r["family"]
        n = int(r["n_orig"])
        m = int(r["m_orig"])
        nw = int(r["historical_n_weak"])
        deg = 2.0 * m / max(1, n)
        keep = False
        if col in ("minlplib", "qplib", "qoblib"):
            keep = True
        elif col == "mqlib":
            if (
                nw <= 600
                or deg <= 12.0
                or fam in (
                    "SteinLib", "GlasgowIsomorphism", "ImageSegmentation", "BiqMac",
                    "GKA", "OR-Library", "Beasley", "Rudy", "Dharwadker", "DIMACS",
                    "Literature", "TSPLIB95", "spin-glass", "torus",
                )
            ):
                keep = True
        elif col.startswith("arXiv"):
            if n <= 64:
                keep = True
            elif col == "arXiv-1903-10928-3r3x" and n in (80, 96, 128) and arxiv_extra[(col, n)] < 5:
                keep = True
                arxiv_extra[(col, n)] += 1
            elif col == "arXiv-1903-10928-5r5x" and n == 96 and arxiv_extra[(col, n)] < 5:
                keep = True
                arxiv_extra[(col, n)] += 1
        if keep:
            selected.append((n, int(r["instance_id"]), col, fam))
            by_col[col] += 1
    return selected, by_col


def main():
    ap = argparse.ArgumentParser(description="Memory-bounded sharded launcher for the QUBOLib DP synergy sweep.")
    ap.add_argument("--h5-path", default=os.environ.get("QUBOLIB_H5_PATH"), required=not bool(os.environ.get("QUBOLIB_H5_PATH")), help="Path to QUBOLib archive.h5")
    ap.add_argument("--census-tsv", default=os.environ.get("QUBOLIB_CENSUS_TSV"), help="Path to census_all_9294.tsv (or omit to use --cohort-tsv)")
    ap.add_argument("--cohort-tsv", default=str(REPO_ROOT / "results" / "qubolib_dp_sweep_cohort_ids.tsv"), help="Pre-built cohort TSV used when --census-tsv is not provided")
    ap.add_argument("--dp-bin", default=os.environ.get("QUBO_DP_BIN", str(REPO_ROOT / "build" / "qubo_dp_unified")), help="Path to compiled qubo_dp_unified binary")
    ap.add_argument("--worker-jl", default=str(REPO_ROOT / "src" / "julia" / "run_qubolib_dp_worker.jl"), help="Path to run_qubolib_dp_worker.jl")
    ap.add_argument("--julia-project", default=os.environ.get("JULIA_PROJECT_DIR", str(REPO_ROOT)), help="Julia project directory with Project.toml")
    ap.add_argument("--julia-bin", default=os.environ.get("JULIA_BIN", "julia"), help="Julia executable")
    ap.add_argument("--run-dir", default=os.environ.get("QUBOLIB_SWEEP_RUN_DIR", str(REPO_ROOT / "build" / "qubolib_dp_sweep")), help="Output directory for shards, logs, and lock")
    ap.add_argument("--num-shards", type=int, default=6)
    ap.add_argument("--prep-budget", default="5.0")
    ap.add_argument("--ve-max-w", default="22")
    ap.add_argument("--pruned-max-fw", default="48")
    ap.add_argument("--wmb-wb", default="10")
    ap.add_argument("--max-states", default="500000")
    ap.add_argument("--dp-tl", default="6.0")
    ap.add_argument("--mem-limit-mib", default=os.environ.get("QUBO_DP_MEM_LIMIT_MIB", ""), help="Per-worker memory budget in MiB forwarded to qubo_dp_unified (empty = auto-detect)")
    ap.add_argument("--save-witness", default="1")
    ap.add_argument("--force-resume", action="store_true", help="Allow resuming despite solver binary or parameter changes")
    args = ap.parse_args()

    if args.num_shards < 1:
        raise ValueError(f"Invalid --num-shards value (expected integer >= 1): {args.num_shards!r}")
    norm_mem_limit = normalize_mem_limit_mib(args.mem_limit_mib)

    if not os.path.isfile(args.dp_bin):
        raise FileNotFoundError(f"Missing DP binary {args.dp_bin}. Build it first with `make all`.")
    if not os.path.isfile(args.worker_jl):
        raise FileNotFoundError(f"Missing Julia worker script {args.worker_jl}.")

    run_dir = args.run_dir
    os.makedirs(run_dir, exist_ok=True)

    # 1. Single-instance exclusive lock
    lock_path = os.path.join(run_dir, "sweep.lock")
    lock_fd = open(lock_path, "w", encoding="utf-8")
    try:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ERROR: Another launch_qubolib_dp_sweep.py is already running; refusing duplicate launch.", file=sys.stderr, flush=True)
        sys.exit(2)
    lock_fd.write(f"{os.getpid()}\n")
    lock_fd.flush()

    # 2. Read the cohort before touching any manifest or shard.
    if args.census_tsv:
        selected, by_col = build_cohort(args.census_tsv)
    else:
        selected = []
        by_col = Counter()
        with open(args.cohort_tsv, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                selected.append((int(r["n_orig"]), int(r["instance_id"]), r["collection"], r["family"]))
                by_col[r["collection"]] += 1

    requested = {iid for _, iid, _, _ in selected}
    if not requested or len(requested) != len(selected):
        raise ValueError("The sweep cohort must contain distinct, nonempty instance IDs")

    # Preserve only complete results belonging to this cohort, even on forced resume.
    preserved_path = Path(run_dir) / "preserved_completed.jsonl"
    preserved: dict[int, bytes] = {}
    outside: dict[int, bytes] = {}
    old_shards = sorted(
        p for p in Path(run_dir).iterdir()
        if re.fullmatch(r"shard_[0-9]{2,}(?:\.jsonl|\.log|_ids\.txt)", p.name) and p.is_file()
    )
    for path in [preserved_path, *(p for p in old_shards if p.suffix == ".jsonl")]:
        for iid, line in completed_rows(path):
            bucket = preserved if iid in requested else outside
            bucket.setdefault(iid, line)

    # Validate solver binary SHA-256 and hyperparameter consistency BEFORE mutating or resuming
    current_cfg = build_run_config(
        dp_bin=args.dp_bin,
        worker_jl=args.worker_jl,
        prep_budget=args.prep_budget,
        ve_max_w=args.ve_max_w,
        pruned_max_fw=args.pruned_max_fw,
        wmb_wb=args.wmb_wb,
        max_states=args.max_states,
        dp_tl=args.dp_tl,
        save_witness=args.save_witness,
        h5_path=args.h5_path,
        project_toml=str(Path(args.julia_project) / "Project.toml") if args.julia_project else None,
        mem_limit_mib=norm_mem_limit,
        num_shards=args.num_shards,
        cohort_ids=requested,
    )
    julia = shutil.which(args.julia_bin)
    if not julia:
        raise FileNotFoundError(f"Missing Julia executable {args.julia_bin}")
    current_cfg["julia_bin"] = str(Path(julia).resolve())
    current_cfg["julia_bin_sha256"] = sha256_file(julia)
    validate_or_write_resume_config(
        run_dir,
        current_cfg,
        has_prior_records=bool(preserved or outside),
        force_resume=args.force_resume,
    )

    if outside:
        backup = Path(run_dir) / f"outside-cohort-{time.time_ns()}.jsonl.bak"
        with backup.open("xb") as f:
            for line in outside.values():
                f.write(line + b"\n")
    tmp_pres = preserved_path.with_suffix(".jsonl.tmp")
    with open(tmp_pres, "wb") as f:
        for iid in sorted(preserved):
            f.write(preserved[iid] + b"\n")
    os.replace(tmp_pres, preserved_path)

    for p in old_shards:
        p.unlink()

    # 3. Assign each outstanding ID to exactly one shard.
    cohort_manifest = os.path.join(run_dir, "cohort_ids.tsv")
    with open(cohort_manifest, "w", encoding="utf-8") as f:
        f.write("instance_id\tn_orig\tcollection\tfamily\n")
        for n, iid, col, fam in sorted(selected, key=lambda t: (-t[0], t[1])):
            f.write(f"{iid}\t{n}\t{col}\t{fam}\n")

    remaining = [item for item in selected if item[1] not in preserved]
    remaining.sort(key=lambda t: (-t[0], t[1]))
    shards: list[list[int]] = [[] for _ in range(args.num_shards)]
    for idx, item in enumerate(remaining):
        block = idx // args.num_shards
        slot = idx % args.num_shards
        s = slot if (block % 2 == 0) else (args.num_shards - 1 - slot)
        shards[s].append(item[1])

    rng = random.Random(20261206)
    for s in range(args.num_shards):
        rng.shuffle(shards[s])

    print(
        f"Cohort={len(selected)}, preserved={len(preserved)}, remaining={len(remaining)} across {args.num_shards} shards -> {dict(sorted(by_col.items()))}",
        flush=True,
    )

    active_procs: list = []

    def cleanup_children():
        for entry in active_procs:
            p = entry[1]
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except Exception:
                    pass
        time.sleep(0.5)
        for entry in active_procs:
            p = entry[1]
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except Exception:
                    pass

    atexit.register(cleanup_children)

    def handle_sig(signum, frame):
        cleanup_children()
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)

    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["JULIA_NUM_THREADS"] = "1"
    env["QUBO_DP_THREADS"] = str(current_cfg["dp_threads"])
    env["QUBO_DP_WORKERS"] = str(args.num_shards)
    if norm_mem_limit is not None:
        env["QUBO_DP_MEM_LIMIT_MIB"] = norm_mem_limit
    else:
        env.pop("QUBO_DP_MEM_LIMIT_MIB", None)

    t0 = time.time()
    for s in range(args.num_shards):
        if not shards[s]:
            continue
        ids_path = os.path.join(run_dir, f"shard_{s:02d}_ids.txt")
        out_path = os.path.join(run_dir, f"shard_{s:02d}.jsonl")
        log_path = os.path.join(run_dir, f"shard_{s:02d}.log")
        with open(ids_path, "w", encoding="utf-8") as f:
            for iid in shards[s]:
                f.write(f"{iid}\n")
        cmd = [
            args.julia_bin, "--heap-size-hint=800M", f"--project={args.julia_project}", args.worker_jl,
            args.h5_path, args.dp_bin, ids_path, out_path,
            args.prep_budget, args.ve_max_w, args.pruned_max_fw, args.wmb_wb, args.max_states, args.dp_tl, args.save_witness,
        ]
        logf = open(log_path, "w", encoding="utf-8")
        p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        active_procs.append([s, p, logf, Path(out_path), set(shards[s]), False])
        print(f"Launched shard {s:02d} ({len(shards[s])} remaining, pid={p.pid}, avail={mem_avail_gib():.1f}GiB)", flush=True)
        time.sleep(2.0)

    last_report = time.time()
    while True:
        alive = [e for e in active_procs if e[1].poll() is None]
        if not alive:
            break
        avail = mem_avail_gib()
        if avail < 3.5:
            print(f"CRITICAL: MemAvailable={avail:.2f}GiB < 3.5GiB — aborting safely to prevent OOM!", flush=True)
            cleanup_children()
            sys.exit(3)
        elif avail < 7.0:
            running = [e for e in alive if not e[5]]
            for e in running[max(1, len(running) // 2):]:
                try:
                    os.killpg(e[1].pid, signal.SIGSTOP)
                    e[5] = True
                    print(f"Watchdog: paused shard {e[0]:02d} (MemAvailable={avail:.1f}GiB)", flush=True)
                except Exception:
                    pass
        elif avail > 10.0:
            for e in alive:
                if e[5]:
                    try:
                        os.killpg(e[1].pid, signal.SIGCONT)
                        e[5] = False
                        print(f"Watchdog: resumed shard {e[0]:02d} (MemAvailable={avail:.1f}GiB)", flush=True)
                    except Exception:
                        pass

        now = time.time()
        if now - last_report >= 60.0:
            done_new = 0
            for _, _, _, path, expected, _ in active_procs:
                done_new += len(expected.intersection(iid for iid, _ in completed_rows(path)))
            tot_done = len(preserved) + done_new
            elapsed = now - t0
            rate = done_new / max(1.0, elapsed)
            eta_min = (len(selected) - tot_done) / max(1e-6, rate) / 60.0 if done_new > 10 else float("nan")
            print(
                f"[{elapsed:5.0f}s] progress={tot_done}/{len(selected)} ({100.0*tot_done/len(selected):.1f}%), "
                f"alive={len(alive)}, avail={avail:.1f}GiB, rate={rate:.2f}/s, ETA={eta_min:.1f}m",
                flush=True,
            )
            last_report = now
        time.sleep(5.0)

    failed = []
    total_new = 0
    for s, p, logf, out_path, expected, _ in active_procs:
        rc = p.wait()
        logf.close()
        counts = Counter(iid for iid, _ in completed_rows(out_path))
        n_done = len(expected.intersection(counts))
        total_new += n_done
        print(f"Shard {s:02d} exited rc={rc} ({n_done}/{len(expected)} done) at t={time.time()-t0:.1f}s", flush=True)
        if rc != 0 or counts != Counter(expected):
            missing = sorted(expected.difference(counts))
            bad = sorted(iid for iid, n in counts.items() if iid not in expected or n > 1)
            print(f"Shard {s:02d} missing IDs={missing[:10]}, unexpected or repeated IDs={bad[:10]}", file=sys.stderr)
            failed.append((s, rc, n_done, len(expected)))

    print(
        f"ALL SHARDS FINISHED in {time.time()-t0:.1f}s. Total records={len(preserved)+total_new}/{len(selected)}. Failed={failed}",
        flush=True,
    )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
