#!/usr/bin/env python3
"""
Safe, single-instance-locked, memory-bounded launcher for the 3,975-instance
QUBOLib + QOBLIB Raw vs. Strong vs. Weak DP sweep.
  - Exclusive fcntl.flock lock prevents duplicate launchers.
  - Preserves & deduplicates all previously completed valid JSONL records.
  - Runs 6 workers (staggered 2s startup, --heap-size-hint=800M, GC + malloc_trim).
  - Live /proc/meminfo watchdog throttles (SIGSTOP/SIGCONT) if MemAvailable < 7 GiB
    and aborts cleanly if < 3.5 GiB; cleans up all children on exit/SIGTERM.
"""
import atexit
import csv
import fcntl
import glob
import json
import os
import random
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from analyze_qubolib_dp_study import is_complete_mode, is_worker_error_record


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
            if is_worker_error_record(row) or type(row.get("instance_id")) is not int:
                continue
            if not all(is_complete_mode(row[k]) for k in ("raw", "strong", "weak")):
                continue
            yield row["instance_id"], line.rstrip()


SCRATCH = "/home/bernalde/.gemini/antigravity/brain/d0e3815c-3791-4c5f-8bb4-654ab12b2349/scratch"
CENSUS_TSV = "/home/bernalde/repos/qubo-preprocessing-benchmarks/paper/data/followup_census_20261104/frozen_inputs/census_all_9294.tsv"
H5_PATH = "/home/bernalde/.julia/artifacts/db23630c10bf992c60033093eb46067fad78ccaa/archive.h5"
DP_BIN = os.path.join(SCRATCH, "qubo_dp_unified")
WORKER_JL = os.path.join(SCRATCH, "run_qubolib_dp_worker.jl")
PROJ = "/home/bernalde/repos/qubo-preprocessing-benchmarks"
RUN_DIR = os.path.join(SCRATCH, "qubolib_dp_sweep")

NUM_SHARDS = 6
PREP_BUDGET = "5.0"
VE_MAX_W = "22"
PRUNED_MAX_FW = "48"
WMB_WB = "10"
MAX_STATES = "500000"
DP_TL = "6.0"
SAVE_WITNESS = "1"

os.makedirs(RUN_DIR, exist_ok=True)

# 1. Single-instance exclusive lock
lock_path = os.path.join(RUN_DIR, "sweep.lock")
lock_fd = open(lock_path, "w")
try:
    fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    print("ERROR: Another launch_qubolib_dp_sweep.py is already running; refusing duplicate launch.", file=sys.stderr, flush=True)
    sys.exit(2)
lock_fd.write(f"{os.getpid()}\n")
lock_fd.flush()

# 2. Preserve & deduplicate any valid records from prior partial shards
preserved_path = os.path.join(RUN_DIR, "preserved_completed.jsonl")
preserved = {}
for p in sorted(glob.glob(os.path.join(RUN_DIR, "*.jsonl"))):
    for iid, line in completed_rows(Path(p)):
        preserved[iid] = line.decode()

# Rewrite preserved_completed.jsonl cleanly and remove old shard files
tmp_pres = preserved_path + ".tmp"
with open(tmp_pres, "w") as f:
    for iid in sorted(preserved):
        f.write(preserved[iid] + "\n")
os.replace(tmp_pres, preserved_path)

for p in glob.glob(os.path.join(RUN_DIR, "shard_*")):
    os.remove(p)

# 3. Build full 3,975-instance cohort
rows = list(csv.DictReader(open(CENSUS_TSV), delimiter="\t"))
selected = []
arxiv_extra = Counter()
by_col = Counter()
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

cohort_manifest = os.path.join(RUN_DIR, "cohort_ids.tsv")
with open(cohort_manifest, "w") as f:
    f.write("instance_id\tn_orig\tcollection\tfamily\n")
    for n, iid, col, fam in sorted(selected, key=lambda t: (-t[0], t[1])):
        f.write(f"{iid}\t{n}\t{col}\t{fam}\n")

remaining = [item for item in selected if item[1] not in preserved]
remaining.sort(key=lambda t: (-t[0], t[1]))
shards = [[] for _ in range(NUM_SHARDS)]
for idx, item in enumerate(remaining):
    block = idx // NUM_SHARDS
    slot = idx % NUM_SHARDS
    s = slot if (block % 2 == 0) else (NUM_SHARDS - 1 - slot)
    shards[s].append(item[1])

rng = random.Random(20261206)
for s in range(NUM_SHARDS):
    rng.shuffle(shards[s])

print(
    f"Cohort={len(selected)}, preserved={len(preserved)}, remaining={len(remaining)} across {NUM_SHARDS} shards -> {dict(sorted(by_col.items()))}",
    flush=True,
)

# 4. Clean child tracking & signal handling (each child in its own process group)
active_procs = []  # list of [s, Popen, logf, out_path, target_cnt, paused_bool]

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

def mem_avail_gib():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    return 100.0

env = os.environ.copy()
env["OPENBLAS_NUM_THREADS"] = "1"
env["OMP_NUM_THREADS"] = "1"
env["MKL_NUM_THREADS"] = "1"
env["JULIA_NUM_THREADS"] = "1"
env["QUBO_DP_WORKERS"] = str(NUM_SHARDS)
env["QUBO_DP_THREADS"] = "1"

t0 = time.time()
for s in range(NUM_SHARDS):
    if not shards[s]:
        continue
    ids_path = os.path.join(RUN_DIR, f"shard_{s:02d}_ids.txt")
    out_path = os.path.join(RUN_DIR, f"shard_{s:02d}.jsonl")
    log_path = os.path.join(RUN_DIR, f"shard_{s:02d}.log")
    with open(ids_path, "w") as f:
        for iid in shards[s]:
            f.write(f"{iid}\n")
    cmd = [
        "julia", "+1.10", "--heap-size-hint=800M", f"--project={PROJ}", WORKER_JL,
        H5_PATH, DP_BIN, ids_path, out_path,
        PREP_BUDGET, VE_MAX_W, PRUNED_MAX_FW, WMB_WB, MAX_STATES, DP_TL, SAVE_WITNESS,
    ]
    logf = open(log_path, "w")
    p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    active_procs.append([s, p, logf, out_path, len(shards[s]), False])
    print(f"Launched shard {s:02d} ({len(shards[s])} remaining, pid={p.pid}, avail={mem_avail_gib():.1f}GiB)", flush=True)
    time.sleep(2.0)

# 5. Watchdog monitoring loop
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
        # Pause half of running workers until memory rises back above 10 GiB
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
        for e in active_procs:
            if os.path.exists(e[3]):
                with open(e[3]) as f:
                    done_new += sum(1 for _ in f)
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
for s, p, logf, out_path, cnt, _ in active_procs:
    rc = p.wait()
    logf.close()
    completed = {iid for iid, _ in completed_rows(Path(out_path))}
    n_done = len(completed.intersection(shards[s]))
    total_new += n_done
    print(f"Shard {s:02d} exited rc={rc} ({n_done}/{cnt} done) at t={time.time()-t0:.1f}s", flush=True)
    if rc != 0 or completed != set(shards[s]):
        failed.append((s, rc, n_done, cnt))

print(
    f"ALL SHARDS FINISHED in {time.time()-t0:.1f}s. Total records={len(preserved)+total_new}/{len(selected)}. Failed={failed}",
    flush=True,
)
if failed:
    sys.exit(1)
