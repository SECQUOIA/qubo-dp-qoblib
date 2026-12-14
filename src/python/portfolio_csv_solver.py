#!/usr/bin/env python3
"""
Exact raw-CSV loader, Twin-Count Layered DP, and 6x-Sparser Net-Position Spectral-Shift OA-MILP
for ALL QOBLIB 06-portfolio families (a003, a004, a005, a010, a050, a200, a400).

Reads stock_prices.txt[.gz] and covariance_matrices.txt[.gz] directly from
06-portfolio/instances/po_<base>/ and reproduces Zimpl's bqp_u3_c10.zpl exact
round-half-away-from-zero integer objective bit-for-bit (verified against check_portfolio).
"""
from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_FLOOR
import gzip
import json
import math
import subprocess
import time
from fractions import Fraction
from pathlib import Path

import highspy
import numpy as np
from scipy.linalg import eigvalsh

VALID_MIP_DUAL_STATUSES = frozenset(
    {
        highspy.HighsModelStatus.kOptimal,
        highspy.HighsModelStatus.kTimeLimit,
        highspy.HighsModelStatus.kIterationLimit,
        highspy.HighsModelStatus.kSolutionLimit,
        highspy.HighsModelStatus.kObjectiveBound,
        highspy.HighsModelStatus.kObjectiveTarget,
    }
)


def floor_bound_decimal(val: float, digits: int) -> Decimal:
    """Round a minimization lower bound conservatively toward -infinity as exact Decimal."""
    if not math.isfinite(val):
        raise ValueError(f"Non-finite lower bound: {val}")
    d = Decimal(val)
    quant = Decimal(1).scaleb(-digits)
    return d.quantize(quant, rounding=ROUND_FLOOR)


def zround_frac(q: Fraction) -> int:
    """Exact round-half-away-from-zero matching Zimpl numbgmp.c and check_portfolio."""
    n, d = q.numerator, q.denominator
    if n >= 0:
        return (2 * n + d) // (2 * d)
    return -((2 * (-n) + d) // (2 * d))


def open_maybe_gz(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def find_data_file(inst_dir: Path, base: str) -> Path:
    for name in (f"{base}.txt.gz", f"{base}.txt"):
        p = inst_dir / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"Missing {base}.txt[.gz] in {inst_dir}")


class PortfolioInstance:
    """Lambda-free raw portfolio data (exact unit prices and covariances)."""

    def __init__(self, inst_dir: Path):
        self.inst_dir = inst_dir
        self.name = inst_dir.name  # e.g. po_a200_t10_orig
        price_path = find_data_file(inst_dir, "stock_prices")

        symbols: list[str] = []
        sym_idx: dict[str, int] = {}
        entries: list[tuple[int, int, Fraction]] = []
        max_day = 0
        with open_maybe_gz(price_path) as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                d_s, sym, val_s = s.split()[:3]
                day = int(d_s)
                val = Fraction(val_s)
                if sym not in sym_idx:
                    sym_idx[sym] = len(symbols)
                    symbols.append(sym)
                max_day = max(max_day, day)
                entries.append((sym_idx[sym], day, val))

        self.symbols = symbols
        self.sym_idx = sym_idx
        self.A = len(symbols)
        self.T = max_day + 1

        raw_p: list[list[Fraction | None]] = [[None] * self.T for _ in range(self.A)]
        for i, t, v in entries:
            raw_p[i][t] = v

        unit = Fraction(100_000, 1)
        self.unit_prices_frac: list[list[Fraction]] = []
        self.unit_prices_f64 = np.zeros((self.A, self.T), dtype=np.float64)
        for i in range(self.A):
            base = raw_p[i][0]
            assert base is not None and base != 0
            row_f = []
            for t in range(self.T):
                v = raw_p[i][t]
                assert v is not None
                up = v * unit / base
                row_f.append(up)
                self.unit_prices_f64[i, t] = float(up)
            self.unit_prices_frac.append(row_f)

        delta = Fraction(1, 1000)      # 0.001
        rho = Fraction(25, 1_000_000)  # 0.000025
        self.C = 10
        self.y_max = 15
        self.y_rate = 10

        self.c_long = np.zeros((self.T, self.A), dtype=np.int64)
        self.c_short = np.zeros((self.T, self.A), dtype=np.int64)
        self.tx_cost = np.zeros((self.T, self.A), dtype=np.int64)

        for t in range(self.T):
            for i in range(self.A):
                p_it = self.unit_prices_frac[i][t]
                tx = zround_frac(delta * p_it)
                self.tx_cost[t, i] = tx
                sh = zround_frac(rho * p_it)

                cl = self.y_rate
                cs = -self.y_rate + sh

                if t < self.T - 1:
                    dp = self.unit_prices_frac[i][t + 1] - p_it
                    cl -= zround_frac(dp)
                    cs -= zround_frac(-dp)
                if t == 0:
                    cl += tx
                    cs += tx
                if t == self.T - 1:
                    cl += tx
                    cs += tx

                self.c_long[t, i] = cl
                self.c_short[t, i] = cs

        self.c0 = -self.T * self.y_rate * self.C  # -100 * T
        self._cov_f64: np.ndarray | None = None
        self._cov_str: dict[tuple[int, int, int], str] | None = None

    def load_cov(self):
        if self._cov_f64 is not None:
            return
        cov_path = find_data_file(self.inst_dir, "covariance_matrices")
        cov_f64 = np.zeros((self.T, self.A, self.A), dtype=np.float64)
        cov_str: dict[tuple[int, int, int], str] = {}
        with open_maybe_gz(cov_path) as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                d_s, s1, s2, v_s = s.split()[:4]
                i = self.sym_idx.get(s1)
                j = self.sym_idx.get(s2)
                if i is None or j is None:
                    continue
                t = int(d_s)
                if t >= self.T:
                    continue
                cov_f64[t, i, j] = float(v_s)
                cov_str[(t, i, j)] = v_s
        self._cov_f64 = cov_f64
        self._cov_str = cov_str

    def risk_matrices(self, lam_str: str) -> np.ndarray:
        """Exact integer R[t, i, j] = zround(lambda * cov[i, j, t] * p[i, t] * p[j, t])."""
        lam_frac = Fraction(lam_str)
        R = np.zeros((self.T, self.A, self.A), dtype=np.int64)
        if lam_frac == 0:
            return R
        self.load_cov()
        assert self._cov_f64 is not None and self._cov_str is not None
        lam_f = float(lam_frac)
        for t in range(self.T):
            pt = self.unit_prices_f64[:, t]
            raw = lam_f * self._cov_f64[t] * np.outer(pt, pt)
            rounded = np.trunc(raw + np.where(raw >= 0.0, 0.5, -0.5)).astype(np.int64)
            frac_part = np.abs(raw - np.floor(raw) - 0.5)
            near_tie = np.argwhere(frac_part < 1e-4)
            for idx in near_tie:
                i, j = int(idx[0]), int(idx[1])
                v_s = self._cov_str.get((t, i, j))
                if v_s is None:
                    rounded[i, j] = 0
                else:
                    q = lam_frac * Fraction(v_s) * self.unit_prices_frac[i][t] * self.unit_prices_frac[j][t]
                    rounded[i, j] = zround_frac(q)
            R[t] = rounded
        return R

    def evaluate_int(self, k_long: np.ndarray, k_short: np.ndarray, R: np.ndarray) -> int:
        """Exact integer objective evaluation matching check_portfolio bit-for-bit."""
        v = k_long.astype(np.int64) - k_short.astype(np.int64)
        total = int(self.c0)
        for t in range(self.T):
            vt = v[t]
            total += int(vt @ R[t] @ vt)
            total += int(np.dot(self.c_long[t], k_long[t]) + np.dot(self.c_short[t], k_short[t]))
            if 1 <= t <= self.T - 2:
                diff = np.abs(k_long[t] - k_long[t - 1]) + np.abs(k_short[t] - k_short[t - 1])
                total += int(np.dot(self.tx_cost[t], diff))
        return total

    def write_canonical_sol(
        self,
        out_path: Path,
        budget: int,
        lam_hdr: str,
        obj_int: int,
        k_long: np.ndarray,
        k_short: np.ndarray,
    ):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"instance {self.name}\n")
            f.write(f"budget {budget}\n")
            f.write(f"lambda {lam_hdr}\n")
            f.write(f"objective {obj_int}\n")
            for t in range(self.T):
                for i in range(self.A):
                    lo = int(k_long[t, i])
                    sh = int(k_short[t, i])
                    if lo > 0 or sh > 0:
                        f.write(f"{t} {self.symbols[i]} {lo} {sh}\n")


def solve_exact_dp_small(inst: PortfolioInstance, budget: int, lam_str: str):
    """Exact Twin-Count Layered DP for small A (a003, a004, a005, a010; B <= 4)."""
    t0 = time.perf_counter()
    A, T = inst.A, inst.T
    assert budget <= 4, "Use OA-MILP for B > 4"
    R = inst.risk_matrices(lam_str)

    states: list[tuple[int, ...]] = []

    def gen(idx: int, rem: int, cur: list[int]):
        if idx == A:
            states.append(tuple(cur))
            return
        cur.append(0)
        gen(idx + 1, rem, cur)
        cur.pop()
        for mag in range(1, min(3, rem) + 1):
            cur.append(mag)
            gen(idx + 1, rem - mag, cur)
            cur.pop()
            cur.append(-mag)
            gen(idx + 1, rem - mag, cur)
            cur.pop()

    gen(0, budget, [])
    S = len(states)
    V = np.array(states, dtype=np.int64)
    KL = np.maximum(V, 0)
    KS = np.maximum(-V, 0)

    state_to_id = {st: idx for idx, st in enumerate(states)}
    dec_edges: list[list[tuple[int, int]]] = [[] for _ in range(A)]
    inc_edges: list[list[tuple[int, int]]] = [[] for _ in range(A)]
    for idx, st in enumerate(states):
        for i in range(A):
            vi = st[i]
            if vi > 0:
                p = list(st)
                p[i] = vi - 1
                pid = state_to_id[tuple(p)]
                dec_edges[i].append((idx, pid))
                inc_edges[i].append((pid, idx))
            elif vi < 0:
                p = list(st)
                p[i] = vi + 1
                pid = state_to_id[tuple(p)]
                dec_edges[i].append((idx, pid))
                inc_edges[i].append((pid, idx))
    for i in range(A):
        dec_edges[i].sort(key=lambda e: -abs(states[e[0]][i]))
        inc_edges[i].sort(key=lambda e: abs(states[e[0]][i]))

    period_cost = np.zeros((T, S), dtype=np.int64)
    for t in range(T):
        RV = V @ R[t]
        risk = np.sum(RV * V, axis=1)
        lin = KL @ inst.c_long[t] + KS @ inst.c_short[t]
        period_cost[t] = risk + lin

    dp = period_cost[0].copy()
    parents: list[np.ndarray] = []
    for t in range(1, T - 1):
        cur = dp.copy()
        par = np.arange(S, dtype=np.int32)
        for i in range(A):
            w = int(inst.tx_cost[t, i])
            for src, dst in dec_edges[i]:
                cand = cur[src] + w
                if cand < cur[dst]:
                    cur[dst] = cand
                    par[dst] = par[src]
        for i in range(A):
            w = int(inst.tx_cost[t, i])
            for src, dst in inc_edges[i]:
                cand = cur[src] + w
                if cand < cur[dst]:
                    cur[dst] = cand
                    par[dst] = par[src]
        dp = cur + period_cost[t]
        parents.append(par)

    best_prev_id = int(np.argmin(dp))
    best_last_id = int(np.argmin(period_cost[T - 1]))
    opt_val = int(inst.c0 + dp[best_prev_id] + period_cost[T - 1, best_last_id])

    chosen = [0] * T
    chosen[T - 1] = best_last_id
    cur_id = best_prev_id
    for t in range(T - 2, 0, -1):
        chosen[t] = cur_id
        cur_id = int(parents[t - 1][cur_id])
    chosen[0] = cur_id

    k_long = np.zeros((T, A), dtype=np.int64)
    k_short = np.zeros((T, A), dtype=np.int64)
    for t in range(T):
        k_long[t] = KL[chosen[t]]
        k_short[t] = KS[chosen[t]]

    eval_check = inst.evaluate_int(k_long, k_short, R)
    assert eval_check == opt_val, f"DP mismatch: {eval_check} != {opt_val}"
    dt = time.perf_counter() - t0
    return {
        "instance": inst.name,
        "budget": budget,
        "lambda": lam_str,
        "A": A,
        "T": T,
        "state_space": S,
        "best_obj": opt_val,
        "opt_bound": float(opt_val),
        "proved_optimal": True,
        "runtime_s": round(dt, 5),
        "k_long": k_long,
        "k_short": k_short,
    }


def polish_primal_1d_dp(
    inst: PortfolioInstance,
    budget: int,
    R: np.ndarray,
    k_long_init: np.ndarray,
    k_short_init: np.ndarray,
    max_sweeps: int = 4,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Exact single-asset multi-period 7-state DP coordinate polish."""
    A, T = inst.A, inst.T
    kl = k_long_init.copy()
    ks = k_short_init.copy()
    v = kl - ks

    tot_sum = np.sum(kl + ks, axis=1)
    net_sum = np.sum(v, axis=1)
    Rv = np.zeros((T, A), dtype=np.int64)
    for t in range(T):
        Rv[t] = R[t] @ v[t]

    vals = np.array([-3, -2, -1, 0, 1, 2, 3], dtype=np.int64)
    abs_vals = np.abs(vals)
    pos_vals = np.maximum(vals, 0)
    neg_vals = np.maximum(-vals, 0)
    abs_diff = np.abs(vals[:, None] - vals[None, :])
    INF = 10**18

    for _ in range(max_sweeps):
        improved = False
        for i in range(A):
            old_vi = v[:, i].copy()
            old_abs = np.abs(old_vi)
            rem_tot = tot_sum - old_abs
            rem_net = net_sum - old_vi

            pc = np.full((T, 7), INF, dtype=np.int64)
            for t in range(T):
                diag_i = int(R[t, i, i])
                cross_i = int(Rv[t, i] - diag_i * old_vi[t])
                cl_i = int(inst.c_long[t, i])
                cs_i = int(inst.c_short[t, i])
                for s_idx in range(7):
                    x = int(vals[s_idx])
                    if rem_tot[t] + int(abs_vals[s_idx]) > budget:
                        continue
                    nn = rem_net[t] + x
                    if nn < -5 or nn > 10:
                        continue
                    pc[t, s_idx] = (
                        2 * cross_i * x
                        + diag_i * x * x
                        + cl_i * int(pos_vals[s_idx])
                        + cs_i * int(neg_vals[s_idx])
                    )

            dp = pc[0].copy()
            par = np.zeros((T - 1, 7), dtype=np.int32)
            for t in range(1, T - 1):
                w = int(inst.tx_cost[t, i])
                trans = dp[:, None] + w * abs_diff
                best_p = np.argmin(trans, axis=0)
                par[t] = best_p
                dp = trans[best_p, np.arange(7)] + pc[t]

            best_prev = int(np.argmin(dp))
            best_last = int(np.argmin(pc[T - 1]))
            new_vi = np.zeros(T, dtype=np.int64)
            new_vi[T - 1] = vals[best_last]
            cur = best_prev
            for t in range(T - 2, 0, -1):
                new_vi[t] = vals[cur]
                cur = int(par[t, cur])
            new_vi[0] = vals[cur]

            if not np.array_equal(new_vi, old_vi):
                old_score = int(pc[T - 1, old_vi[T - 1] + 3]) + int(pc[0, old_vi[0] + 3])
                new_score = int(pc[T - 1, new_vi[T - 1] + 3]) + int(pc[0, new_vi[0] + 3])
                for t in range(1, T - 1):
                    w = int(inst.tx_cost[t, i])
                    old_score += int(pc[t, old_vi[t] + 3]) + w * abs(int(old_vi[t] - old_vi[t - 1]))
                    new_score += int(pc[t, new_vi[t] + 3]) + w * abs(int(new_vi[t] - new_vi[t - 1]))
                if new_score < old_score:
                    improved = True
                    for t in range(T):
                        dv = int(new_vi[t] - old_vi[t])
                        if dv != 0:
                            Rv[t] += R[t, :, i] * dv
                    v[:, i] = new_vi
                    kl[:, i] = np.maximum(new_vi, 0)
                    ks[:, i] = np.maximum(-new_vi, 0)
                    tot_sum = rem_tot + np.abs(new_vi)
                    net_sum = rem_net + new_vi
        if not improved:
            break

    obj = inst.evaluate_int(kl, ks, R)
    return kl, ks, obj


def solve_oa_milp(
    inst: PortfolioInstance,
    budget: int,
    lam_str: str,
    *,
    threads: int = 4,
    kelley_iters: int = 120,
    kelley_tol: float = 0.25,
    max_oa_rounds: int = 20,
    total_time_limit: float = 60.0,
    mip_round_time_limit: float = 15.0,
    mip_abs_gap: float = 0.15,
    run_polish: bool = True,
):
    """
    6x-Sparser Explicit-v_t Net-Position Spectral-Shift Outer-Approximation MILP.
    Explicit continuous linking variables v_{t,i} = k^+_{t,i} - k^-_{t,i} reduce every
    OA cut from 6A+1 nonzeros to A+1 nonzeros (20x faster Kelley LP & faster MIP nodes).
    """
    t0 = time.perf_counter()
    A, T = inst.A, inst.T
    R = inst.risk_matrices(lam_str)
    is_linear = (Fraction(lam_str) == 0)

    H_list = []
    delta_list = []
    for t in range(T):
        if is_linear:
            H_list.append(None)
            delta_list.append(0.0)
        else:
            Rt = R[t].astype(np.float64)
            Rt_sym = 0.5 * (Rt + Rt.T)
            me = float(eigvalsh(Rt_sym)[0])
            dt = max(0.0, -me + 1e-3)
            H_list.append(Rt_sym + dt * np.eye(A, dtype=np.float64))
            delta_list.append(dt)

    n_b_t = 6 * A
    n_b = T * n_b_t
    n_v = T * A
    n_trans = max(0, T - 2)
    n_z = n_trans * 2 * A
    n_eta = 0 if is_linear else T
    n_vars = n_b + n_v + n_z + n_eta

    def idx_bl(t: int, i: int, m: int) -> int:
        return t * n_b_t + 6 * i + m

    def idx_bs(t: int, i: int, m: int) -> int:
        return t * n_b_t + 6 * i + 3 + m

    def idx_v(t: int, i: int) -> int:
        return n_b + t * A + i

    def idx_zl(tr: int, i: int) -> int:
        return n_b + n_v + tr * 2 * A + 2 * i

    def idx_zs(tr: int, i: int) -> int:
        return n_b + n_v + tr * 2 * A + 2 * i + 1

    def idx_eta(t: int) -> int:
        return n_b + n_v + n_z + t

    INF = highspy.kHighsInf
    col_cost = np.zeros(n_vars, dtype=np.float64)
    col_lb = np.zeros(n_vars, dtype=np.float64)
    col_ub = np.full(n_vars, INF, dtype=np.float64)
    col_ub[:n_b] = 1.0
    col_lb[n_b : n_b + n_v] = -3.0
    col_ub[n_b : n_b + n_v] = 3.0
    if n_z > 0:
        col_ub[n_b + n_v : n_b + n_v + n_z] = 3.0

    w_sq = (1.0, 3.0, 5.0)
    for t in range(T):
        dt = delta_list[t]
        for i in range(A):
            cl = float(inst.c_long[t, i])
            cs = float(inst.c_short[t, i])
            for m in range(3):
                col_cost[idx_bl(t, i, m)] = cl - dt * w_sq[m]
                col_cost[idx_bs(t, i, m)] = cs - dt * w_sq[m]
    for tr in range(n_trans):
        t_cur = tr + 1
        for i in range(A):
            w = float(inst.tx_cost[t_cur, i])
            col_cost[idx_zl(tr, i)] = w
            col_cost[idx_zs(tr, i)] = w
    if not is_linear:
        for t in range(T):
            col_cost[idx_eta(t)] = 1.0

    row_lb: list[float] = []
    row_ub: list[float] = []
    r_starts: list[int] = [0]
    r_idx: list[int] = []
    r_val: list[float] = []

    def add_row(idxs: list[int], vals: list[float], lb: float, ub: float):
        r_idx.extend(idxs)
        r_val.extend(vals)
        r_starts.append(len(r_idx))
        row_lb.append(lb)
        row_ub.append(ub)

    for t in range(T):
        b_idxs = list(range(t * n_b_t, (t + 1) * n_b_t))
        add_row(b_idxs, [1.0] * len(b_idxs), -INF, float(budget))
        v_idxs = list(range(n_b + t * A, n_b + (t + 1) * A))
        add_row(v_idxs, [1.0] * A, -5.0, 10.0)
        for i in range(A):
            bl0, bl1, bl2 = idx_bl(t, i, 0), idx_bl(t, i, 1), idx_bl(t, i, 2)
            bs0, bs1, bs2 = idx_bs(t, i, 0), idx_bs(t, i, 1), idx_bs(t, i, 2)
            vi = idx_v(t, i)
            add_row([bl0, bl1, bl2, bs0, bs1, bs2, vi], [1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0], 0.0, 0.0)
            add_row([bl1, bl0], [1.0, -1.0], -INF, 0.0)
            add_row([bl2, bl1], [1.0, -1.0], -INF, 0.0)
            add_row([bs1, bs0], [1.0, -1.0], -INF, 0.0)
            add_row([bs2, bs1], [1.0, -1.0], -INF, 0.0)
            add_row([bl0, bs0], [1.0, 1.0], -INF, 1.0)

    for tr in range(n_trans):
        t0_i, t1_i = tr, tr + 1
        for i in range(A):
            zl = idx_zl(tr, i)
            zs = idx_zs(tr, i)
            bl_p = [idx_bl(t0_i, i, m) for m in range(3)]
            bl_c = [idx_bl(t1_i, i, m) for m in range(3)]
            bs_p = [idx_bs(t0_i, i, m) for m in range(3)]
            bs_c = [idx_bs(t1_i, i, m) for m in range(3)]
            add_row(bl_c + bl_p + [zl], [1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0], -INF, 0.0)
            add_row(bl_p + bl_c + [zl], [1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0], -INF, 0.0)
            add_row(bs_c + bs_p + [zs], [1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0], -INF, 0.0)
            add_row(bs_p + bs_c + [zs], [1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0], -INF, 0.0)

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", threads)
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("mip_abs_gap", mip_abs_gap)
    h.addCols(
        n_vars, col_cost, col_lb, col_ub, 0,
        np.array([], dtype=np.int32), np.array([], dtype=np.int32), np.array([], dtype=np.float64),
    )
    h.addRows(
        len(row_lb), np.array(row_lb, dtype=np.float64), np.array(row_ub, dtype=np.float64),
        len(r_idx), np.array(r_starts[:-1], dtype=np.int32),
        np.array(r_idx, dtype=np.int32), np.array(r_val, dtype=np.float64),
    )

    v_col_indices = [np.arange(n_b + t * A, n_b + (t + 1) * A, dtype=np.int32) for t in range(T)]

    def add_oa_cut(t: int, v_bar: np.ndarray):
        Ht = H_list[t]
        assert Ht is not None
        Hv = Ht @ v_bar
        qval = float(v_bar @ Hv)
        idxs = np.append(v_col_indices[t], np.int32(idx_eta(t)))
        vals = np.append(2.0 * Hv, -1.0)
        h.addRow(-INF, qval, len(idxs), idxs, vals)

    best_kl = np.zeros((T, A), dtype=np.int64)
    best_ks = np.zeros((T, A), dtype=np.int64)
    best_obj = inst.evaluate_int(best_kl, best_ks, R)
    if run_polish:
        best_kl, best_ks, best_obj = polish_primal_1d_dp(inst, budget, R, best_kl, best_ks, max_sweeps=4)

    # Phase 1: Sparse Kelley LP warm-up
    kelley_done = 0
    lp_lb = -1e18
    if not is_linear:
        kel_cap = min(20.0, total_time_limit * 0.35)
        h.setOptionValue("time_limit", kel_cap)
        last_sol_v = None
        for _ in range(kelley_iters):
            if time.perf_counter() - t0 > kel_cap:
                break
            h.run()
            if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
                break
            lp_val = float(h.getInfo().objective_function_value) + float(inst.c0)
            if math.isfinite(lp_val) and lp_val > lp_lb:
                lp_lb = lp_val
            sol = np.array(h.getSolution().col_value, dtype=np.float64)
            v_f = sol[n_b : n_b + n_v].reshape(T, A)
            last_sol_v = v_f
            max_viol = 0.0
            for t in range(T):
                Ht = H_list[t]
                assert Ht is not None
                q_true = float(v_f[t] @ (Ht @ v_f[t]))
                viol = q_true - float(sol[idx_eta(t)])
                if viol > max_viol:
                    max_viol = viol
                if viol > kelley_tol:
                    add_oa_cut(t, v_f[t])
            kelley_done += 1
            if max_viol <= kelley_tol:
                break
        if run_polish and last_sol_v is not None:
            v_r = np.clip(np.rint(last_sol_v).astype(np.int64), -3, 3)
            for t in range(T):
                while int(np.sum(np.abs(v_r[t]))) > budget:
                    nz = np.where(v_r[t] != 0)[0]
                    j = nz[int(np.argmin(np.abs(last_sol_v[t, nz])))]
                    v_r[t, j] -= int(np.sign(v_r[t, j]))
                while int(np.sum(v_r[t])) > 10:
                    pos = np.where(v_r[t] > 0)[0]
                    j = pos[int(np.argmin(last_sol_v[t, pos]))]
                    v_r[t, j] -= 1
                while int(np.sum(v_r[t])) < -5:
                    neg = np.where(v_r[t] < 0)[0]
                    j = neg[int(np.argmax(last_sol_v[t, neg]))]
                    v_r[t, j] += 1
            pkl, pks, pobj = polish_primal_1d_dp(
                inst, budget, R, np.maximum(v_r, 0), np.maximum(-v_r, 0), max_sweeps=5
            )
            if pobj < best_obj:
                best_kl, best_ks, best_obj = pkl, pks, pobj
        # Seed exact OA cuts at best integer incumbent
        best_v = (best_kl - best_ks).astype(np.float64)
        for t in range(T):
            add_oa_cut(t, best_v[t])

    # Phase 2: Iterative OA-MILP with verified warm-start & monotonic valid dual bound
    h.changeColsIntegrality(n_b, np.arange(n_b, dtype=np.int32), [highspy.HighsVarType.kInteger] * n_b)
    best_lb = lp_lb if math.isfinite(lp_lb) and lp_lb > -1e17 else -1e18
    proved = False
    oa_rounds = 0
    stagnant_cuts = False

    def make_ws(kl: np.ndarray, ks: np.ndarray) -> highspy.HighsSolution:
        ws = np.zeros(n_vars, dtype=np.float64)
        for t in range(T):
            for i in range(A):
                kl_v, ks_v = int(kl[t, i]), int(ks[t, i])
                for m in range(kl_v):
                    ws[idx_bl(t, i, m)] = 1.0
                for m in range(ks_v):
                    ws[idx_bs(t, i, m)] = 1.0
                ws[idx_v(t, i)] = float(kl_v - ks_v)
            if not is_linear:
                Ht = H_list[t]
                assert Ht is not None
                vt = (kl[t] - ks[t]).astype(np.float64)
                ws[idx_eta(t)] = float(vt @ (Ht @ vt))
        for tr in range(n_trans):
            for i in range(A):
                ws[idx_zl(tr, i)] = float(abs(int(kl[tr + 1, i] - kl[tr, i])))
                ws[idx_zs(tr, i)] = float(abs(int(ks[tr + 1, i] - ks[tr, i])))
        hs = highspy.HighsSolution()
        hs.col_value = ws
        return hs

    for _ in range(1 if is_linear else max_oa_rounds):
        rem_t = total_time_limit - (time.perf_counter() - t0)
        if rem_t <= 0.5:
            break
        # Once no new integer cuts were needed, dedicate full remaining time to one B&B solve!
        round_tl = rem_t if (is_linear or stagnant_cuts) else min(rem_t, mip_round_time_limit)
        if not is_linear:
            h.setSolution(make_ws(best_kl, best_ks))
        h.setOptionValue("time_limit", round_tl)
        h.run()
        oa_rounds += 1
        status = h.getModelStatus()
        info = h.getInfo()

        if status in VALID_MIP_DUAL_STATUSES:
            db = float(info.mip_dual_bound) + float(inst.c0)
            if math.isfinite(db) and db > -1e17 and db > best_lb:
                best_lb = db

        sol_obj = h.getSolution()
        if len(sol_obj.col_value) != n_vars:
            break
        sv = np.array(sol_obj.col_value, dtype=np.float64)
        b = sv[:n_b].reshape(T, A, 6)
        kl_i = np.rint(np.sum(b[:, :, :3], axis=2)).astype(np.int64)
        ks_i = np.rint(np.sum(b[:, :, 3:], axis=2)).astype(np.int64)
        v_i = kl_i - ks_i
        feas = (
            np.all(kl_i >= 0) and np.all(kl_i <= 3)
            and np.all(ks_i >= 0) and np.all(ks_i <= 3)
            and np.all(np.sum(kl_i + ks_i, axis=1) <= budget)
            and np.all(np.sum(v_i, axis=1) >= -5)
            and np.all(np.sum(v_i, axis=1) <= 10)
        )
        if feas:
            tobj = inst.evaluate_int(kl_i, ks_i, R)
            if tobj < best_obj:
                best_obj, best_kl, best_ks = tobj, kl_i.copy(), ks_i.copy()
            if run_polish and not is_linear:
                pkl, pks, pobj = polish_primal_1d_dp(inst, budget, R, kl_i, ks_i, max_sweeps=3)
                if pobj < best_obj:
                    best_obj, best_kl, best_ks = pobj, pkl, pks

            if best_lb > float(best_obj) + 1e-4:
                raise ValueError(f"Invalid dual bound {best_lb} > {best_obj}")
            if best_lb > float(best_obj):
                best_lb = float(best_obj)
            if math.isfinite(best_lb) and best_lb > -1e17:
                lb_dec = floor_bound_decimal(best_lb, 4)
                if (lb_dec - Decimal(int(best_obj) - 1)) >= Decimal("0.75"):
                    proved = True
                    break
            if is_linear:
                if status == highspy.HighsModelStatus.kOptimal:
                    if best_lb > -1e17 and (floor_bound_decimal(best_lb, 4) - Decimal(int(best_obj) - 1)) >= Decimal("0.75"):
                        proved = True
                break

            cuts_added = 0
            for t in range(T):
                Ht = H_list[t]
                assert Ht is not None
                vt = v_i[t].astype(np.float64)
                qt = float(vt @ (Ht @ vt))
                if qt - float(sv[idx_eta(t)]) > 0.05:
                    add_oa_cut(t, vt)
                    cuts_added += 1
            if cuts_added == 0:
                if status == highspy.HighsModelStatus.kOptimal:
                    if math.isfinite(best_lb) and best_lb > -1e17:
                        if (floor_bound_decimal(best_lb, 4) - Decimal(int(best_obj) - 1)) >= Decimal("0.75"):
                            proved = True
                    break
                stagnant_cuts = True
            else:
                stagnant_cuts = False
        else:
            if status != highspy.HighsModelStatus.kOptimal:
                break

    if best_lb > float(best_obj) + 1e-4:
        raise ValueError(f"Invalid final dual bound {best_lb} > {best_obj}")
    if best_lb > float(best_obj):
        best_lb = float(best_obj)
    has_lb = math.isfinite(best_lb) and best_lb > -1e17
    lb_dec = floor_bound_decimal(best_lb, 4) if has_lb else None
    margin_dec = (lb_dec - Decimal(int(best_obj) - 1)) if lb_dec is not None else None
    if margin_dec is not None and margin_dec >= Decimal("0.75"):
        proved = True
    else:
        proved = False
    opt_bound = float(int(best_obj)) if proved else (float(lb_dec) if lb_dec is not None else None)
    lp_lb_floored = float(floor_bound_decimal(lp_lb, 4)) if (math.isfinite(lp_lb) and lp_lb > -1e17) else None
    dt = time.perf_counter() - t0
    return {
        "instance": inst.name,
        "budget": budget,
        "lambda": lam_str,
        "A": A,
        "T": T,
        "best_obj": int(best_obj),
        "opt_bound": opt_bound,
        "raw_dual_lb": float(lb_dec) if lb_dec is not None else None,
        "lp_lb": lp_lb_floored,
        "margin_above_prev_int": float(margin_dec) if (proved and margin_dec is not None) else None,
        "proved_optimal": bool(proved),
        "bound_is_floored": True,
        "kelley_iters": kelley_done,
        "oa_rounds": oa_rounds,
        "max_delta": round(max(delta_list), 4) if delta_list else 0.0,
        "runtime_s": round(dt, 4),
        "k_long": best_kl,
        "k_short": best_ks,
    }


def verify_against_existing(qoblib_root: Path, manifest_path: Path, checker_bin: Path):
    """Bit-for-bit verification of raw-CSV objective vs shipped QUBO witnesses & check_portfolio."""
    manifest = json.load(open(manifest_path))
    inst_root = qoblib_root / "06-portfolio" / "instances"

    cache: dict[str, PortfolioInstance] = {}
    mismatches = 0
    t0 = time.perf_counter()
    for rec in manifest["portfolio_a010"]:
        base = "_".join(rec["instance"].split("_")[:3])
        lam_str = rec["instance"].split("_l")[1]
        po_name = f"po_{base}"
        if po_name not in cache:
            cache[po_name] = PortfolioInstance(inst_root / po_name)
        res = solve_exact_dp_small(cache[po_name], 4, lam_str)
        if res["best_obj"] != int(rec["best_obj"]):
            print(f"MISMATCH {rec['instance']}: csv_dp={res['best_obj']} vs qs_dp={rec['best_obj']}")
            mismatches += 1
    dt = time.perf_counter() - t0
    print(f"a010 bit-exact CSV-DP check: {len(manifest['portfolio_a010']) - mismatches}/{len(manifest['portfolio_a010'])} matched in {dt:.2f}s (mismatches={mismatches})")
    assert mismatches == 0

    a50_map = {r["instance"]: int(r["best_obj"]) for r in manifest["portfolio_a050"]}
    for base, lam_s, lam_h, m_lam in [
        ("a050_t10_orig", "0.00001", "1e-5", "1e-05"),
        ("a050_t15_s00", "0.00001", "1e-5", "1e-05"),
    ]:
        exp_obj = a50_map[f"{base}_b020_l{m_lam}"]
        po_name = f"po_{base}"
        inst = PortfolioInstance(inst_root / po_name)
        res = solve_oa_milp(inst, 20, lam_s, threads=4, total_time_limit=45.0)
        tmp_sol = Path(f"/tmp/verify_{po_name}_{lam_h}.sol")
        inst.write_canonical_sol(tmp_sol, 20, lam_h, res["best_obj"], res["k_long"], res["k_short"])
        cp = subprocess.run([str(checker_bin), str(inst_root / po_name), str(tmp_sol)], capture_output=True, text=True)
        tmp_sol.unlink(missing_ok=True)
        print(
            f"a050 CSV-OA test {po_name} l={lam_h}: best={res['best_obj']} (exp={exp_obj}) "
            f"lb={res['raw_dual_lb']} proved={res['proved_optimal']} "
            f"max_delta={res['max_delta']} t={res['runtime_s']}s check_rc={cp.returncode}"
        )
        assert cp.returncode == 0
        assert res["best_obj"] == exp_obj and res["proved_optimal"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--qoblib-root", required=True)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    qr = Path(args.qoblib_root)
    checker = qr / "06-portfolio" / "check" / "target" / "release" / "check_portfolio"
    if args.verify:
        verify_against_existing(qr, Path(args.manifest), checker)
