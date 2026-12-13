"""Shared raw-QUBO parsing, structural verification, and bound helpers for a050 OA-MILP solvers."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR
import lzma
import math
import os
from typing import Dict, List, Tuple

import highspy
import numpy as np
from scipy.linalg import eigvalsh


# HiGHS statuses where info.mip_dual_bound is a valid dual bound for the current MIP solve.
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


@dataclass
class VerifiedA050Instance:
    n: int
    T: int
    bsz: int
    G: int
    offset: int
    np_off: int
    P7: int
    C_CASH: int
    B_MAX: int
    lin: np.ndarray
    edges: List[Tuple[int, int, int]]
    blocks: List[List[int]]
    y_slots: List[Tuple[int, int]]
    s2_slots: List[Tuple[int, int]]
    cross_q: np.ndarray
    cross_neg_sum: int
    M_list: List[np.ndarray]
    c_list: List[np.ndarray]
    delta_list: List[float]
    y_rate: List[float]
    infeas_lb: float
    const_term: float

    @property
    def min_holdings(self) -> int:
        """The budget slack bits must encode B_MAX minus total holdings."""
        return max(0, self.B_MAX - sum(w for _, w in self.s2_slots))

    def bits_from_k(self, k_int: np.ndarray, *, raise_on_infeasible: bool = True) -> np.ndarray | None:
        if k_int.shape != (self.T, self.G):
            raise ValueError(f"Expected k_int shape {(self.T, self.G)}, got {k_int.shape}")
        x = np.zeros(self.n, dtype=np.int8)
        y_cap = sum(w for _, w in self.y_slots)
        s2_cap = sum(w for _, w in self.s2_slots)
        for t in range(self.T):
            blk = self.blocks[t]
            sum_k = 0
            net_pos = 0
            for g in range(self.G):
                kg = int(k_int[t, g])
                if kg != k_int[t, g] or not (0 <= kg <= 3):
                    if raise_on_infeasible:
                        raise ValueError(f"Expected an integer in [0, 3] for k_int[{t}, {g}], got {k_int[t, g]}")
                    return None
                sum_k += kg
                net_pos += kg if (g % 2 == 0) else -kg
                a, par = g // 2, g % 2
                for m in range(kg):
                    x[blk[6 * a + 2 * m + par]] = 1
            yv = self.C_CASH - net_pos
            s2v = self.B_MAX - sum_k
            if not (0 <= yv <= y_cap and 0 <= s2v <= s2_cap):
                if raise_on_infeasible:
                    raise ValueError(
                        f"Period {t} slack out of range: y={yv} not in [0, {y_cap}] or s2={s2v} not in [0, {s2_cap}]"
                    )
                return None
            for s, w in self.y_slots:
                if yv & w:
                    x[blk[s]] = 1
            for s, w in self.s2_slots:
                if s2v & w:
                    x[blk[s]] = 1
        return x

    def eval_raw_from_k(self, k_int: np.ndarray, *, raise_on_infeasible: bool = True) -> int | None:
        x = self.bits_from_k(k_int, raise_on_infeasible=raise_on_infeasible)
        if x is None:
            return None
        val = int(self.offset)
        for i in range(self.n):
            if x[i]:
                val += int(self.lin[i])
        for i, j, q in self.edges:
            if x[i] and x[j]:
                val += int(q)
        return val


def floor_bound_decimal(val: float, digits: int) -> Decimal:
    """Round a minimization lower bound conservatively toward -infinity as exact Decimal."""
    if not math.isfinite(val):
        raise ValueError(f"Non-finite lower bound: {val}")
    d = Decimal(val)
    quant = Decimal(1).scaleb(-digits)
    return d.quantize(quant, rounding=ROUND_FLOOR)


def floor_bound(val: float, digits: int) -> float:
    """Round a minimization lower bound conservatively toward -infinity."""
    return float(floor_bound_decimal(val, digits))


def checked_oa_bounds(oa_lb, infeas_lb, raw_ub, *, digits, known_ub=None):
    """Check the feasible branch against a reconstructed solution and the global bound against any known incumbent."""
    if not math.isfinite(oa_lb) or oa_lb <= -1e29:
        return None, None
    if raw_ub is not None and oa_lb > raw_ub:
        raise ValueError(f"OA lower bound {oa_lb} exceeds reconstructed incumbent {raw_ub}")
    global_lb = min(oa_lb, infeas_lb)
    if known_ub is not None and global_lb > known_ub:
        raise ValueError(f"Global lower bound {global_lb} exceeds known incumbent {known_ub}")
    return floor_bound_decimal(oa_lb, digits), floor_bound_decimal(global_lb, digits)


def _parse_exact_int_token(tok: str, label: str) -> int:
    try:
        return int(tok)
    except ValueError:
        d = Decimal(tok)
        if not d.is_finite() or d != d.to_integral_value():
            raise ValueError(f"Non-integer {label} token: {tok!r}")
        return int(d)


def _open_qs(path: str):
    if path.endswith(".xz"):
        return lzma.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def _verify_power_of_two_weights(slots: List[Tuple[int, int]], name: str) -> None:
    if not slots:
        raise ValueError(f"Missing {name} slack slots")
    weights = sorted(w for _, w in slots)
    if any(w <= 0 for w in weights):
        raise ValueError(f"Non-positive {name} slack weights: {weights}")
    expected = [1 << k for k in range(len(weights))]
    if weights != expected:
        raise ValueError(f"{name} slack weights {weights} are not contiguous powers of two {expected}")


def parse_and_verify_a050_qubo(
    path: str,
    *,
    n_assets: int = 50,
    copies: int = 3,
    penalty_weight: int = 10_000_000,
) -> VerifiedA050Instance:
    """Load raw .qs/.qs.xz QUBO and verify exact penalty decomposition, twin symmetry,
    slack independence, cash-bit proportionality, and cross-period coupling structure."""
    offset = 0
    lines: List[str] = []
    with _open_qs(path) as f:
        for raw_line in f:
            s = raw_line.strip()
            if not s:
                continue
            if s.startswith("#"):
                if "ObjectiveOffset" in s:
                    offset = _parse_exact_int_token(s.split()[-1], "ObjectiveOffset")
                continue
            lines.append(s)

    if not lines:
        raise ValueError(f"Empty QUBO file: {path}")
    hdr = lines[0].split()
    if len(hdr) != 2:
        raise ValueError(f"Malformed QUBO header in {path}: {lines[0]!r}")
    n = _parse_exact_int_token(hdr[0], "n_vars")
    if n <= 0:
        raise ValueError(f"Invalid variable count n={n} in {path}")

    declared = _parse_exact_int_token(hdr[1], "entry count")
    if declared != len(lines) - 1:
        raise ValueError(f"QUBO entry count mismatch in {path}: declared {declared}, found {len(lines) - 1}")

    # Combine duplicate entries in Python integers before narrowing to the model arrays.
    diagonal = [0] * n
    edge_map: Dict[Tuple[int, int], int] = {}
    for line in lines[1:]:
        toks = line.split()
        if len(toks) != 3:
            raise ValueError(f"Malformed QUBO entry line in {path}: {line!r}")
        i = _parse_exact_int_token(toks[0], "row index") - 1
        j = _parse_exact_int_token(toks[1], "col index") - 1
        v = _parse_exact_int_token(toks[2], "coefficient")
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError(f"Variable index out of range in {path}: ({i + 1}, {j + 1}) for n={n}")
        if i == j:
            diagonal[i] += v
        else:
            u, w_idx = (i, j) if i < j else (j, i)
            edge_map[(u, w_idx)] = edge_map.get((u, w_idx), 0) + 2 * v

    if any(abs(v) > 2**53 for v in diagonal) or any(abs(q) > 2**53 for q in edge_map.values()):
        raise ValueError("Aggregated QUBO coefficient exceeds the exact binary64 integer range")
    lin = np.asarray(diagonal, dtype=np.int64)
    edges: List[Tuple[int, int, int]] = []
    adj_big: List[List[int]] = [[] for _ in range(n)]
    for (i, j), q in sorted(edge_map.items()):
        if q == 0:
            continue
        edges.append((i, j, q))
        if abs(q) > 10**6:
            adj_big[i].append(j)
            adj_big[j].append(i)

    vis = [False] * n
    blocks: List[List[int]] = []
    for i in range(n):
        if vis[i]:
            continue
        comp: List[int] = []
        st = [i]
        vis[i] = True
        while st:
            u = st.pop()
            comp.append(u)
            for nxt in adj_big[u]:
                if not vis[nxt]:
                    vis[nxt] = True
                    st.append(nxt)
        blocks.append(sorted(comp))
    blocks.sort(key=lambda b: b[0])

    T = len(blocks)
    n_asset_slots = 2 * n_assets * copies
    G = 2 * n_assets
    if T < 1:
        raise ValueError(f"No period blocks detected in {path}")
    bsz = len(blocks[0])
    if bsz <= n_asset_slots + 1:
        raise ValueError(f"Block size {bsz} too small for {n_assets} assets x {copies} copies + slacks")
    for t, blk in enumerate(blocks):
        if len(blk) != bsz:
            raise ValueError(f"Non-uniform block size at period {t}: {len(blk)} != {bsz}")

    blk_of = np.full(n, -1, dtype=int)
    slot_of = np.full(n, -1, dtype=int)
    for t, blk in enumerate(blocks):
        for s, u in enumerate(blk):
            blk_of[u] = t
            slot_of[u] = s

    Q_blk = [np.zeros((bsz, bsz), dtype=np.int64) for _ in range(T)]
    lin_blk = [lin[blk].copy() for blk in blocks]
    cross_slot = np.zeros((max(0, T - 1), n_asset_slots), dtype=np.int64)
    cross_neg_sum = 0

    for i, j, q in edges:
        ti, tj = int(blk_of[i]), int(blk_of[j])
        si, sj = int(slot_of[i]), int(slot_of[j])
        if ti == tj:
            Q_blk[ti][si, sj] += q
            Q_blk[ti][sj, si] += q
        else:
            if abs(ti - tj) != 1:
                raise ValueError(
                    f"Non-adjacent cross-period edge ({i + 1}, {j + 1}) between periods {ti} and {tj}"
                )
            if si != sj:
                raise ValueError(
                    f"Cross-period edge ({i + 1}, {j + 1}) connects mismatched slots {si} != {sj}"
                )
            if si >= n_asset_slots:
                raise ValueError(
                    f"Cross-period edge ({i + 1}, {j + 1}) touches slack slot {si} >= {n_asset_slots}"
                )
            t1 = min(ti, tj)
            cross_slot[t1, si] += q
            if q < 0:
                cross_neg_sum += q

    # Verify cross-period twin uniformity, non-positivity, and evenness across all copies m in {0, 1, 2}.
    cross_q = np.zeros((max(0, T - 1), G), dtype=np.int64)
    for t1 in range(T - 1):
        for g in range(G):
            a, par = g // 2, g % 2
            vals = [int(cross_slot[t1, 2 * copies * a + 2 * m + par]) for m in range(copies)]
            if len(set(vals)) != 1:
                raise ValueError(
                    f"Cross-period twin asymmetry at period ({t1},{t1 + 1}) group {g}: copy couplings {vals}"
                )
            q_val = vals[0]
            if q_val > 0:
                raise ValueError(
                    f"Positive cross-period coupling {q_val} at period ({t1},{t1 + 1}) group {g} violates L1 convexity"
                )
            if q_val % 2 != 0:
                raise ValueError(
                    f"Odd cross-period coupling {q_val} at period ({t1},{t1 + 1}) group {g} violates half-integer split"
                )
            cross_q[t1, g] = q_val

    # Identify and verify slack slots and exact penalty weights.
    P7 = int(penalty_weight)
    y_slots: List[Tuple[int, int]] = []
    s2_slots: List[Tuple[int, int]] = []
    for s in range(n_asset_slots, bsz):
        q0 = int(Q_blk[0][0, s])
        q1 = int(Q_blk[0][1, s])
        if q0 > 0 and q1 < 0:
            if q0 % (2 * P7) != 0 or q1 != -q0:
                raise ValueError(f"Cash slack slot {s} has non-exact penalty couplings q0={q0}, q1={q1}")
            y_slots.append((s, q0 // (2 * P7)))
        elif q0 > 0 and q1 > 0:
            if q0 % (2 * P7) != 0 or q1 != q0:
                raise ValueError(f"Budget slack slot {s} has non-exact penalty couplings q0={q0}, q1={q1}")
            s2_slots.append((s, q0 // (2 * P7)))
        else:
            raise ValueError(f"Unclassified slack slot {s} with q0={q0}, q1={q1}")

    _verify_power_of_two_weights(y_slots, "cash (y)")
    _verify_power_of_two_weights(s2_slots, "budget (s2)")

    y0_slot, y0_w = min(y_slots, key=lambda sw: sw[1])
    s20_slot, s20_w = min(s2_slots, key=lambda sw: sw[1])
    if y0_w != 1 or s20_w != 1:
        raise ValueError(f"Expected unit-weight base slack slots, got y0_w={y0_w}, s20_w={s20_w}")

    # s2 slack has zero non-penalty linear term, so lin_blk[0][s20_slot] == P7 * (1 - 2 * B_MAX) exactly.
    s20_lin = int(lin_blk[0][s20_slot])
    if s20_lin % P7 != 0:
        raise ValueError(f"Budget slack linear term {s20_lin} not divisible by P7={P7}")
    rem_b = 1 - (s20_lin // P7)
    if rem_b % 2 != 0 or rem_b <= 0:
        raise ValueError(f"Non-integral/non-positive B_MAX implied by s20_lin={s20_lin}")
    B_MAX = rem_b // 2

    # y slack may carry small integer interest rate y_rate (|y_rate| << P7), so round nearest multiple of P7.
    y0_lin = int(lin_blk[0][y0_slot])
    y0_pen_mult = int(round(y0_lin / P7))
    rem_c = 1 - y0_pen_mult
    if rem_c % 2 != 0 or rem_c <= 0:
        raise ValueError(f"Non-integral/non-positive C_CASH implied by y0_lin={y0_lin}")
    C_CASH = rem_c // 2

    ac2 = np.zeros(bsz, dtype=np.int64)
    ac3 = np.zeros(bsz, dtype=np.int64)
    for a in range(n_assets):
        for m in range(copies):
            ac2[2 * copies * a + 2 * m] = 1
            ac2[2 * copies * a + 2 * m + 1] = -1
            ac3[2 * copies * a + 2 * m] = 1
            ac3[2 * copies * a + 2 * m + 1] = 1
    for s, w in y_slots:
        ac2[s] = w
    for s, w in s2_slots:
        ac3[s] = w

    pen_lin_b = P7 * (ac2**2 - 2 * C_CASH * ac2 + ac3**2 - 2 * B_MAX * ac3)
    pen_Q_b = 2 * P7 * (np.outer(ac2, ac2) + np.outer(ac3, ac3))
    np.fill_diagonal(pen_Q_b, 0)
    np_off = int(offset) - T * P7 * (C_CASH**2 + B_MAX**2)

    # The closure test distinguishes quarter-unit gaps. Binary64 loses that
    # resolution at 2**51, including when the penalty offset is subtracted.
    if max(abs(offset), abs(np_off)) >= 2**51:
        raise ValueError("ObjectiveOffset exceeds binary64 quarter-unit precision")

    M_list: List[np.ndarray] = []
    c_list: List[np.ndarray] = []
    delta_list: List[float] = []
    y_rate: List[float] = []
    nonpen_lb = float(np_off) + float(cross_neg_sum)

    for t in range(T):
        nl_int = lin_blk[t] - pen_lin_b
        nQ_int = Q_blk[t] - pen_Q_b

        # Verify exact penalty cancellation (no residual >= P7/2).
        max_lin_res = int(np.max(np.abs(nl_int)))
        max_q_res = int(np.max(np.abs(nQ_int)))
        if max_lin_res >= P7 // 2 or max_q_res >= P7 // 2:
            raise ValueError(
                f"Period {t} penalty decomposition failed: max |nl|={max_lin_res}, max |nQ|={max_q_res} (P7={P7})"
            )

        # Verify budget slack (s2) exact independence: zero linear and zero quadratic residuals.
        for s, _ in s2_slots:
            if int(nl_int[s]) != 0:
                raise ValueError(f"Period {t} budget slack slot {s} has non-zero linear residual {int(nl_int[s])}")
            if np.any(nQ_int[s, :] != 0) or np.any(nQ_int[:, s] != 0):
                raise ValueError(f"Period {t} budget slack slot {s} has non-zero quadratic residual")

        # Verify cash slack (y) zero quadratic residuals and exact proportionality nl_int[s] == w * y_rate_t.
        yr_int = int(nl_int[y0_slot])
        for s, w in y_slots:
            if np.any(nQ_int[s, :] != 0) or np.any(nQ_int[:, s] != 0):
                raise ValueError(f"Period {t} cash slack slot {s} has non-zero quadratic residual")
            if int(nl_int[s]) != w * yr_int:
                raise ValueError(
                    f"Period {t} cash slack slot {s} (w={w}) violates proportionality: "
                    f"nl={int(nl_int[s])} != {w} * {yr_int}"
                )

        # Verify exact 3-unit twin symmetry across all copies m in {0, 1, 2} (vectorized).
        nl_g = nl_int[:n_asset_slots].reshape(n_assets, copies, 2).transpose(0, 2, 1).reshape(G, copies)
        if not np.all(nl_g == nl_g[:, :1]):
            bad_g = int(np.flatnonzero(np.any(nl_g != nl_g[:, :1], axis=1))[0])
            raise ValueError(
                f"Period {t} group {bad_g} violates linear twin symmetry: {nl_g[bad_g].tolist()}"
            )

        Q4 = (
            nQ_int[:n_asset_slots, :n_asset_slots]
            .reshape(n_assets, copies, 2, n_assets, copies, 2)
            .transpose(0, 2, 1, 3, 5, 4)
            .reshape(G, copies, G, copies)
        )
        # Intra-group quadratic symmetry: for every g, all m1 != m2 equal Q4[g, 0, g, 1] (and diagonal is 0).
        g_idx = np.arange(G)
        Q_diag_blocks = Q4[g_idx, :, g_idx, :]  # shape (G, copies, copies)
        copy_diag = np.eye(copies, dtype=bool)
        if not np.all(Q_diag_blocks[:, copy_diag] == 0):
            raise ValueError(f"Period {t} has non-zero diagonal entry in non-penalty Q block")
        off_mask = ~copy_diag
        ref_intra = Q_diag_blocks[:, 0, 1][:, None]
        if not np.all(Q_diag_blocks[:, off_mask] == ref_intra):
            bad_g = int(np.flatnonzero(np.any(Q_diag_blocks[:, off_mask] != ref_intra, axis=1))[0])
            raise ValueError(
                f"Period {t} group {bad_g} violates intra-group quadratic twin symmetry: "
                f"{Q_diag_blocks[bad_g][off_mask].tolist()}"
            )
        # Inter-group quadratic symmetry: for every g != h, all (m1, m2) equal Q4[g, 0, h, 0].
        Q_ref = Q4[:, :1, :, :1]  # shape (G, 1, G, 1)
        inter_mismatch = Q4 != Q_ref
        inter_mismatch[g_idx, :, g_idx, :] = False
        if np.any(inter_mismatch):
            bad_gh = np.argwhere(np.any(inter_mismatch, axis=(1, 3)))[0]
            bg, bh = int(bad_gh[0]), int(bad_gh[1])
            raise ValueError(
                f"Period {t} group pair ({bg}, {bh}) violates inter-group quadratic twin symmetry: "
                f"{Q4[bg, :, bh, :].reshape(-1).tolist()}"
            )

        nl = nl_int.astype(np.float64)
        nQ = nQ_int.astype(np.float64)
        H = 0.5 * nQ.copy()
        d_blk = np.zeros(bsz, dtype=np.float64)
        for a in range(n_assets):
            for par in (0, 1):
                qself = nQ[2 * copies * a + par, 2 * copies * a + 2 + par]
                for m in range(copies):
                    d_blk[2 * copies * a + 2 * m + par] = 0.5 * qself
        np.fill_diagonal(H, d_blk)
        me_H = float(eigvalsh(H)[0])
        nonpen_lb += min(0.0, me_H) * bsz + float(np.sum(np.minimum(0.0, nl - d_blk)))

        yr = float(yr_int)
        y_rate.append(yr)
        M = np.zeros((G, G), dtype=np.float64)
        ct = np.zeros(G, dtype=np.float64)
        for g in range(G):
            a, par = g // 2, g % 2
            u0 = 2 * copies * a + par
            u1 = 2 * copies * a + 2 + par
            qself = float(nQ[u0, u1])
            M[g, g] = qself
            ct[g] = float(nl[u0]) - 0.5 * qself + yr * (-1.0 if par == 0 else +1.0)
            if t > 0:
                ct[g] += 0.5 * float(cross_q[t - 1, g])
            if t + 1 < T:
                ct[g] += 0.5 * float(cross_q[t, g])
            for h_idx in range(g + 1, G):
                ah, parh = h_idx // 2, h_idx % 2
                qgh = float(nQ[u0, 2 * copies * ah + parh])
                M[g, h_idx] = qgh
                M[h_idx, g] = qgh
        ev = float(eigvalsh(M)[0])
        delta = (max(0.0, -ev) + 1e-3) if ev < 1e-3 else 0.0
        if delta > 0.0:
            M = M + delta * np.eye(G)
        M_list.append(M)
        c_list.append(ct)
        delta_list.append(delta)

    infeas_lb = nonpen_lb + P7
    const_term = float(np_off) + sum(yr * C_CASH for yr in y_rate)

    return VerifiedA050Instance(
        n=n,
        T=T,
        bsz=bsz,
        G=G,
        offset=offset,
        np_off=np_off,
        P7=P7,
        C_CASH=C_CASH,
        B_MAX=B_MAX,
        lin=lin,
        edges=edges,
        blocks=blocks,
        y_slots=y_slots,
        s2_slots=s2_slots,
        cross_q=cross_q,
        cross_neg_sum=cross_neg_sum,
        M_list=M_list,
        c_list=c_list,
        delta_list=delta_list,
        y_rate=y_rate,
        infeas_lb=infeas_lb,
        const_term=const_term,
    )


def resolve_qs_path(qoblib_root: str, rel: str) -> str:
    """Resolve a portfolio .qs.xz path, supporting both legacy decimal and live scientific names."""
    base_dir = os.path.join(qoblib_root, "06-portfolio", "models", "unconstrained_quadratic_optimization", "qs_files")
    direct = os.path.join(base_dir, rel)
    if os.path.isfile(direct):
        return direct
    # Map decimal lambda suffix (e.g. _l0.00001.qs.xz) to scientific (e.g. _l1e-5.qs.xz) or vice versa.
    replacements = [
        ("_l0.000001.qs.xz", "_l1e-6.qs.xz"),
        ("_l0.00001.qs.xz", "_l1e-5.qs.xz"),
        ("_l0.00005.qs.xz", "_l5e-5.qs.xz"),
        ("_l0.0001.qs.xz", "_l1e-4.qs.xz"),
        ("_l0.0005.qs.xz", "_l5e-4.qs.xz"),
        ("_l0.001.qs.xz", "_l1e-3.qs.xz"),
        ("_l0.01.qs.xz", "_l1e-2.qs.xz"),
    ]
    for old_s, new_s in replacements:
        if rel.endswith(old_s):
            alt = os.path.join(base_dir, rel[: -len(old_s)] + new_s)
            if os.path.isfile(alt):
                return alt
        if rel.endswith(new_s):
            alt = os.path.join(base_dir, rel[: -len(new_s)] + old_s)
            if os.path.isfile(alt):
                return alt
    raise FileNotFoundError(f"Portfolio QUBO file not found under {base_dir}: {rel}")
