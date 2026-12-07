# Extended QOBLIB `06-portfolio` Experiment (`a003`–`a005`, `a200`, `a400`)

This branch (`exp/portfolio-a003-a400-csv`) extends our exact Twin-Count Layered DP and 6x-sparser explicit-$v_t$ Net-Position Spectral-Shift OA-MILP directly to the 224 QOBLIB `06-portfolio` instances that do not ship pre-built `.qs.xz` QUBOs (`96` `a003`/`a004`/`a005`, `64` `a200`, and `64` `a400`), reading `stock_prices.txt[.gz]` and `covariance_matrices.txt[.gz]` directly with exact Zimpl round-half-away-from-zero arithmetic.

## Bit-Exact Verification

- **Raw-CSV loader verification:** Reproduces all `64/64` shipped `a010` QUBO exact optima bit-for-bit (`0` mismatches) and matches `a050_t10_orig_b020_l1e-05` (`-478,956`, `6.06 s`, `check_portfolio` exit code `0`).
- **Rust checker verification:** All `224/224` generated canonical `.sol` witnesses under `witnesses/qoblib_extended/06-portfolio/` pass QOBLIB's official `check_portfolio` with exit code `0`.
- **Dual-bound audit vs. community PR `#105`:** Across all `191` instances with finite dual lower bounds, `our_LB <= PR105_UB` holds on `191/191` (`0` violations), and all `112/112` instances proved optimal in PR `#105` match our exact integer optima bit-for-bit.

## Results Summary (`results/portfolio_all_sizes_224.json`)

| Family | Count | Proved Optimal | PR `#105` Proved | New Proofs Over PR `#105` | Strict Primal Wins vs. PR `#105` | Notes |
|---|---:|---:|---:|---:|---:|---|
| `a003` (`b003`) | 32 | **32/32** | 32/32 | 0 | 0 (32 ties) | Exact Twin-Count DP (`|S| = 84`); all 96 `a003`–`a005` finish in `0.33 s` total |
| `a004` (`b004`) | 32 | **32/32** | 32/32 | 0 | 0 (32 ties) | Exact Twin-Count DP (`|S| = 487`) |
| `a005` (`b004`) | 32 | **32/32** | 32/32 | 0 | 0 (32 ties) | Exact Twin-Count DP (`|S| = 991`) |
| `a200` `l=0` (`b050`) | 8 | **8/8** | 8/8 | 0 | 0 (8 ties) | Exact linear MILP (`2.0–5.0 s` each) |
| `a200` `l=1e-6` (`b050`) | 8 | **8/8** | 0/8 | **8** | **2** (`+367`, `+117`) | All 8 certified optimal in `4.0–112.0 s` |
| `a200` `l=1e-5..1e-2` | 48 | 0/48 | 0/48 | 0 | **1** (`+216,100` on `l1e-4`) | Valid dual lower bounds on `48/48`; `l1e-5` gaps `0.03%–0.25%` |
| `a400` `l=0` (`b100`) | 8 | **8/8** | 8/8 | 0 | 0 (8 ties) | Exact linear MILP (`6.2–14.6 s` each) |
| `a400` `l=1e-6..1e-2` | 56 | 0/56 | 0/56 | 0 | **1** (`+1,601` on `l1e-6`) | `l1e-6` dual bounds within `0.004%–0.29%`; `l>=5e-5` timed out under `18 s` cap |
| **Total** | **224** | **120/224** | **112/224** | **8** | **4** | **224/224 `check_portfolio` OK (`0` errors)** |

## Newly Certified 200-Asset Optima (`8/8` `a200` `l=1e-6`)

| Instance | Exact Optimum | HiGHS Dual LB | Runtime (s) | PR `#105` Primal | Delta vs. PR `#105` |
|---|---:|---:|---:|---:|---:|
| `po_a200_t10_orig_b050_l1e-6` | `-1,347,715` | `-1,347,715.00` | 48.3 | `-1,347,715` | 0 (newly proved) |
| `po_a200_t10_s00_b050_l1e-6` | `-1,536,118` | `-1,536,118.00` | 4.0 | `-1,536,118` | 0 (newly proved) |
| `po_a200_t10_s01_b050_l1e-6` | `-1,468,396` | `-1,468,396.00` | 13.5 | `-1,468,396` | 0 (newly proved) |
| `po_a200_t10_s02_b050_l1e-6` | `-1,430,705` | `-1,430,705.00` | 16.8 | `-1,430,338` | **-367 (new BKV + proved)** |
| `po_a200_t15_orig_b050_l1e-6` | `-2,074,025` | `-2,074,025.00` | 112.0 | `-2,074,025` | 0 (newly proved) |
| `po_a200_t15_s00_b050_l1e-6` | `-2,352,147` | `-2,352,147.00` | 18.0 | `-2,352,147` | 0 (newly proved) |
| `po_a200_t15_s01_b050_l1e-6` | `-2,183,345` | `-2,183,345.00` | 46.7 | `-2,183,345` | 0 (newly proved) |
| `po_a200_t15_s02_b050_l1e-6` | `-2,174,805` | `-2,174,805.19` | 38.3 | `-2,174,688` | **-117 (new BKV + proved)** |

## Additional Strict Primal Improvements Over PR `#105`

- `po_a200_t10_orig_b050_l1e-4`: `-1,010,268` vs. `-794,168` (`216,100` better; dual LB `-1,049,259.86`).
- `po_a400_t10_orig_b100_l1e-6`: `-2,665,175` vs. `-2,663,574` (`1,601` better; dual LB `-2,668,783.49`, `0.14%` gap).
