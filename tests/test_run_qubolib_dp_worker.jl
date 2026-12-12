#!/usr/bin/env julia
using Test

include(joinpath(@__DIR__, "..", "src", "julia", "run_qubolib_dp_worker.jl"))

@testset "Issue #3: run_qubolib_dp_worker.jl soundness" begin
    @testset "exact_float validates round-trip precision" begin
        @test exact_float(0.0) == 0.0
        @test exact_float(0.5) == 0.5
        @test exact_float(Exact(3, 4)) == 0.75
        @test exact_float(BigInt(2)^53) == Float64(BigInt(2)^53)
        # 2^53 + 1 cannot round-trip exactly through Float64
        @test_throws ErrorException exact_float(BigInt(2)^53 + 1)
        # 1//3 cannot round-trip exactly through Float64
        @test_throws ErrorException exact_float(Exact(1, 3))
        @test_throws ErrorException exact_float(Inf)
        @test_throws ErrorException exact_float(NaN)
    end

    @testset "find_exact_int_scale uses exact Rational{BigInt} arithmetic" begin
        # Exact integer coefficients
        r1 = find_exact_int_scale([1.0, -3.0, 0.0], Dict((1, 2) => 4.0))
        @test r1.exact_int == true
        @test r1.approx_decimal_rounded == false
        @test r1.scale == 1

        # Exact dyadic rational coefficients (exact scale = 4)
        r2 = find_exact_int_scale([0.25, -0.5, 1.75], Dict((1, 2) => -0.75))
        @test r2.exact_int == true
        @test r2.approx_decimal_rounded == false
        @test r2.scale == 4

        # Large fractional value |Sc| >= 5e8 that fooled the old 1e-9 * |Sc| test
        r_big = find_exact_int_scale([500_000_000.3333333, -1.0], Dict((1, 2) => 2.0))
        @test r_big.exact_int == false
        @test r_big.approx_decimal_rounded == false
        # Even with opt-in approx decimal mode, 500_000_000.3333333 is NOT near an integer
        r_big_approx = find_exact_int_scale([500_000_000.3333333, -1.0], Dict((1, 2) => 2.0); allow_approx_decimal = true)
        @test r_big_approx.exact_int == false
        @test r_big_approx.approx_decimal_rounded == false
        # And 50_000_000_000.4 (|c| = 5e10, S=1 only since 10*c > 1e11) must also fail approx mode
        r_huge_frac = find_exact_int_scale([50_000_000_000.4, -1.0], Dict((1, 2) => 2.0); allow_approx_decimal = true)
        @test r_huge_frac.exact_int == false
        @test r_huge_frac.approx_decimal_rounded == false

        # Decimal float like g002552 (146.011104): binary64 value is NOT exact at S=1e6
        r_dec = find_exact_int_scale([146.011104, 129.787648], Dict((1, 2) => -16.223456))
        @test r_dec.exact_int == false
        @test r_dec.approx_decimal_rounded == false

        # Opt-in approximate decimal rounding is explicitly separated from exact_int
        r_dec_opt = find_exact_int_scale([146.011104, 129.787648], Dict((1, 2) => -16.223456); allow_approx_decimal = true)
        @test r_dec_opt.exact_int == false
        @test r_dec_opt.approx_decimal_rounded == true
        @test r_dec_opt.scale == 1_000_000
    end

    @testset "empty-residual verify_diff compares v_exact against prep.scale * prep.offset" begin
        native = (
            n = 2,
            L_exact = Exact[-3, 2],
            Q_exact = Dict((1, 2) => Exact(1)),
            scale_exact = Exact(2),
            offset_exact = Exact(5),
            domain = :bool,
        )
        # x_orig = [1, 0] => acc = 5 - 3 = 2 => v_exact = 2 * 2 = 4
        prep_ok = (scale = 2.0, offset = 2.0, residual_exact = true, t_prep = 0.01)
        m_ok = build_empty_residual_record(native, prep_ok, [1, 0], true)
        @test m_ok["obj_dp"] == 4.0
        @test m_ok["obj_verified"] == 4.0
        @test m_ok["verify_diff"] == 0.0
        @test m_ok["verify_diff_exact"] == 0.0
        @test m_ok["exact_int"] == true

        # Perturbed prep.offset = 2.5 => prep.scale * prep.offset = 5.0 != 4.0
        prep_bad = (scale = 2.0, offset = 2.5, residual_exact = false, t_prep = 0.01)
        m_bad = build_empty_residual_record(native, prep_bad, [1, 0], false)
        @test m_bad["obj_dp"] == 5.0
        @test m_bad["obj_verified"] == 4.0
        @test m_bad["verify_diff"] == 1.0
        @test m_bad["verify_diff_exact"] == 1.0
        @test m_bad["exact_int"] == false
    end

    # Optional live check against local archive.h5 for real instance 8610 (g002552.txt)
    h5_path = "/home/bernalde/.julia/artifacts/db23630c10bf992c60033093eb46067fad78ccaa/archive.h5"
    if isfile(h5_path)
        @testset "real g002552.txt (instance 8610) from archive.h5" begin
            h5open(h5_path, "r") do h5
                native = read_native_tuple(h5, 8610)
                braw = exact_bool_tuple(native)
                sc = find_exact_int_scale(braw.L_exact, braw.Q_exact)
                @test sc.exact_int == false
                @test sc.approx_decimal_rounded == false
            end
        end
    end
end
