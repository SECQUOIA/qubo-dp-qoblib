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

    @testset "rounded spin conversions keep the original objective" begin
        native = model_tuple(Exact[2^53, 1], Dict{Tuple{Int,Int},Exact}(), 1.0, Exact(0), :min, :spin)
        @test native.input_exact
        braw = exact_bool_tuple(native)
        @test !braw.input_exact
        @test braw.offset_exact == -2^53 - 1
        prep = (scale = 1.0, offset = braw.offset, residual_exact = braw.input_exact, t_prep = 0.0)
        record = build_empty_residual_record(native, prep, [0, 0], true)
        @test record["obj_verified_str"] == string(braw.offset_exact)
        @test !record["exact_int"] && !record["residual_exact"]
        @test record["status"] == "NUMERICAL"
        @test record["lb"] === nothing && record["lb_dp"] === nothing
        @test is_complete_mode(record)
    end

    @testset "rounded DP and numerical VE retain candidates without bounds" begin
        for (status, exact, expected) in (("OPTIMAL_EXACT_VE", false, "NUMERICAL"),
                                          ("NUMERICAL", true, "NUMERICAL"),
                                          ("TIME_LIMIT", false, "TIME_LIMIT"))
            response = IOBuffer("""{"status":"$status","obj":-1,"lb":-1,"x":"11"}""")
            result = run_dp_call(IOBuffer(), response, 2, [-1.0, -1.0], Dict((1,2)=>1.0),
                                 1.0, 0.0, :min, 8, 8, 8, 100, 6.0; residual_exact = exact)
            @test result["status"] == expected
            @test result["lb"] === nothing && result["lb_dp"] === nothing
            @test result["x_res"] == [1, 1] && result["obj_dp"] == -1.0
        end
    end

    @testset "native bound conversion rounds outward" begin
        partial = IOBuffer("""{"status":"MEM_LIMIT","obj":-9007199254740994,"lb":-9007199254740998,"x":"111"}""")
        candidate = run_dp_call(IOBuffer(), partial, 3, [-2.0^53, -3.0, -1.0],
                                Dict{Tuple{Int,Int},Float64}(), 1.0, 2.0^53 + 4, :min, 0, 0, 0, 0, 6.0)
        @test candidate["obj_dp"] == 0
        @test candidate["lb_dp"] <= 0
        for sense in (:min, :max)
            dir = sense == :min ? 1 : -1
            reply = IOBuffer("""{"status":"OPTIMAL_TRIVIAL","obj":-1,"lb":-1,"x":"1"}""")
            r = run_dp_call(IOBuffer(), reply, 1, [-1.0 * dir], Dict{Tuple{Int,Int},Float64}(),
                            3.0, -dir * 2.0^53, sense, 22, 48, 10, 1000, 6.0)
            optimum = -3 * (big(2)^53 + 1)
            @test dir * Exact(r["lb_dp"]) <= optimum <= dir * Exact(r["obj_dp"])
        end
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
        @test m_ok["status"] == "OPTIMAL_PREPROCESSED"
        @test m_ok["obj_dp"] == 4.0
        @test m_ok["obj_verified"] == 4.0
        @test m_ok["verify_diff"] == 0.0
        @test m_ok["verify_diff_exact"] == 0.0
        @test m_ok["exact_int"] == true

        # Perturbed prep.offset = 2.5 => prep.scale * prep.offset = 5.0 != 4.0 (rounded residual)
        prep_bad = (scale = 2.0, offset = 2.5, residual_exact = false, t_prep = 0.01)
        m_bad = build_empty_residual_record(native, prep_bad, [1, 0], false)
        @test m_bad["status"] == "VERIFY_FAILED_PREPROCESSED"
        @test m_bad["obj_dp"] == 5.0
        @test m_bad["obj_verified"] == 4.0
        @test m_bad["verify_diff"] == 1.0
        @test m_bad["verify_diff_exact"] == 1.0
        @test m_bad["exact_int"] == false

        # Perturbed prep.offset = 2.5 with residual_exact=true must ALSO fail verification (never OPTIMAL_PREPROCESSED!)
        prep_bad_exact = (scale = 2.0, offset = 2.5, residual_exact = true, t_prep = 0.01)
        m_bad_exact = build_empty_residual_record(native, prep_bad_exact, [1, 0], true)
        @test m_bad_exact["status"] == "VERIFY_FAILED_PREPROCESSED"
        @test m_bad_exact["verify_diff_exact"] == 1.0
        @test m_bad_exact["exact_int"] == false

        # Tiny sub-Float64-ULP exact mismatch (2^53 vs 2^53 + 1) when residual_exact=true must fail exact check!
        native_big = (
            n = 1,
            L_exact = Exact[BigInt(2)^53 + 1],
            Q_exact = Dict{Tuple{Int,Int}, Exact}(),
            scale_exact = Exact(1),
            offset_exact = Exact(0),
            domain = :bool,
        )
        prep_ulp = (scale = 1.0, offset = Float64(BigInt(2)^53), residual_exact = true, t_prep = 0.01)
        m_ulp = build_empty_residual_record(native_big, prep_ulp, [1], true)
        @test m_ulp["status"] == "VERIFY_FAILED_PREPROCESSED"
        @test m_ulp["verify_diff_exact"] == 1.0
        @test m_ulp["exact_int"] == false
    end

    @testset "legacy width zero and nullable solver bounds" begin
        function request_header(ve, fw, wb, states)
            request = IOBuffer()
            response = IOBuffer("""{"status":"TIME_LIMIT","obj":-1,"lb":null,"x":"11"}""")
            result = run_dp_call(request, response, 2, [-1.0, -1.0], Dict((1,2)=>1.0),
                                 1.0, 0.0, :min, ve, fw, wb, states, 6.0)
            @test result["lb_dp"] === nothing
            @test result["x_res"] == [1, 1]
            return readline(seekstart(request))
        end
        @test request_header(0, 0, 10, 50) == "PROBLEM 2 1 1 0 0 10 50 6.0"
        @test request_header(-1, 0, 0, 0) == "PROBLEM 2 1 1 -1 0 -1 0 6.0"
        @test request_header(0, 0, 0, 0) == "PROBLEM_BUDGET 2 1 1 0 6.0"
    end

    @testset "resume retries failures and repairs interrupted appends" begin
        mktempdir() do td
            p = joinpath(td, "resume.jsonl")
            modes = Dict(k => Dict{String, Any}("status" => "NUMERICAL", "obj_verified" => 1.0,
                                                "obj_dp" => 1.0, "verify_diff" => 0.0)
                         for k in ("raw", "strong", "weak"))
            record(id) = JSON.json(Dict{String,Any}("instance_id" => id, modes...))
            open(p, "w") do io
                println(io, record(10))
                println(io, """{"instance_id":20,"status":"ERROR_WORKER","error":"timeout"}""")
                println(io, """{"instance_id":30,"status":"ERROR_WORKER","error":"first_fail"}""")
                println(io, """{"instance_id":40,"raw":{"status":"OPTIMAL_EXACT_VE"}}""")
                println(io, """{"instance_id":50,"raw":{},"weak":{},"strong":{}}""")
                for bad in (1.0, -1.0, "bad", nothing)
                    modes["weak"]["verify_diff"] = bad
                    println(io, record(60))
                end
                modes["weak"]["verify_diff"] = 0.0
                modes["weak"]["obj_dp"] = 2.0
                println(io, record(70))
                modes["weak"]["obj_dp"] = 1.0
                print(io, record(30))
            end
            @test load_completed_instance_ids(p) == Set([10, 30])
            @test endswith(read(p, String), '\n')
            open(io -> print(io, "{\"instance_id\":"), p, "a")
            @test load_completed_instance_ids(p) == Set([10, 30])
            open(io -> println(io, record(20)), p, "a")
            @test load_completed_instance_ids(p) == Set([10, 20, 30])
            @test all(line -> JSON.parse(line) isa AbstractDict, readlines(p))
        end
    end

    # Optional live check against local archive.h5 for real instance 8610 (g002552.txt) when QUBOLIB_H5_PATH is set
    h5_path = get(ENV, "QUBOLIB_H5_PATH", "")
    if !isempty(h5_path) && isfile(h5_path)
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
