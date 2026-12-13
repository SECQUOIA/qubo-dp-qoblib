#!/usr/bin/env julia
# run_qubolib_dp_worker.jl
# Self-contained worker that reads frozen QUBOLib instances from archive.h5 (read-only),
# runs Raw, QUBOPreprocessing Strong (:budgeted, 5s), and Weak (:budgeted, 5s),
# solves each via persistent qubo_dp_unified C++ engine, reconstructs solutions to original
# variables, verifies exact original objective in Rational{BigInt}, and appends JSONL records.

using HDF5
using JSON
using Printf
import QUBOTools
import QUBOPreprocessing

const Exact = Rational{BigInt}

function exact_float(x::Real)
    v = Float64(x)
    isfinite(v) || error("Non-finite float: $x")
    Exact(v) == Exact(x) || error("Inexact Float64 conversion: $x -> $v")
    return v
end

# Keep rational coefficients for objective verification and integer scaling.
# The Float64 preprocessing copy may round a sum of native or spin terms.
function model_tuple(linear, quad, scale, offset, sense, domain; input_exact = true)
    function to_float(q)
        v = Float64(q)
        isfinite(v) || error("Non-finite model coefficient: $q")
        input_exact &= Exact(v) == q
        return v
    end
    L = Float64[to_float(q) for q in linear]
    Q = Dict{Tuple{Int, Int}, Float64}(p => to_float(q) for (p, q) in quad if q != 0)
    offset_f = to_float(offset)
    return (
        n = length(linear), L = L, Q = Q, scale = scale, offset = offset_f,
        L_exact = linear, Q_exact = quad, scale_exact = Exact(scale), offset_exact = offset,
        sense = sense, domain = domain, input_exact = input_exact,
    )
end

function read_native_tuple(h5::HDF5.File, instance_id::Int)
    fg = h5["instances/$(instance_id)/model/form"]
    n = Int(read(fg["dimension"]))
    sense = Symbol(read(fg["sense"]))
    domain = Symbol(read(fg["domain"]))
    scale = exact_float(read(fg["scale"]))
    offset = Exact(read(fg["offset"]))
    linear = fill(Exact(0), n)
    li = read(fg["linear/i"])
    lv = read(fg["linear/v"])
    for k in eachindex(li)
        linear[Int(li[k])] += Exact(lv[k])
    end
    qi = read(fg["quadratic/i"])
    qj = read(fg["quadratic/j"])
    qv = read(fg["quadratic/v"])
    quad = Dict{Tuple{Int, Int}, Exact}()
    for k in eachindex(qi)
        u, v = Int(qi[k]), Int(qj[k])
        q = Exact(qv[k])
        if u == v
            if domain == :spin
                offset += q
            else
                linear[u] += q
            end
        else
            pair = u < v ? (u, v) : (v, u)
            quad[pair] = get(quad, pair, Exact(0)) + q
        end
    end
    return model_tuple(linear, quad, scale, offset, sense, domain)
end

function exact_bool_tuple(raw)
    raw.domain == :bool && return raw
    linear = Exact[2 * q for q in raw.L_exact]
    offset = raw.offset_exact - sum(raw.L_exact; init = Exact(0))
    quad = Dict{Tuple{Int, Int}, Exact}()
    for ((u, v), q) in raw.Q_exact
        q == 0 && continue
        linear[u] -= 2 * q
        linear[v] -= 2 * q
        offset += q
        quad[(u, v)] = 4 * q
    end
    return model_tuple(linear, quad, raw.scale, offset, raw.sense, :bool; input_exact = raw.input_exact)
end

function eval_native_exact(native, x_bool::Vector{Int})
    acc = native.offset_exact
    is_spin = (native.domain == :spin)
    @inbounds for i in 1:native.n
        xi = is_spin ? (2 * x_bool[i] - 1) : x_bool[i]
        xi == 0 && continue
        acc += native.L_exact[i] * xi
    end
    for ((u, v), q) in native.Q_exact
        xu = is_spin ? (2 * x_bool[u] - 1) : x_bool[u]
        xv = is_spin ? (2 * x_bool[v] - 1) : x_bool[v]
        p = xu * xv
        p == 0 && continue
        acc += q * p
    end
    return native.scale_exact * acc
end

function build_qt_model(braw)
    n = braw.n
    lf = QUBOTools.DenseLinearForm{Float64}(copy(braw.L))
    qf = QUBOTools.DictQuadraticForm{Float64}(copy(braw.Q))
    vm = QUBOTools.VariableMap{Int}(Dict(i => i for i in 1:n), collect(1:n))
    f = QUBOTools.Form{Float64}(n, lf, qf, braw.scale, braw.offset; sense = braw.sense, domain = :bool)
    return QUBOTools.Model{Int, Float64, Int}(vm, f)
end

# Exact Rational{BigInt} integrality check: finds the smallest exact integer multiplier S
# such that every nonzero coefficient in (L, Q) satisfies denominator(r * S) == 1 and
# max |r * S| <= max_scaled (safe inside Int64 and i128 * WMB_SCALE without rounding).
# Approximate decimal scaling is strictly separated under `allow_approx_decimal` and never
# tagged `exact_int = true`.
function find_exact_int_scale(
    L::AbstractVector{<:Real},
    Q::AbstractDict{Tuple{Int, Int}, <:Real};
    max_scaled::BigInt = BigInt(10)^11,
    allow_approx_decimal::Bool = false,
    approx_abs_tol::Float64 = 1.0e-9,
)
    max_abs = Exact(0)
    for v in L
        r = Exact(v)
        a = abs(r)
        a > max_abs && (max_abs = a)
    end
    for (_, v) in Q
        r = Exact(v)
        a = abs(r)
        a > max_abs && (max_abs = a)
    end
    if max_abs == 0
        return (exact_int = true, approx_decimal_rounded = false, scale = Int64(1))
    end

    # Exact LCM of denominators in Rational{BigInt}
    S = BigInt(1)
    exact_ok = true
    for v in L
        v == 0 && continue
        r = Exact(v)
        S = lcm(S, denominator(r))
        if S > max_scaled || max_abs * S > max_scaled
            exact_ok = false
            break
        end
    end
    if exact_ok
        for (_, v) in Q
            v == 0 && continue
            r = Exact(v)
            S = lcm(S, denominator(r))
            if S > max_scaled || max_abs * S > max_scaled
                exact_ok = false
                break
            end
        end
    end
    if exact_ok
        return (exact_int = true, approx_decimal_rounded = false, scale = Int64(S))
    end

    if allow_approx_decimal
        max_abs_f = Float64(max_abs)
        for dec_S in (1, 10, 100, 1000, 10000, 100000, 1000000)
            if max_abs_f * dec_S > Float64(max_scaled)
                break
            end
            ok = true
            for v in L
                vf = Float64(v)
                vf == 0.0 && continue
                sv = vf * dec_S
                tol = max(approx_abs_tol, 64.0 * eps(abs(sv)))
                if abs(sv - round(sv)) > tol
                    ok = false; break
                end
            end
            ok || continue
            for (_, v) in Q
                vf = Float64(v)
                vf == 0.0 && continue
                sv = vf * dec_S
                tol = max(approx_abs_tol, 64.0 * eps(abs(sv)))
                if abs(sv - round(sv)) > tol
                    ok = false; break
                end
            end
            if ok
                return (exact_int = false, approx_decimal_rounded = true, scale = Int64(dec_S))
            end
        end
    end

    return (exact_int = false, approx_decimal_rounded = false, scale = Int64(1))
end

# The solver always minimizes. Its lower bound becomes an upper bound
# for a native maximization problem, including when scale is negative.
function outward_float(value::Exact, upper::Bool)
    v = Float64(value)
    isfinite(v) || error("Objective outside Float64 range")
    if upper
        return Exact(v) < value ? nextfloat(v) : v
    end
    return Exact(v) > value ? prevfloat(v) : v
end

function mark_precision!(result, residual_exact)
    result["residual_exact"] = residual_exact
    if !residual_exact || result["status"] == "NUMERICAL" || startswith(result["status"], "VERIFY_FAILED")
        # A bound or optimum on rounded coefficients need not hold on the native model.
        startswith(result["status"], "OPTIMAL") && (result["status"] = "NUMERICAL")
        result["lb"] = nothing
        result["lb_dp"] = nothing
    end
    return result
end

function run_dp_call(
    dp_in, dp_out,
    n::Int,
    L::Vector{Float64},
    Q::Dict{Tuple{Int, Int}, Float64},
    scale::Float64,
    offset::Float64,
    sense::Symbol,
    ve_max_w::Int,
    pruned_max_fw::Int,
    wmb_wb::Int,
    max_states::Int,
    time_limit_s::Float64;
    L_exact::Union{Nothing, Vector{Exact}} = nothing,
    Q_exact::Union{Nothing, Dict{Tuple{Int, Int}, Exact}} = nothing,
    residual_exact::Bool = true,
    allow_approx_decimal::Bool = false,
)
    sgn = (sense == :min ? 1 : -1)
    dir = (sgn * scale >= 0.0 ? 1 : -1)
    if scale == 0.0 || n == 0
        val = Exact(scale) * Exact(offset)
        return mark_precision!(Dict{String, Any}(
            "status" => (n == 0 ? "OPTIMAL_EMPTY" : "OPTIMAL_TRIVIAL"),
            "n" => n, "m" => 0, "n_comp" => 0, "n_iso" => n, "max_comp_n" => 0,
            "dg" => 0, "md_w" => 0, "mf_w" => 0, "fw" => 0, "is_thin" => false,
            "zero_field" => true, "ve_comps" => 0, "dense_comps" => 0, "pruned_comps" => 0,
            "bound_comps" => 0, "skip_comps" => 0, "peak_states" => 0,
            "dp_s" => 0.0, "wmb_s" => 0.0, "exact_int" => true,
            "hit_mem_limit" => false, "hit_time_limit" => false,
            "used_disk_ckpt" => false, "used_wide_key" => false,
            "time_limit_s" => time_limit_s,
            "approx_decimal_rounded" => false,
            "obj_dp" => outward_float(val, sense == :min), "lb_dp" => outward_float(val, sense == :max), "x_res" => zeros(Int, n),
        ), residual_exact)
    end

    L_src = L_exact === nothing ? Exact[Exact(v) for v in L] : L_exact
    Q_src = Q_exact === nothing ? Dict{Tuple{Int, Int}, Exact}(p => Exact(v) for (p, v) in Q if v != 0.0) : Q_exact

    sc_info = find_exact_int_scale(L_src, Q_src; allow_approx_decimal = allow_approx_decimal)
    is_exact_int = sc_info.exact_int
    approx_decimal_rounded = sc_info.approx_decimal_rounded
    S = sc_info.scale
    send_as_int = is_exact_int || approx_decimal_rounded

    # Count nonzero edges
    edges_nz = Tuple{Int, Int, Exact}[]
    sizehint!(edges_nz, length(Q_src))
    for ((u, v), w) in Q_src
        w == 0 && continue
        push!(edges_nz, (u - 1, v - 1, Exact(dir) * w))
    end
    m = length(edges_nz)

    # Four zeros request auto budgeting. In a mixed legacy header a zero
    # VE or frontier width is an explicit ceiling. Negative widths mean auto.
    if ve_max_w == 0 && pruned_max_fw == 0 && wmb_wb == 0 && max_states == 0
        println(dp_in, "PROBLEM_BUDGET $n $m $(send_as_int ? 1 : 0) 0 $time_limit_s")
    else
        wb_arg = wmb_wb <= 0 ? -1 : wmb_wb
        ms_arg = max_states <= 0 ? 0 : max_states
        println(dp_in, "PROBLEM $n $m $(send_as_int ? 1 : 0) $ve_max_w $pruned_max_fw $wb_arg $ms_arg $time_limit_s")
    end
    if is_exact_int
        for i in 1:n
            i > 1 && write(dp_in, ' ')
            sv = Exact(dir) * L_src[i] * BigInt(S)
            denominator(sv) == 1 || error("Expected exact integer scaled linear coeff, got $sv")
            print(dp_in, Int64(numerator(sv)))
        end
        write(dp_in, '\n')
        for (u, v, w) in edges_nz
            sv = w * BigInt(S)
            denominator(sv) == 1 || error("Expected exact integer scaled quadratic coeff, got $sv")
            println(dp_in, u, ' ', v, ' ', Int64(numerator(sv)))
        end
    elseif approx_decimal_rounded
        for i in 1:n
            i > 1 && write(dp_in, ' ')
            print(dp_in, Int64(round(Float64(Exact(dir) * L_src[i]) * S)))
        end
        write(dp_in, '\n')
        for (u, v, w) in edges_nz
            println(dp_in, u, ' ', v, ' ', Int64(round(Float64(w) * S)))
        end
    else
        for i in 1:n
            i > 1 && write(dp_in, ' ')
            @printf(dp_in, "%.17g", Float64(Exact(dir) * L_src[i]))
        end
        write(dp_in, '\n')
        for (u, v, w) in edges_nz
            @printf(dp_in, "%d %d %.17g\n", u, v, Float64(w))
        end
    end
    flush(dp_in)

    line = readline(dp_out)
    isempty(line) && error("C++ DP worker returned empty line")
    res = JSON.parse(line)
    startswith(res["status"], "ERROR") && error("C++ DP worker returned $(res["status"])")

    # Convert back to original (scale, offset, sense) objective units
    native_value(y) = Exact(scale) * (Exact(offset) + dir * Exact(y) / S)
    res["lb_dp"] = res["lb"] === nothing ? nothing : outward_float(native_value(res["lb"]), sense == :max)
    if res["obj"] !== nothing
        xstr = String(res["x"])
        length(xstr) == n && all(c -> c == '0' || c == '1', xstr) || error("Invalid C++ witness")
        res["x_res"] = Int[xstr[i] == '1' ? 1 : 0 for i in 1:n]
        # A partial binary64 primal is rounded outward. Cancellation against
        # the offset can amplify that rounding in native objective units.
        value = if !send_as_int && !startswith(res["status"], "OPTIMAL")
            model = (; n, domain=:bool, L_exact=L_src, Q_exact=Q_src,
                     scale_exact=Exact(scale), offset_exact=Exact(offset))
            eval_native_exact(model, res["x_res"])
        else
            native_value(res["obj"])
        end
        res["obj_dp"] = outward_float(value, sense == :min)
    else
        res["obj_dp"] = nothing
        res["x_res"] = nothing
    end
    res["exact_int"] = is_exact_int
    res["approx_decimal_rounded"] = approx_decimal_rounded
    res["int_scale"] = S
    delete!(res, "x")
    return mark_precision!(res, residual_exact && !approx_decimal_rounded)
end

function build_empty_residual_record(native, prep, x_orig::Vector{Int}, save_witness::Bool; time_limit_s::Float64 = 0.0)
    v_exact = eval_native_exact(native, x_orig)
    obj_dp_exact = Exact(prep.scale) * Exact(prep.offset)
    minimize = get(native, :sense, :min) == :min
    obj_dp_f = outward_float(obj_dp_exact, minimize)
    v_diff_f = abs(Float64(v_exact) - obj_dp_f)
    v_diff_exact_rat = abs(v_exact - obj_dp_exact)
    v_diff_exact = Float64(v_diff_exact_rat)
    verified_ok = if prep.residual_exact
        v_exact == obj_dp_exact
    else
        v_diff_f <= 1e-5 * max(1.0, abs(Float64(v_exact)))
    end
    status_str = verified_ok ? "OPTIMAL_PREPROCESSED" : "VERIFY_FAILED_PREPROCESSED"
    mres = Dict{String, Any}(
        "status" => status_str,
        "n" => 0, "m" => 0, "n_comp" => 0, "n_iso" => 0, "max_comp_n" => 0,
        "dg" => 0, "md_w" => 0, "mf_w" => 0, "fw" => 0,
        "is_thin" => false, "zero_field" => true,
        "ve_comps" => 0, "dense_comps" => 0, "pruned_comps" => 0, "bound_comps" => 0, "skip_comps" => 0,
        "peak_states" => 0, "dp_s" => 0.0, "wmb_s" => 0.0,
        "hit_mem_limit" => false, "hit_time_limit" => false,
        "used_disk_ckpt" => false, "used_wide_key" => false,
        "time_limit_s" => time_limit_s,
        "exact_int" => (verified_ok && prep.residual_exact),
        "approx_decimal_rounded" => false,
        "prep_s" => prep.t_prep, "total_s" => prep.t_prep,
        "obj_dp" => obj_dp_f, "lb_dp" => outward_float(obj_dp_exact, !minimize),
        "obj_verified" => Float64(v_exact),
        "obj_verified_str" => string(v_exact),
        "verify_diff" => v_diff_f,
        "verify_diff_exact" => v_diff_exact,
        "verify_diff_exact_str" => string(v_diff_exact_rat),
    )
    if save_witness
        mres["x_orig"] = join(x_orig)
    end
    return mark_precision!(mres, prep.residual_exact)
end

function run_preprocess_budgeted(braw, mode::Symbol, prep_budget_s::Float64)
    t0 = time_ns()
    ws = QUBOPreprocessing.Workspace(build_qt_model(braw); rules = :mixed, integerize_scale = false)
    ws_ns = time_ns()
    sched_budget = max(0.0, prep_budget_s - (ws_ns - t0) / 1e9)
    QUBOPreprocessing.schedule_budgeted!(ws; time_limit = sched_budget, allow_weak = (mode == :weak))
    mat = QUBOPreprocessing.materialize(ws; rounding = :nearest)
    residual_exact = braw.input_exact && mat.status !== :rounded
    red_model = QUBOPreprocessing.export_model(mat)
    n_res, L_dict, Q_dict, α_res, β_res = QUBOTools.qubo(red_model, :dict; sense = braw.sense, domain = :bool)
    L_res = zeros(Float64, n_res)
    for (i, v) in L_dict
        L_res[Int(i)] = v
    end
    Q_res = Dict{Tuple{Int, Int}, Float64}((Int(u), Int(v)) => w for ((u, v), w) in Q_dict if w != 0.0)
    t_prep = (time_ns() - t0) / 1e9
    return (
        t_prep = t_prep,
        n_res = n_res,
        m_res = length(Q_res),
        L_res = L_res,
        Q_res = Q_res,
        scale = α_res,
        offset = β_res,
        mat = mat,
        residual_exact = residual_exact,
    )
end

function warm_preprocessing()
    # Warm up budgeted strong + weak on a tiny non-trivial 12-var model so JIT isn't charged to instance 1
    L = Float64[-1, 2, -1, 1, -2, 1, 0, -1, 1, -1, 2, -1]
    Q = Dict{Tuple{Int, Int}, Float64}()
    for i in 1:11
        Q[(i, i + 1)] = (i % 2 == 0 ? 2.0 : -2.0)
        if i <= 9
            Q[(i, i + 3)] = (i % 3 == 0 ? 1.0 : -1.0)
        end
    end
    dummy = (n = 12, L = L, Q = Q, scale = 1.0, offset = 0.0, sense = :min, domain = :bool, input_exact = true)
    for mode in (:strong, :weak)
        p = run_preprocess_budgeted(dummy, mode, 5.0)
        QUBOPreprocessing.reconstruct(p.mat, zeros(Int, p.n_res))
    end
end

function is_complete_mode(result)
    result isa AbstractDict || return false
    status = get(result, "status", nothing)
    status in (
        "OPTIMAL_EMPTY", "OPTIMAL_TRIVIAL", "OPTIMAL_PREPROCESSED", "OPTIMAL_EXACT_VE",
        "OPTIMAL_DENSE_FDP", "OPTIMAL_PRUNED_DP", "SKIPPED_WIDTH", "BOUND_ONLY",
        "TIME_LIMIT", "MEM_LIMIT", "NUMERICAL",
    ) || return false
    for k in ("exact_int", "residual_exact")
        haskey(result, k) && !(result[k] isa Bool) && return false
    end
    strict = startswith(status, "OPTIMAL") && get(result, "exact_int", false) && get(result, "residual_exact", false)
    exact_diff = get(result, "verify_diff_exact", nothing)
    if exact_diff !== nothing
        exact_diff isa Real && !(exact_diff isa Bool) && isfinite(exact_diff) && exact_diff >= 0 || return false
        strict && exact_diff != 0 && return false
    end
    for k in ("obj_verified_str", "verify_diff_exact_str")
        value = get(result, k, nothing)
        value === nothing && continue
        value isa AbstractString && occursin(r"^-?[0-9]+(?://[1-9][0-9]*)?$", value) || return false
        if k == "verify_diff_exact_str"
            startswith(value, "-") && return false
            strict && !occursin(r"^0(?://|$)", value) && return false
        end
    end
    if status == "NUMERICAL"
        get(result, "lb", nothing) === nothing && get(result, "lb_dp", nothing) === nothing || return false
    end
    obj = get(result, "obj_verified", nothing)
    dp = get(result, "obj_dp", nothing)
    diff = get(result, "verify_diff", nothing)
    if status == "SKIPPED_WIDTH" && obj === nothing
        return dp === nothing && diff === nothing
    end
    all(v -> v isa Real && !(v isa Bool) && isfinite(v), (obj, dp, diff)) || return false
    tol = 1e-5 * max(1.0, abs(obj))
    return 0 <= diff <= tol && abs(obj - dp) <= tol
end

function is_complete_record(obj)
    obj isa AbstractDict || return false
    get(obj, "instance_id", nothing) isa Int || return false
    startswith(string(get(obj, "status", "")), "ERROR") && return false
    return all(k -> is_complete_mode(get(obj, k, nothing)), ("raw", "strong", "weak"))
end

function load_completed_instance_ids(out_jsonl::AbstractString)
    done_ids = Set{Int}()
    isfile(out_jsonl) || return done_ids
    open(out_jsonl, "r+") do io
        while !eof(io)
            start = position(io)
            line = readline(io; keep = true)
            terminated = endswith(line, '\n')
            obj = try
                JSON.parse(line)
            catch
                # Discard only a torn final write. Keep earlier rows for inspection.
                terminated && continue
                truncate(io, start)
                break
            end
            is_complete_record(obj) && push!(done_ids, obj["instance_id"])
            # A valid final record may be missing just its line terminator.
            if !terminated
                println(io)
                break
            end
        end
    end
    return done_ids
end

function main(args::Vector{String} = ARGS)
    h5_path = args[1]
    dp_bin = args[2]
    ids_file = args[3]
    out_jsonl = args[4]
    prep_budget_s = parse(Float64, args[5])
    ve_max_w = parse(Int, args[6])
    pruned_max_fw = parse(Int, args[7])
    wmb_wb = parse(Int, args[8])
    max_states = parse(Int, args[9])
    dp_time_limit_s = parse(Float64, args[10])
    save_witness = length(args) >= 11 && args[11] == "1"
    mem_limit_mib = length(args) >= 12 ? args[12] : get(ENV, "QUBO_DP_MEM_LIMIT_MIB", "")
    dp_threads = length(args) >= 13 ? args[13] : get(ENV, "QUBO_DP_THREADS", "")
    dp_workers = get(ENV, "QUBO_DP_WORKERS", "")
    dp_ckpt_dir = get(ENV, "QUBO_DP_CKPT_DIR", "")

    ids = Int[]
    open(ids_file, "r") do io
        for line in eachline(io)
            s = strip(line)
            isempty(s) && continue
            push!(ids, parse(Int, split(s)[1]))
        end
    end

    # Resume support: skip already-completed non-error instance IDs
    done_ids = load_completed_instance_ids(out_jsonl)

    warm_preprocessing()

    # Launch persistent C++ DP worker with optional resource-budget flags
    dp_cmd_args = String[dp_bin, "--time-limit-s", string(dp_time_limit_s)]
    !isempty(mem_limit_mib) && append!(dp_cmd_args, ["--mem-limit-mib", mem_limit_mib])
    !isempty(dp_threads) && append!(dp_cmd_args, ["--threads", dp_threads])
    !isempty(dp_workers) && append!(dp_cmd_args, ["--workers", dp_workers])
    !isempty(dp_ckpt_dir) && append!(dp_cmd_args, ["--ckpt-dir", dp_ckpt_dir])
    proc = open(Cmd(dp_cmd_args), "r+")

    open(out_jsonl, "a") do out_io
        h5open(h5_path, "r") do h5
            done_cnt = 0
            for inst_id in ids
                inst_id in done_ids && continue
                n_cur = 0
                try
                    native = read_native_tuple(h5, inst_id)
                    braw = exact_bool_tuple(native)
                    n_cur = native.n

                    rec = Dict{String, Any}(
                        "instance_id" => inst_id,
                        "n_orig" => native.n,
                        "m_orig" => length(native.Q),
                        "sense" => String(native.sense),
                        "domain" => String(native.domain),
                    )

                    # --- RAW ---
                    raw_dp = run_dp_call(
                        proc, proc, braw.n, braw.L, braw.Q, braw.scale, braw.offset, braw.sense,
                        ve_max_w, pruned_max_fw, wmb_wb, max_states, dp_time_limit_s;
                        L_exact = braw.L_exact, Q_exact = braw.Q_exact, residual_exact = braw.input_exact,
                    )
                    raw_x = pop!(raw_dp, "x_res")
                    if raw_x !== nothing
                        v_exact = eval_native_exact(native, raw_x)
                        raw_dp["obj_verified"] = Float64(v_exact)
                        raw_dp["obj_verified_str"] = string(v_exact)
                        raw_dp["verify_diff"] = abs(Float64(v_exact) - Float64(raw_dp["obj_dp"]))
                        if save_witness
                            raw_dp["x_orig"] = join(raw_x)
                        end
                    else
                        raw_dp["obj_verified"] = nothing
                        raw_dp["verify_diff"] = nothing
                    end
                    raw_dp["prep_s"] = 0.0
                    raw_dp["total_s"] = Float64(raw_dp["dp_s"])
                    rec["raw"] = raw_dp

                    # --- STRONG & WEAK ---
                    for mode in (:strong, :weak)
                        mkey = String(mode)
                        prep = run_preprocess_budgeted(braw, mode, prep_budget_s)
                        if prep.n_res == 0
                            x_orig = Int.(QUBOPreprocessing.reconstruct(prep.mat, Int[]).state)
                            rec[mkey] = build_empty_residual_record(native, prep, x_orig, save_witness; time_limit_s = dp_time_limit_s)
                        else
                            mdp = run_dp_call(
                                proc, proc, prep.n_res, prep.L_res, prep.Q_res, prep.scale, prep.offset, braw.sense,
                                ve_max_w, pruned_max_fw, wmb_wb, max_states, dp_time_limit_s;
                                residual_exact = prep.residual_exact,
                            )
                            x_res = pop!(mdp, "x_res")
                            if x_res !== nothing
                                x_orig = Int.(QUBOPreprocessing.reconstruct(prep.mat, x_res).state)
                                v_exact = eval_native_exact(native, x_orig)
                                mdp["obj_verified"] = Float64(v_exact)
                                mdp["obj_verified_str"] = string(v_exact)
                                mdp["verify_diff"] = abs(Float64(v_exact) - Float64(mdp["obj_dp"]))
                                if save_witness
                                    mdp["x_orig"] = join(x_orig)
                                end
                            else
                                mdp["obj_verified"] = nothing
                                mdp["verify_diff"] = nothing
                            end
                            mdp["prep_s"] = prep.t_prep
                            mdp["total_s"] = prep.t_prep + Float64(mdp["dp_s"])
                            rec[mkey] = mdp
                        end
                    end

                    println(out_io, JSON.json(rec))
                    flush(out_io)
                    is_complete_record(rec) && push!(done_ids, inst_id)
                catch err
                    err_rec = Dict{String, Any}(
                        "instance_id" => inst_id,
                        "status" => "ERROR_WORKER",
                        "error" => sprint(showerror, err),
                    )
                    println(out_io, JSON.json(err_rec))
                    flush(out_io)
                    process_running(proc) || break
                end
                done_cnt += 1
                if n_cur >= 500 || (done_cnt % 15 == 0)
                    GC.gc(true)
                    ccall(:malloc_trim, Cint, (Csize_t,), 0)
                end
            end
        end
    end

    if process_running(proc)
        println(proc, "QUIT")
        flush(proc)
    end
    close(proc)
    missing = setdiff(ids, done_ids)
    isempty(missing) || error("$(length(missing)) unfinished instances, first ID $(first(missing))")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
