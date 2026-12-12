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
    return v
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
    quad_f = Dict{Tuple{Int, Int}, Float64}()
    for (pair, q) in quad
        q == 0 && continue
        quad_f[pair] = exact_float(q)
    end
    return (
        n = n,
        L = Float64[exact_float(q) for q in linear],
        Q = quad_f,
        L_exact = linear,
        Q_exact = quad,
        scale = scale,
        scale_exact = Exact(scale),
        offset = exact_float(offset),
        offset_exact = offset,
        sense = sense,
        domain = domain,
    )
end

function exact_bool_tuple(raw)
    raw.domain == :bool && return raw
    n = raw.n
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
    quad_f = Dict{Tuple{Int, Int}, Float64}((p => exact_float(q)) for (p, q) in quad if q != 0)
    return (
        n = n,
        L = Float64[exact_float(q) for q in linear],
        Q = quad_f,
        L_exact = linear,
        Q_exact = quad,
        scale = raw.scale,
        scale_exact = raw.scale_exact,
        offset = exact_float(offset),
        offset_exact = offset,
        sense = raw.sense,
        domain = :bool,
    )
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

# Try to find an exact small integer multiplier S so all nonzero entries in L, Q are exact integers
# with max |scaled| <= 1e11 (safe inside int64 and i128*1024 WMB).
function find_exact_int_scale(L::Vector{Float64}, Q::Dict{Tuple{Int, Int}, Float64})
    max_abs = 0.0
    for v in L
        a = abs(v)
        a > max_abs && (max_abs = a)
    end
    for (_, v) in Q
        a = abs(v)
        a > max_abs && (max_abs = a)
    end
    if max_abs == 0.0
        return (true, 1)
    end
    for S in (1, 2, 4, 8, 10, 20, 100, 1000, 10000, 100000, 1000000)
        if max_abs * S > 1.0e11
            break
        end
        ok = true
        for v in L
            v == 0.0 && continue
            sv = v * S
            if abs(sv - round(sv)) > 1.0e-9 * max(1.0, abs(sv))
                ok = false; break
            end
        end
        ok || continue
        for (_, v) in Q
            v == 0.0 && continue
            sv = v * S
            if abs(sv - round(sv)) > 1.0e-9 * max(1.0, abs(sv))
                ok = false; break
            end
        end
        if ok
            return (true, S)
        end
    end
    return (false, 1)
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
    time_limit_s::Float64,
)
    sgn = (sense == :min ? 1 : -1)
    dir = (sgn * scale >= 0.0 ? 1 : -1)
    if scale == 0.0 || n == 0
        val = scale * offset
        return Dict{String, Any}(
            "status" => (n == 0 ? "OPTIMAL_EMPTY" : "OPTIMAL_TRIVIAL"),
            "n" => n, "m" => 0, "n_comp" => 0, "n_iso" => n, "max_comp_n" => 0,
            "dg" => 0, "md_w" => 0, "mf_w" => 0, "fw" => 0, "is_thin" => false,
            "zero_field" => true, "ve_comps" => 0, "dense_comps" => 0, "pruned_comps" => 0,
            "bound_comps" => 0, "skip_comps" => 0, "peak_states" => 0,
            "dp_s" => 0.0, "wmb_s" => 0.0, "exact_int" => true,
            "hit_mem_limit" => false, "hit_time_limit" => false,
            "used_disk_ckpt" => false, "used_wide_key" => false,
            "time_limit_s" => time_limit_s,
            "obj_dp" => val, "lb_dp" => val, "x_res" => zeros(Int, n),
        )
    end

    is_exact_int, S = find_exact_int_scale(L, Q)
    # Count nonzero edges
    edges_nz = Tuple{Int, Int, Float64}[]
    sizehint!(edges_nz, length(Q))
    for ((u, v), w) in Q
        w == 0.0 && continue
        push!(edges_nz, (u - 1, v - 1, dir * w))
    end
    m = length(edges_nz)

    # Write PROBLEM_BUDGET when all legacy width/state args are auto (<= 0),
    # otherwise send PROBLEM (converting <= 0 individual fields to -1 auto sentinel).
    if ve_max_w <= 0 && pruned_max_fw <= 0 && wmb_wb <= 0 && max_states <= 0
        println(dp_in, "PROBLEM_BUDGET $n $m $(is_exact_int ? 1 : 0) 0 $time_limit_s")
    else
        ve_arg = ve_max_w <= 0 ? -1 : ve_max_w
        fw_arg = pruned_max_fw <= 0 ? -1 : pruned_max_fw
        wb_arg = wmb_wb <= 0 ? -1 : wmb_wb
        ms_arg = max_states <= 0 ? 0 : max_states
        println(dp_in, "PROBLEM $n $m $(is_exact_int ? 1 : 0) $ve_arg $fw_arg $wb_arg $ms_arg $time_limit_s")
    end
    if is_exact_int
        for i in 1:n
            i > 1 && write(dp_in, ' ')
            print(dp_in, Int64(round(dir * L[i] * S)))
        end
        write(dp_in, '\n')
        for (u, v, w) in edges_nz
            println(dp_in, u, ' ', v, ' ', Int64(round(w * S)))
        end
    else
        for i in 1:n
            i > 1 && write(dp_in, ' ')
            @printf(dp_in, "%.17g", dir * L[i])
        end
        write(dp_in, '\n')
        for (u, v, w) in edges_nz
            @printf(dp_in, "%d %d %.17g\n", u, v, w)
        end
    end
    flush(dp_in)

    line = readline(dp_out)
    isempty(line) && error("C++ DP worker returned empty line")
    res = JSON.parse(line)

    # Convert back to original (scale, offset, sense) objective units
    if res["obj"] !== nothing
        h_obj = Float64(res["obj"]) / S
        h_lb = Float64(res["lb"]) / S
        res["obj_dp"] = scale * (offset + dir * h_obj)
        res["lb_dp"] = scale * (offset + dir * h_lb)
        xstr = String(res["x"])
        res["x_res"] = Int[xstr[i] == '1' ? 1 : 0 for i in 1:n]
    else
        res["obj_dp"] = nothing
        res["lb_dp"] = nothing
        res["x_res"] = nothing
    end
    res["int_scale"] = S
    delete!(res, "x")
    return res
end

function run_preprocess_budgeted(braw, mode::Symbol, prep_budget_s::Float64)
    t0 = time_ns()
    ws = QUBOPreprocessing.Workspace(build_qt_model(braw); rules = :mixed, integerize_scale = false)
    ws_ns = time_ns()
    sched_budget = max(0.0, prep_budget_s - (ws_ns - t0) / 1e9)
    QUBOPreprocessing.schedule_budgeted!(ws; time_limit = sched_budget, allow_weak = (mode == :weak))
    mat = QUBOPreprocessing.materialize(ws; rounding = :nearest)
    residual_exact = (mat.status !== :rounded)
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
    dummy = (n = 12, L = L, Q = Q, scale = 1.0, offset = 0.0, sense = :min, domain = :bool)
    for mode in (:strong, :weak)
        p = run_preprocess_budgeted(dummy, mode, 5.0)
        QUBOPreprocessing.reconstruct(p.mat, zeros(Int, p.n_res))
    end
end

function main()
    h5_path = ARGS[1]
    dp_bin = ARGS[2]
    ids_file = ARGS[3]
    out_jsonl = ARGS[4]
    prep_budget_s = parse(Float64, ARGS[5])
    ve_max_w = parse(Int, ARGS[6])
    pruned_max_fw = parse(Int, ARGS[7])
    wmb_wb = parse(Int, ARGS[8])
    max_states = parse(Int, ARGS[9])
    dp_time_limit_s = parse(Float64, ARGS[10])
    save_witness = length(ARGS) >= 11 && ARGS[11] == "1"
    mem_limit_mib = length(ARGS) >= 12 ? ARGS[12] : get(ENV, "QUBO_DP_MEM_LIMIT_MIB", "")
    dp_threads = length(ARGS) >= 13 ? ARGS[13] : get(ENV, "QUBO_DP_THREADS", "")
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

    # Resume support: skip already-written instance IDs
    done_ids = Set{Int}()
    if isfile(out_jsonl)
        open(out_jsonl, "r") do io
            for line in eachline(io)
                s = strip(line)
                isempty(s) && continue
                try
                    obj = JSON.parse(s)
                    push!(done_ids, Int(obj["instance_id"]))
                catch
                end
            end
        end
    end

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
                    ve_max_w, pruned_max_fw, wmb_wb, max_states, dp_time_limit_s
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
                raw_dp["residual_exact"] = true
                rec["raw"] = raw_dp

                # --- STRONG & WEAK ---
                for mode in (:strong, :weak)
                    mkey = String(mode)
                    prep = run_preprocess_budgeted(braw, mode, prep_budget_s)
                    if prep.n_res == 0
                        x_orig = Int.(QUBOPreprocessing.reconstruct(prep.mat, Int[]).state)
                        v_exact = eval_native_exact(native, x_orig)
                        mres = Dict{String, Any}(
                            "status" => "OPTIMAL_PREPROCESSED",
                            "n" => 0, "m" => 0, "n_comp" => 0, "n_iso" => 0, "max_comp_n" => 0,
                            "dg" => 0, "md_w" => 0, "mf_w" => 0, "fw" => 0,
                            "is_thin" => false, "zero_field" => true,
                            "ve_comps" => 0, "dense_comps" => 0, "pruned_comps" => 0, "bound_comps" => 0, "skip_comps" => 0,
                            "peak_states" => 0, "dp_s" => 0.0, "wmb_s" => 0.0,
                            "hit_mem_limit" => false, "hit_time_limit" => false,
                            "used_disk_ckpt" => false, "used_wide_key" => false,
                            "time_limit_s" => dp_time_limit_s,
                            "exact_int" => true, "residual_exact" => prep.residual_exact,
                            "prep_s" => prep.t_prep, "total_s" => prep.t_prep,
                            "obj_dp" => Float64(v_exact), "lb_dp" => Float64(v_exact),
                            "obj_verified" => Float64(v_exact),
                            "obj_verified_str" => string(v_exact),
                            "verify_diff" => 0.0,
                        )
                        if save_witness
                            mres["x_orig"] = join(x_orig)
                        end
                        rec[mkey] = mres
                    else
                        mdp = run_dp_call(
                            proc, proc, prep.n_res, prep.L_res, prep.Q_res, prep.scale, prep.offset, braw.sense,
                            ve_max_w, pruned_max_fw, wmb_wb, max_states, dp_time_limit_s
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
                        mdp["residual_exact"] = prep.residual_exact
                        rec[mkey] = mdp
                    end
                end

                println(out_io, JSON.json(rec))
                flush(out_io)
                done_cnt += 1
                if n_cur >= 500 || (done_cnt % 15 == 0)
                    GC.gc(true)
                    ccall(:malloc_trim, Cint, (Csize_t,), 0)
                end
            end
        end
    end

    println(proc, "QUIT")
    flush(proc)
    close(proc)
end

main()
