#!/usr/bin/env julia
# test_thin_level_and_hub_guard.jl
# Benchmarks two constructive preprocessing guards on all 23 QPLIB, all 29 MINLPLib,
# and the 3 non-QPLIB raw-only instances (55 instances total):
#   (A) Raw + DP
#   (B) Vanilla Weak (schedule_budgeted!, 5s) + DP
#   (C) Thin-Level-Guarded Weak + DP (O(n+m) thin-level test skips degree-2 elimination)
#   (D) Pre-Preprocessing Zero-Field Hub Gauge + Thin-Level-Guarded Weak + DP

using HDF5
using JSON
using Printf
import QUBOTools
import QUBOPreprocessing

const Exact = Rational{BigInt}
const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))

function read_native(h5::HDF5.File, instance_id::Int)
    fg = h5["instances/$(instance_id)/model/form"]
    n = Int(read(fg["dimension"]))
    sense = Symbol(read(fg["sense"]))
    domain = Symbol(read(fg["domain"]))
    scale = Float64(read(fg["scale"]))
    offset = Exact(read(fg["offset"]))
    lin = fill(Exact(0), n)
    li = read(fg["linear/i"]); lv = read(fg["linear/v"])
    for k in eachindex(li); lin[Int(li[k])] += Exact(lv[k]); end
    qi = read(fg["quadratic/i"]); qj = read(fg["quadratic/j"]); qv = read(fg["quadratic/v"])
    quad = Dict{Tuple{Int, Int}, Exact}()
    for k in eachindex(qi)
        u, v = Int(qi[k]), Int(qj[k])
        q = Exact(qv[k])
        if u == v
            if domain == :spin; offset += q; else; lin[u] += q; end
        else
            pair = u < v ? (u, v) : (v, u)
            quad[pair] = get(quad, pair, Exact(0)) + q
        end
    end
    if domain == :spin
        # Exact spin -> bool conversion: s_i = 2*x_i - 1
        # offset + sum L_i (2x_i - 1) + sum Q_ij (4x_i x_j - 2x_i - 2x_j + 1)
        new_off = offset
        new_lin = fill(Exact(0), n)
        for i in 1:n
            new_off -= lin[i]
            new_lin[i] += 2 * lin[i]
        end
        new_quad = Dict{Tuple{Int, Int}, Exact}()
        for ((u, v), q) in quad
            q == 0 && continue
            new_off += q
            new_lin[u] -= 2 * q
            new_lin[v] -= 2 * q
            new_quad[(u, v)] = 4 * q
        end
        offset, lin, quad, domain = new_off, new_lin, new_quad, :bool
    end
    qf = Dict{Tuple{Int, Int}, Float64}((p => Float64(q)) for (p, q) in quad if q != 0)
    return (n=n, L=Float64[Float64(q) for q in lin], Q=qf, L_exact=lin, Q_exact=quad,
            scale=scale, scale_exact=Exact(scale), offset=Float64(offset), offset_exact=offset,
            sense=sense, domain=domain)
end

function eval_native_exact(nat, x::Vector{Int})
    acc = nat.offset_exact
    for i in 1:nat.n
        x[i] != 0 && (acc += nat.L_exact[i])
    end
    for ((u, v), q) in nat.Q_exact
        (x[u] != 0 && x[v] != 0) && (acc += q)
    end
    return nat.scale_exact * acc
end

# O(n + m) exact Ch. 38.3.4 thin-level graph detector
function is_thin_level_graph(n::Int, Q::Dict{Tuple{Int, Int}, Float64})
    n <= 1 && return false
    adj = [Int[] for _ in 1:n]
    for ((u, v), w) in Q
        w == 0.0 && continue
        push!(adj[u], v); push!(adj[v], u)
    end
    # Check connected
    vis = falses(n)
    q = Int[1]; vis[1] = true; head = 1
    while head <= length(q)
        u = q[head]; head += 1
        for v in adj[u]
            if !vis[v]; vis[v] = true; push!(q, v); end
        end
    end
    length(q) == n || return false

    mindeg = minimum(length(adj[i]) for i in 1:n)
    mindeg == 0 && return false
    vmin = [i for i in 1:n if length(adj[i]) == mindeg]

    function bfs(srcs::Vector{Int})
        dist = fill(-1, n)
        bq = copy(srcs)
        for s in srcs; dist[s] = 0; end
        h = 1
        while h <= length(bq)
            u = bq[h]; h += 1
            for v in adj[u]
                if dist[v] == -1
                    dist[v] = dist[u] + 1
                    push!(bq, v)
                end
            end
        end
        return dist
    end

    d = vmin[1]
    dd = bfs([d])
    e = d; best_de = -1
    for v in vmin
        if dd[v] > best_de; best_de = dd[v]; e = v; end
    end
    de = bfs([e])
    S = [v for v in vmin if dd[v] < de[v]]
    isempty(S) && push!(S, d)
    lvl = bfs(S)
    max_lvl = maximum(lvl)
    (minimum(lvl) < 0 || max_lvl == 0) && return false

    up_deg = zeros(Int, n); dn_deg = zeros(Int, n)
    for ((u, v), w) in Q
        w == 0.0 && continue
        df = lvl[v] - lvl[u]
        (df == 0 || abs(df) > 1) && return false
        if df == 1
            up_deg[u] += 1; dn_deg[v] += 1
            (up_deg[u] > 2 || dn_deg[v] > 2) && return false
        else
            up_deg[v] += 1; dn_deg[u] += 1
            (up_deg[v] > 2 || dn_deg[u] > 2) && return false
        end
    end
    return true
end

# Exact zero-field hub detector (returns list of hub vertices v* that can be fixed to x[v*]=0)
function detect_zero_field_hubs(nat)
    n = nat.n
    adj = [Int[] for _ in 1:n]
    for ((u, v), q) in nat.Q_exact
        q == 0 && continue
        push!(adj[u], v); push!(adj[v], u)
    end
    cid = zeros(Int, n)
    hubs = Int[]
    for i in 1:n
        (isempty(adj[i]) || cid[i] != 0) && continue
        comp = Int[i]; cid[i] = 1; h = 1
        while h <= length(comp)
            u = comp[h]; h += 1
            for v in adj[u]
                if cid[v] == 0; cid[v] = 1; push!(comp, v); end
            end
        end
        nc = length(comp)
        nc < 10 && continue
        v_star = comp[1]; max_d = length(adj[v_star]); sum_d = 0
        for u in comp
            du = length(adj[u]); sum_d += du
            if du > max_d; max_d = du; v_star = u; end
        end
        avg_d = sum_d / nc
        (max_d < 8 || max_d < 2.0 * avg_d) && continue
        # Exact zero-field check: 2*L[u] + sum_{v in N(u)} Q[u,v] == 0 for every u in comp
        zf = true
        for u in comp
            hu = 2 * nat.L_exact[u]
            for v in adj[u]
                p = u < v ? (u, v) : (v, u)
                hu += nat.Q_exact[p]
            end
            if hu != 0; zf = false; break; end
        end
        zf && push!(hubs, v_star)
    end
    return hubs
end

function build_qt_model(n, L, Q, scale, offset, sense)
    lf = QUBOTools.DenseLinearForm{Float64}(copy(L))
    qf = QUBOTools.DictQuadraticForm{Float64}(copy(Q))
    vm = QUBOTools.VariableMap{Int}(Dict(i => i for i in 1:n), collect(1:n))
    f = QUBOTools.Form{Float64}(n, lf, qf, scale, offset; sense=sense, domain=:bool)
    return QUBOTools.Model{Int, Float64, Int}(vm, f)
end

function find_exact_int_scale(L, Q)
    max_abs = 0.0
    for v in L; a = abs(v); a > max_abs && (max_abs = a); end
    for (_, v) in Q; a = abs(v); a > max_abs && (max_abs = a); end
    max_abs == 0.0 && return (true, 1)
    for S in (1, 2, 4, 8, 10, 20, 100, 1000, 10000, 100000, 1000000)
        max_abs * S > 1.0e11 && break
        ok = true
        for v in L
            v == 0.0 && continue
            sv = v * S
            abs(sv - round(sv)) > 1e-9 * max(1.0, abs(sv)) && (ok = false; break)
        end
        ok || continue
        for (_, v) in Q
            v == 0.0 && continue
            sv = v * S
            abs(sv - round(sv)) > 1e-9 * max(1.0, abs(sv)) && (ok = false; break)
        end
        ok && return (true, S)
    end
    return (false, 1)
end

function run_dp_call(proc, n, L, Q, scale, offset, sense; ve_max_w=22, pruned_max_fw=48, wmb_wb=10, max_states=500000, tl=6.0)
    sgn = (sense == :min ? 1 : -1)
    dir = (sgn * scale >= 0.0 ? 1 : -1)
    if n == 0 || scale == 0.0
        val = scale * offset
        return Dict{String, Any}("status" => "OPTIMAL_EMPTY", "n" => n, "mf_w" => 0, "fw" => 0,
            "is_thin" => false, "dp_s" => 0.0, "obj_dp" => val, "x_res" => zeros(Int, n))
    end
    is_exact_int, S = find_exact_int_scale(L, Q)
    edges_nz = [(u - 1, v - 1, dir * w) for ((u, v), w) in Q if w != 0.0]
    println(proc, "PROBLEM $n $(length(edges_nz)) $(is_exact_int ? 1 : 0) $ve_max_w $pruned_max_fw $wmb_wb $max_states $tl")
    if is_exact_int
        for i in 1:n; i > 1 && write(proc, ' '); print(proc, Int64(round(dir * L[i] * S))); end
        write(proc, '\n')
        for (u, v, w) in edges_nz; println(proc, u, ' ', v, ' ', Int64(round(w * S))); end
    else
        for i in 1:n; i > 1 && write(proc, ' '); @printf(proc, "%.17g", dir * L[i]); end
        write(proc, '\n')
        for (u, v, w) in edges_nz; @printf(proc, "%d %d %.17g\n", u, v, w); end
    end
    flush(proc)
    res = JSON.parse(readline(proc))
    if res["obj"] !== nothing
        h_obj = Float64(res["obj"]) / S
        res["obj_dp"] = scale * (offset + dir * h_obj)
        xstr = String(res["x"])
        res["x_res"] = Int[xstr[i] == '1' ? 1 : 0 for i in 1:n]
    else
        res["obj_dp"] = nothing
        res["x_res"] = nothing
    end
    delete!(res, "x")
    return res
end

function run_weak_variant(nat, thin_guard::Bool, pre_hub_gauge::Bool; prep_budget=5.0)
    t0 = time_ns()
    hubs = pre_hub_gauge ? detect_zero_field_hubs(nat) : Int[]
    # Build reduced-by-hub input if pre_hub_gauge found hubs
    hub_set = Set(hubs)
    keep_orig = [i for i in 1:nat.n if !(i in hub_set)]
    orig_to_sub = Dict(orig => idx for (idx, orig) in enumerate(keep_orig))
    n_sub = length(keep_orig)
    L_sub = Float64[nat.L[orig] for orig in keep_orig]
    Q_sub = Dict{Tuple{Int, Int}, Float64}()
    for ((u, v), w) in nat.Q
        (u in hub_set || v in hub_set) && continue
        su, sv = orig_to_sub[u], orig_to_sub[v]
        Q_sub[su < sv ? (su, sv) : (sv, su)] = w
    end

    thin_detected = thin_guard && is_thin_level_graph(n_sub, Q_sub)
    if thin_detected
        # Thin-level guard: skip degree-2 contraction, relation contraction, and block elimination;
        # run variable-fixing dominance + roof duality (contract_scc=false) only, which can never
        # add cross-level fill-in edges or widen thin levels.
        ws = QUBOPreprocessing.Workspace(build_qt_model(n_sub, L_sub, Q_sub, nat.scale, nat.offset, nat.sense); rules=:mixed, integerize_scale=false)
        sched_budget = max(0.0, prep_budget - (time_ns() - t0) / 1e9)
        dl = time_ns() + round(UInt64, sched_budget * 1e9)
        QUBOPreprocessing.schedule_reductions!(ws; enable_dominance=true, enable_elimination=false,
            enable_relations=false, enable_star_triangle=false, enable_blocks=false,
            allow_weak_dominance=true, deadline_ns=dl)
        QUBOPreprocessing.apply_roof_duality!(ws; contract_scc=false, deadline_ns=dl)
        QUBOPreprocessing.schedule_reductions!(ws; enable_dominance=true, enable_elimination=false,
            enable_relations=false, enable_star_triangle=false, enable_blocks=false,
            allow_weak_dominance=true, deadline_ns=dl)
    else
        ws = QUBOPreprocessing.Workspace(build_qt_model(n_sub, L_sub, Q_sub, nat.scale, nat.offset, nat.sense); rules=:mixed, integerize_scale=false)
        sched_budget = max(0.0, prep_budget - (time_ns() - t0) / 1e9)
        QUBOPreprocessing.schedule_budgeted!(ws; time_limit=sched_budget, allow_weak=true)
    end
    mat = QUBOPreprocessing.materialize(ws; rounding=:nearest)
    red_model = QUBOPreprocessing.export_model(mat)
    n_res, L_dict, Q_dict, α_res, β_res = QUBOTools.qubo(red_model, :dict; sense=nat.sense, domain=:bool)
    L_res = zeros(Float64, n_res)
    for (i, v) in L_dict; L_res[Int(i)] = v; end
    Q_res = Dict{Tuple{Int, Int}, Float64}((Int(u), Int(v)) => w for ((u, v), w) in Q_dict if w != 0.0)
    t_prep = (time_ns() - t0) / 1e9
    return (t_prep=t_prep, n_res=n_res, L_res=L_res, Q_res=Q_res, scale=α_res, offset=β_res,
            mat=mat, keep_orig=keep_orig, hubs=hubs, thin_detected=thin_detected)
end

function lift_full(nat, prep, x_res::Vector{Int})
    x_sub = Int.(QUBOPreprocessing.reconstruct(prep.mat, x_res).state)
    x_full = zeros(Int, nat.n)
    for (sub_i, orig_i) in enumerate(prep.keep_orig)
        x_full[orig_i] = x_sub[sub_i]
    end
    # hubs stay 0 (exact gauge fixing!)
    return x_full
end

function main(args::Vector{String} = ARGS)
    h5_path = length(args) >= 1 ? args[1] : get(ENV, "QUBOLIB_H5_PATH", "")
    isempty(h5_path) && error("Provide QUBOLib archive.h5 as ARGS[1] or via ENV[\"QUBOLIB_H5_PATH\"]")
    dp_bin = length(args) >= 2 ? args[2] : get(ENV, "QUBO_DP_BIN", joinpath(REPO_ROOT, "build", "qubo_dp_unified"))
    out_json = length(args) >= 3 ? args[3] : get(ENV, "OUT_JSON", joinpath(REPO_ROOT, "build", "thin_level_hub_guard_results.json"))
    isfile(dp_bin) || error("Missing DP binary $dp_bin. Build it first with `make build/qubo_dp_unified`.")

    # Warm up
    dummy = (n=6, L=Float64[-1,2,-1,1,-2,1], Q=Dict((1,2)=>2.0,(2,3)=>-2.0,(3,4)=>2.0,(4,5)=>-2.0,(5,6)=>2.0),
             L_exact=Exact[-1,2,-1,1,-2,1], Q_exact=Dict((1,2)=>Exact(2),(2,3)=>Exact(-2),(3,4)=>Exact(2),(4,5)=>Exact(-2),(5,6)=>Exact(2)),
             scale=1.0, scale_exact=Exact(1), offset=0.0, offset_exact=Exact(0), sense=:min, domain=:bool)
    run_weak_variant(dummy, false, false)
    run_weak_variant(dummy, true, true)

    # All 23 QPLIB (5808..5830), all 29 MINLPLib (6264..6292), + 3 non-QPLIB raw-only (8928, 9230, 9242)
    target_ids = vcat(collect(5808:5830), collect(6264:6292), [8928, 9230, 9242])
    proc = open(`$dp_bin`, "r+")
    results = Any[]

    h5open(h5_path, "r") do h5
        for iid in target_ids
            nat = read_native(h5, iid)
            row = Dict{String, Any}("instance_id" => iid, "n_orig" => nat.n, "sense" => String(nat.sense))

            # (A) Raw
            r_raw = run_dp_call(proc, nat.n, nat.L, nat.Q, nat.scale, nat.offset, nat.sense)
            xr = pop!(r_raw, "x_res")
            r_raw["obj_verified"] = xr === nothing ? nothing : Float64(eval_native_exact(nat, xr))
            r_raw["prep_s"] = 0.0
            row["raw"] = r_raw

            for (label, tg, hg) in (("weak_vanilla", false, false), ("weak_thin_guard", true, false), ("weak_hub_and_thin_guard", true, true))
                prep = run_weak_variant(nat, tg, hg)
                if prep.n_res == 0
                    xf = lift_full(nat, prep, Int[])
                    ve = Float64(eval_native_exact(nat, xf))
                    res = Dict{String, Any}("status" => "OPTIMAL_PREPROCESSED", "n" => 0, "mf_w" => 0, "fw" => 0,
                        "is_thin" => false, "dp_s" => 0.0, "prep_s" => prep.t_prep, "obj_dp" => ve,
                        "obj_verified" => ve, "thin_guarded" => prep.thin_detected, "pre_hubs" => length(prep.hubs))
                else
                    res = run_dp_call(proc, prep.n_res, prep.L_res, prep.Q_res, prep.scale, prep.offset, nat.sense)
                    xres = pop!(res, "x_res")
                    res["obj_verified"] = xres === nothing ? nothing : Float64(eval_native_exact(nat, lift_full(nat, prep, xres)))
                    res["prep_s"] = prep.t_prep
                    res["thin_guarded"] = prep.thin_detected
                    res["pre_hubs"] = length(prep.hubs)
                end
                row[label] = res
            end
            push!(results, row)
        end
    end

    println(proc, "QUIT"); flush(proc); close(proc)
    mkpath(dirname(abspath(out_json)))
    mktemp(dirname(abspath(out_json))) do path, io
        JSON.print(io, results, 2)
        close(io)
        Base.Filesystem.rename(path, out_json)
    end

    # Print crisp comparison summary
    for (group_name, idset) in (("QPLIB (23)", Set(5808:5830)), ("MINLPLib (29)", Set(6264:6292)), ("Other raw-only (3)", Set([8928, 9230, 9242])))
        sub = [r for r in results if r["instance_id"] in idset]
        @printf("\n=== %s ===\n", group_name)
        for cfg in ("raw", "weak_vanilla", "weak_thin_guard", "weak_hub_and_thin_guard")
            opt = count(r -> startswith(r[cfg]["status"], "OPTIMAL"), sub)
            reg = count(r -> startswith(r["raw"]["status"], "OPTIMAL") && !startswith(r[cfg]["status"], "OPTIMAL"), sub)
            unlk = count(r -> !startswith(r["raw"]["status"], "OPTIMAL") && startswith(r[cfg]["status"], "OPTIMAL"), sub)
            mean_n = sum(r[cfg]["n"] for r in sub) / length(sub)
            @printf("  %-24s: opt=%2d/%2d  unlocked=%2d  raw_regressions=%2d  mean_n_res=%.1f\n", cfg, opt, length(sub), unlk, reg, mean_n)
        end
    end
    println("\n=== Interesting changes (pre_hubs > 0 or thin_guarded) ===")
    for r in results
        va = r["weak_vanilla"]; tg = r["weak_thin_guard"]; hg = r["weak_hub_and_thin_guard"]
        if tg["status"] != va["status"] || hg["status"] != va["status"] || hg["n"] < va["n"] - 10
            @printf("  id=%4d n=%4d: raw=%-17s | van=%-17s(n=%4d,mf=%2d) | thinG=%-17s(n=%4d,mf=%2d,g=%s) | hub+thinG=%-17s(n=%4d,mf=%2d,h=%d)\n",
                r["instance_id"], r["n_orig"], r["raw"]["status"],
                va["status"], va["n"], va["mf_w"],
                tg["status"], tg["n"], tg["mf_w"], string(tg["thin_guarded"]),
                hg["status"], hg["n"], hg["mf_w"], hg["pre_hubs"])
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
