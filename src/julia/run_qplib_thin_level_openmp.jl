#!/usr/bin/env julia
# run_qplib_thin_level_openmp.jl
# Runs OpenMP checkpointed-traceback exact double-pass frontier DP on all 11 open QPLIB
# sporttournament30..50 instances from QUBOLib archive.h5, independently verifying every witness
# in exact Rational{BigInt} on the untouched native model.

using HDF5
using JSON
using Printf

const Exact = Rational{BigInt}
const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))

# All 11 open QPLIB instances in QUBOLib (sporttournament30..50, sorted ascending by n)
const TARGETS = [
    (5815, "QPLIB_3738", "sporttournament30", 422.0),
    (5808, "QPLIB_3506", "sporttournament32", 478.0),
    (5818, "QPLIB_3832", "sporttournament34", 554.0),
    (5822, "QPLIB_3877", "sporttournament36", 602.0),
    (5814, "QPLIB_3706", "sporttournament38", 682.0),
    (5819, "QPLIB_3838", "sporttournament40", 746.0),
    (5817, "QPLIB_3822", "sporttournament42", 850.0),
    (5811, "QPLIB_3650", "sporttournament44", 920.0),
    (5810, "QPLIB_3642", "sporttournament46", 1034.0),
    (5812, "QPLIB_3693", "sporttournament48", 1148.0),
    (5820, "QPLIB_3850", "sporttournament50", 1190.0),
]

function read_native(h5::HDF5.File, instance_id::Int)
    fg = h5["instances/$(instance_id)/model/form"]
    n = Int(read(fg["dimension"]))
    sense = Symbol(read(fg["sense"]))
    domain = Symbol(read(fg["domain"]))
    scale = Exact(Float64(read(fg["scale"])))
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
            lin[u] += q
        else
            pair = u < v ? (u, v) : (v, u)
            quad[pair] = get(quad, pair, Exact(0)) + q
        end
    end
    return (n = n, L = lin, Q = quad, scale = scale, offset = offset, sense = sense, domain = domain)
end

function eval_exact(nat, x::Vector{Int})
    acc = nat.offset
    for i in 1:nat.n
        x[i] != 0 && (acc += nat.L[i])
    end
    for ((u, v), q) in nat.Q
        (x[u] != 0 && x[v] != 0) && (acc += q)
    end
    return nat.scale * acc
end

function main(args::Vector{String} = ARGS)
    h5_path = length(args) >= 1 ? args[1] : get(ENV, "QUBOLIB_H5_PATH", "")
    isempty(h5_path) && error("Provide QUBOLib archive.h5 as ARGS[1] or via ENV[\"QUBOLIB_H5_PATH\"]")
    solver_bin = length(args) >= 2 ? args[2] : get(ENV, "SOLVER_BIN", joinpath(REPO_ROOT, "build", "solve_thin_level_openmp"))
    out_jsonl = length(args) >= 3 ? args[3] : get(ENV, "OUT_JSONL", joinpath(REPO_ROOT, "build", "qplib_open11_exact_openmp.jsonl"))
    n_threads = length(args) >= 4 ? parse(Int, args[4]) : parse(Int, get(ENV, "N_THREADS", "12"))
    ckpt_root = length(args) >= 5 ? args[5] : get(ENV, "CKPT_DIR", tempdir())

    isfile(solver_bin) || error("Missing solver binary $solver_bin. Build it first with `make build/solve_thin_level_openmp`.")
    mkpath(ckpt_root)
    mkpath(dirname(abspath(out_jsonl)))

    mktempdir(ckpt_root; prefix = "qplib_ckpt_") do ckpt_dir
        mktemp(dirname(abspath(out_jsonl))) do pending, out_io
            h5open(h5_path, "r") do h5
                for (iid, qname, alias, qbest) in TARGETS
                    nat = read_native(h5, iid)
                    nat.domain == :bool || error("Expected a Boolean QPLIB model for $qname")
                    sgn = (nat.sense == :min ? 1 : -1)
                    dir = (sgn * nat.scale >= 0 ? 1 : -1)

                    # Find exact integer scale S
                    S = 1
                    for candS in (1, 2, 4, 10)
                        ok = all(denominator(v * candS) == 1 for v in nat.L) &&
                             all(denominator(q * candS) == 1 for (_, q) in nat.Q)
                        if ok; S = candS; break; end
                    end

                    in_path = joinpath(ckpt_dir, "$(qname).in")
                    edges_nz = [(u - 1, v - 1, Int64(dir * q * S)) for ((u, v), q) in nat.Q if q != 0]
                    open(in_path, "w") do f
                        println(f, "$(nat.n) $(length(edges_nz))")
                        for i in 1:nat.n
                            i > 1 && write(f, ' ')
                            print(f, Int64(dir * nat.L[i] * S))
                        end
                        write(f, '\n')
                        for (u, v, w) in edges_nz
                            println(f, "$u $v $w")
                        end
                    end

                    raw_out = read(`$solver_bin $in_path $n_threads $ckpt_dir`, String)
                    rm(in_path; force = true)
                    res = JSON.parse(strip(raw_out))

                    xstr = String(res["x"])
                    length(xstr) == nat.n && all(c -> c in ('0', '1'), xstr) || error("Invalid witness for $qname")
                    x = Int[xstr[i] == '1' ? 1 : 0 for i in 1:nat.n]
                    val_exact = eval_exact(nat, x)
                    opt_from_p1 = nat.scale * (nat.offset + dir * Exact(Int64(res["opt1"]), S))
                    opt_from_p2 = nat.scale * (nat.offset + dir * Exact(Int64(res["opt2"]), S))
                    all_ok = res["verified"] && (val_exact == opt_from_p1) && (opt_from_p1 == opt_from_p2)

                    @printf("%-10s (%-17s n=%4d fw=%2d): opt=%-8.1f (QUBOLib_best=%-6.1f) p1=%.2fs tb=%.2fs p2=%.2fs tot=%.2fs verified=%s\n",
                        qname, alias, nat.n, res["fw1"], Float64(val_exact), qbest,
                        res["p1_s"], res["tb_s"], res["p2_s"], res["total_s"], string(all_ok))
                    flush(stdout)
                    all_ok || error("Double-pass verification failed for $qname")

                    rec = Dict{String, Any}(
                        "instance_id" => iid,
                        "name" => qname,
                        "alias" => alias,
                        "n" => nat.n,
                        "m" => length(edges_nz),
                        "fw1" => res["fw1"],
                        "fw2" => res["fw2"],
                        "qubolib_best" => qbest,
                        "exact_opt" => Float64(val_exact),
                        "exact_opt_str" => string(val_exact),
                        "opt_p1_str" => string(opt_from_p1),
                        "opt_p2_str" => string(opt_from_p2),
                        "double_pass_verified" => all_ok,
                        "p1_s" => res["p1_s"],
                        "tb_s" => res["tb_s"],
                        "p2_s" => res["p2_s"],
                        "total_s" => res["total_s"],
                        "block_B" => res["block_B"],
                        "threads" => n_threads,
                        "x_orig" => xstr,
                    )
                    println(out_io, JSON.json(rec))
                    flush(out_io)
                end
            end
            close(out_io)
            Base.Filesystem.rename(pending, out_jsonl)
        end
    end
    println("DONE ALL 11 OPEN QPLIB INSTANCES!")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
