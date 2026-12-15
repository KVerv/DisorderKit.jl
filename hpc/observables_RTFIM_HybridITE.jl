# Observables and cost of points (L, W) of a hpc/RTFIM_HybridITE.jl sweep, written to a one-row CSV next to every state:
#   E, eps_conv, converged, nsteps       from the stored run (energy density and convergence of the implicit stage)
#   S_mid, S_mid_err                     S̄(L/2) = 𝔼_w S_w(L/2), the disorder-averaged entanglement entropy of the middle
#                                        bond, and its standard error (0 if the words are enumerated)
#   S_exact, S_exact_err                 the same average, over the same words, of the exact free-fermion ground states
#   dS, dS_err                           𝔼_w[S_w - S_w,exact] at the middle bond; its error is that of the paired difference,
#                                        much smaller than S_mid_err
#   dE, dE_err                           𝔼_w[E_w - E_w,exact] / L over the same words
#   parity                               𝔼_w ⟨∏ᵢ Xᵢ⟩_w (exact average): 1 if no realization breaks the Z₂ symmetry
#   walltime, t_compile, t_run           total time of the simulation over all its jobs, Julia's compilation in it, and the
#                                        rest, t_run = walltime - t_compile: the number to compare between sweeps (s)
#   t_warm, t_step                       time of the warm-up, and median time of an implicit step without the first one of
#                                        every job, which includes compilation (s)
#   ram_gb, gpu_gb                       peak RAM of the process and peak GPU memory (GiB, gpu_gb empty without GPU)
#   Dmax, runs, host, cpu_model, gpu_model, symmetry, device
#   S_profile, S_profile_err, S_exact_profile    S̄(l) for every bond l = 1..L-1, ';' separated
#   n_samples, exact, obs_version
# Every word is enumerated if there are at most N_SAMPLES of them, else N_SAMPLES words are sampled (the same words for every
# sweep with the same L, so sweeps can be compared below their statistical error).
# The exact reference at β = ∞ is ill defined for words whose lowest mode lies below round-off (large L and W).
#
# The row is first written without the averages over words (with an empty obs_version, i.e. outdated), so a job that runs
# into its time limit still returns the cost of the run.
#
# Usage (from the repo root, normally inside the sweep job or through hpc/condor/obs_RTFIM.sh):
#   julia --project=. hpc/observables_RTFIM_HybridITE.jl <L1> <W1> [<L2> <W2> ...]   compute and store
#   julia hpc/observables_RTFIM_HybridITE.jl --status <L> <W>   print the tag, the state file, the observables file and the
#       status: nostate, uptodate or compute
# Environment: TAG, DATA_DIR, N_SAMPLES (required), OBS_VERSION (`git hash-object` of this script)

const MODEL = "RTFIM_HybridITE"

# ---- Parameters, paths and status (before loading any package, so --status is fast)
status_only = !isempty(ARGS) && ARGS[1] == "--status"
args = status_only ? ARGS[2:end] : ARGS
usage = "usage: julia --project=. hpc/observables_$MODEL.jl [--status] <L> <W> [<L2> <W2> ...] (--status: one point)"
(length(args) >= 2 && iseven(length(args)) && !(status_only && length(args) > 2)) || error(usage)
points = [(args[k], args[k+1]) for k in 1:2:length(args)]   # (L, W) as strings, used verbatim in the file names

param(k) = haskey(ENV, k) ? ENV[k] : error("environment variable $k not set; parameters are set in hpc/condor/sweep_RTFIM.sh")
tag = param("TAG")
data_root = param("DATA_DIR")
n_samples = parse(Int, param("N_SAMPLES"))
obs_version = get(ENV, "OBS_VERSION", "")

function point_files(L_str, W_str)
    folder = joinpath(data_root, MODEL, tag, "L$(L_str)")
    return joinpath(folder, "W$(W_str).jld2"), joinpath(folder, "W$(W_str)_obs.csv")
end

# Header and first row of a CSV as column => value (strings), nothing if the file is missing or malformed
function read_row(file)
    isfile(file) || return nothing
    lines = filter(!isempty, readlines(file))
    length(lines) >= 2 || return nothing
    header, row = split(lines[1], ','), split(lines[2], ',')
    length(header) == length(row) || return nothing
    return Dict(String(h) => String(v) for (h, v) in zip(header, row))
end

function status(statefile, obsfile)
    isfile(statefile) || return "nostate"
    row = read_row(obsfile)
    isnothing(row) && return "compute"
    isempty(obs_version) || get(row, "obs_version", "") == obs_version || return "compute"
    mtime(statefile) > mtime(obsfile) && return "compute"
    stored, exact = tryparse(Int, get(row, "n_samples", "")), tryparse(Bool, get(row, "exact", ""))
    (isnothing(stored) || isnothing(exact)) && return "compute"
    return exact || n_samples <= stored ? "uptodate" : "compute"
end

if status_only
    statefile, obsfile = point_files(points[1]...)
    foreach(println, (tag, statefile, obsfile, status(statefile, obsfile)))
    exit()
end

# ---- Observables
using TensorKit, DisorderKit, Random, Statistics, Printf, Dates

lastor(v) = isempty(v) ? NaN : last(v)

# Write a temporary file and move it in place, so an interrupted job never leaves a partial result
function write_row(file, row)
    clean(x) = replace(string(x), ',' => ' ', '\n' => ' ')
    tmp = file * ".tmp"
    open(tmp, "w") do io
        println(io, join(first.(row), ','))
        println(io, join(clean.(last.(row)), ','))
    end
    mv(tmp, file; force = true)
end

function compute_point(L_str, W_str)
    statefile, obsfile = point_files(L_str, W_str)
    st = status(statefile, obsfile)
    st == "nostate" && error("no state $statefile")
    if st == "uptodate"
        println("Up to date (N_SAMPLES = $n_samples): $obsfile")
        return
    end
    println("RTFIM observables: L = $L_str, W = $W_str, tag $tag, N_SAMPLES = $n_samples")
    println("State: $statefile")
    ψ, meta = DisorderKit.load_state(statefile)
    info, params, cost = meta.info, meta.params, meta.cost
    L, mid = length(ψ), length(ψ) ÷ 2
    Hs = DisorderKit.random_transverse_field_ising(params.Js, params.hs; symmetry = params.symmetry == "Z2" ? Z2Irrep : Trivial)
    X = DisorderKit.random_transverse_field_ising([0.0], [-1.0]; symmetry = params.symmetry == "Z2" ? Z2Irrep : Trivial).Ds[1]   # -h X at h = -1

    later = cost.t_step[.!cost.first]
    t_step = isempty(later) ? lastor(cost.t_step) : median(later)
    run = last(cost.runs)
    uses_gpu = params.device == "gpu"
    base = Pair{String, Any}["L" => L, "W" => W_str, "symmetry" => params.symmetry, "device" => params.device,
        "E" => isempty(info.Es) ? meta.info_warm.Es[end] : info.Es[end], "eps_conv" => lastor(info.ϵsconv),
        "converged" => meta.converged, "nsteps" => meta.nsteps, "parity" => DisorderKit.product_expectation_value(ψ, X),
        "walltime" => sum(r.walltime for r in cost.runs), "t_compile" => sum(r.t_compile for r in cost.runs),
        "t_run" => sum(r.walltime - r.t_compile for r in cost.runs), "t_warm" => sum(r.t_warm for r in cost.runs), "t_step" => t_step,
        "ram_gb" => maximum(r.ram for r in cost.runs) / 2^30,
        "gpu_gb" => uses_gpu ? maximum(r.gpu_mem for r in cost.runs) / 2^30 : "",
        "Dmax" => maximum(DisorderKit.bond_dimensions(ψ)), "runs" => length(cost.runs),
        "host" => join(unique(r.host for r in cost.runs), ' '), "cpu_model" => run.cpu_model, "gpu_model" => run.gpu_model]
    averages = ["S_mid", "S_mid_err", "S_exact", "S_exact_err", "dS", "dS_err", "dE", "dE_err", "S_profile", "S_profile_err",
                "S_exact_profile", "n_samples", "exact"]
    write_row(obsfile, [base; [k => "" for k in averages]; "obs_version" => ""])

    # Per word: S_w(l) of the state and of the exact ground state, and the energy densities of both
    couplings = vec(collect(Iterators.product(params.hs, params.Js)))             # Hamiltonian sector => (h, J)
    J = DisorderKit.FiniteJordanMPO(Hs, ψ.sectors)
    function per_word(w)
        sector = [ψ.sectors[i][w[i]] for i in 1:L]
        E_ff, _, _, S_ff = DisorderKit.RTFIM_free_fermion([couplings[s][1] for s in sector], [couplings[s][2] for s in sector[1:L-1]];
                                                          pairs = Tuple{Int, Int}[])
        S = DisorderKit.conditional_entanglement_entropy(ψ, w)
        E = real(DisorderKit.conditional_energy_moments(ψ, w, J; second = false).E)
        return [S; S_ff; S .- S_ff; (E - E_ff) / L]
    end
    exact = prod(float.(length.(ψ.ps))) <= n_samples
    walltime = @elapsed m, err, _ = DisorderKit.disorder_average(per_word, ψ; n_samples, rng = Xoshiro(1))
    S, S_ex, dS = (m[(k-1)*(L-1)+1:k*(L-1)] for k in 1:3)
    S_err, S_ex_err, dS_err = (err[(k-1)*(L-1)+1:k*(L-1)] for k in 1:3)
    values = Any[S[mid], S_err[mid], S_ex[mid], S_ex_err[mid], dS[mid], dS_err[mid], m[end], err[end], join(S, ';'), join(S_err, ';'),
                 join(S_ex, ';'), n_samples, exact]
    write_row(obsfile, [base; averages .=> values; "obs_version" => obs_version])
    @printf("S(L/2) = %.6f ± %.1e, exact %.6f, difference %.1e ± %.1e, E - E_exact = %.1e, parity %.10f (%s, %.1f s)\n", S[mid], S_err[mid],
            S_ex[mid], dS[mid], dS_err[mid], m[end], last(base[9]), exact ? "exact enumeration" : "$n_samples sampled words", walltime)
    println("Saved $obsfile")
end

failed = Tuple{String, String}[]
for (k, (L_str, W_str)) in enumerate(points)
    println("== $(Dates.format(now(), "HH:MM:SS")) point $k of $(length(points)): L = $L_str, W = $W_str")
    flush(stdout)
    try
        compute_point(L_str, W_str)
    catch e
        push!(failed, (L_str, W_str))
        println(stderr, "ERROR for point L = $L_str, W = $W_str:")
        showerror(stderr, e, catch_backtrace())
        println(stderr)
    end
    flush(stdout); flush(stderr)
end
if !isempty(failed)
    println(stderr, "$(length(failed)) of $(length(points)) point(s) failed: ", join(("L = $L, W = $W" for (L, W) in failed), "; "))
    exit(1)
end
