# Observables of points (L, a) of a hpc/RandomGoldenChain_HybridITE.jl sweep, written to a one-row CSV next to every
# state:
#   E, eps_conv, converged, nsteps         from the stored run (energy density and convergence of the implicit stage)
#   S_mid, S_mid_err                       S̄(L/2) = 𝔼_w S_w(L/2), the disorder-averaged entanglement entropy of the
#                                          middle bond, and its standard error (0 if the words are enumerated)
#   S_profile, S_profile_err               S̄(l) and its standard error for every bond l = 1..L-1, ';' separated
#   n_samples, exact, obs_version
# The averages use DisorderKit.disorder_average: every word is enumerated exactly if 2^(L-1) ≤ N_SAMPLES, else
# N_SAMPLES words are sampled.
#
# Usage (from the repo root, normally inside the sweep job or through hpc/condor/obs_RGC.sh):
#   julia --project=. hpc/observables_RandomGoldenChain_HybridITE.jl <L1> <a1> [<L2> <a2> ...]   compute and store
#       (every point is tried, a failing one does not stop the others, the exit code is 1 if any failed)
#   julia hpc/observables_RandomGoldenChain_HybridITE.jl --status <L> <a>   print the tag, the state file, the
#       observables file and the status: nostate, uptodate or compute
#
# Environment (required): TAG, DATA_DIR (as for the ITE, so the paths match), N_SAMPLES
# Optional: OBS_VERSION (version stamp of this script, `git hash-object` of it)
#
# Status compute if there is no readable observables file, its obs_version differs, the state is newer than it, or
# its words were sampled and N_SAMPLES is now larger.

const MODEL = "RandomGoldenChain_HybridITE"

# ---- Parameters, paths and status (before loading any package, so --status is fast)
status_only = !isempty(ARGS) && ARGS[1] == "--status"
args = status_only ? ARGS[2:end] : ARGS
usage = "usage: julia --project=. hpc/observables_$MODEL.jl [--status] <L> <a> [<L2> <a2> ...] (--status: one point)"
(length(args) >= 2 && iseven(length(args)) && !(status_only && length(args) > 2)) || error(usage)
points = [(args[k], args[k+1]) for k in 1:2:length(args)]   # (L, a) as strings, used verbatim in the file names

param(k) = haskey(ENV, k) ? ENV[k] : error("environment variable $k not set; parameters are set in hpc/condor/sweep_RGC.sh")
tag = param("TAG")
data_root = param("DATA_DIR")
n_samples = parse(Int, param("N_SAMPLES"))
obs_version = get(ENV, "OBS_VERSION", "")

function point_files(L_str, a_str)
    folder = joinpath(data_root, MODEL, tag, "L$(L_str)")
    return joinpath(folder, "a$(a_str).jld2"), joinpath(folder, "a$(a_str)_obs.csv")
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
    println(tag)
    println(statefile)
    println(obsfile)
    println(status(statefile, obsfile))
    exit()
end

# ---- Observables
using TensorKit, DisorderKit, Random, JLD2, Printf, Dates

lastor(v) = isempty(v) ? NaN : last(v)

function compute_point(L_str, a_str)
    statefile, obsfile = point_files(L_str, a_str)
    st = status(statefile, obsfile)
    st == "nostate" && error("no state $statefile")
    if st == "uptodate"
        println("Up to date (N_SAMPLES = $n_samples): $obsfile")
        return
    end
    L = parse(Int, L_str)
    println("Random golden chain observables: L = $L, a = $a_str, tag $tag, N_SAMPLES = $n_samples")
    println("State: $statefile")
    data = load(statefile)
    ψ, info = data["ψ"], data["info"]
    exact = prod(float.(length.(ψ.ps))) <= n_samples
    walltime = @elapsed S, S_err, _ = DisorderKit.disorder_average(w -> DisorderKit.conditional_entanglement_entropy(ψ, w), ψ;
                                                                    n_samples, rng = Xoshiro(1))
    mid = L ÷ 2
    columns = ["L", "a", "E", "eps_conv", "converged", "nsteps", "S_mid", "S_mid_err", "S_profile", "S_profile_err",
               "n_samples", "exact", "obs_version"]
    row = Any[L, a_str, lastor(info.Es), lastor(info.ϵsconv), get(data, "converged", false), get(data, "nsteps", -1),
              S[mid], S_err[mid], join(S, ';'), join(S_err, ';'), n_samples, exact, obs_version]

    # Write to a temporary file and move it in place, so an interrupted job never leaves a partial result
    tmp = obsfile * ".tmp"
    open(tmp, "w") do io
        println(io, join(columns, ','))
        println(io, join(string.(row), ','))
    end
    mv(tmp, obsfile; force = true)
    @printf("S(L/2) = %.6f ± %.1e (%s, %.1f s)\n", S[mid], S_err[mid], exact ? "exact enumeration" : "$n_samples sampled words", walltime)
    println("Saved $obsfile")
end

failed = Tuple{String, String}[]
for (k, (L_str, a_str)) in enumerate(points)
    println("== $(Dates.format(now(), "HH:MM:SS")) point $k of $(length(points)): L = $L_str, a = $a_str")
    flush(stdout)
    try
        compute_point(L_str, a_str)
    catch e
        push!(failed, (L_str, a_str))
        println(stderr, "ERROR for point L = $L_str, a = $a_str:")
        showerror(stderr, e, catch_backtrace())
        println(stderr)
    end
    flush(stdout); flush(stderr)
end
if !isempty(failed)
    println(stderr, "$(length(failed)) of $(length(points)) point(s) failed: ", join(("L = $L, a = $a" for (L, a) in failed), "; "))
    exit(1)
end
