# One point (L, a) of a sweep of the random golden chain: Fibonacci anyons τ on an open chain of L sites with
#   H_w = -Σᵢ J_{wᵢ} P_I(i, i+1),   J_{wᵢ} ∈ {1, a} with probability 1/2 each,
# P_I the projector of τ ⊗ τ onto the trivial fusion channel (DisorderKit.golden_chain). The ground state follows the
# hybrid recipe of examples/GoldenChain.jl:
#   1. explicit disorder-normalized imaginary time steps (Groundstate_FiniteNormalizedITE) of DTAU_WARM up to
#      τ = TAU_WARM at cap D_WARM, from a random start (seeded),
#   2. implicit Crank-Nicolson steps (Groundstate_FiniteImplicitITE) of DTAU at cap MAXD, at most MAXITER steps, until
#      ϵ_conv ≤ CONVTOL. FILTER_CAP soft-caps |log Z(u)| in the inverse-norm filters of the implicit steps
#      (c·tanh(log Z/c), the filter_cap of Groundstate_FiniteImplicitITE): with disorder the spread of log Z over the
#      words grows with L, and without a cap the filter fails its probe check (DomainError) at larger L.
# The entanglement entropies are computed afterwards by hpc/observables_RandomGoldenChain_HybridITE.jl.
#
# Usage (from the repo root, normally through hpc/condor/sweep_RGC.sh):
#   julia --project=. hpc/RandomGoldenChain_HybridITE.jl <L> <a>            run and store
#   julia hpc/RandomGoldenChain_HybridITE.jl --path <L> <a>                 only print the tag and the output file
#   julia --project=. hpc/RandomGoldenChain_HybridITE.jl --status <L> <a>   print the tag, the output file, the status
#       (run, resume, rerun or uptodate) and the reason:
#   run       there is no (readable) stored state
#   uptodate  the stored state is converged for this job: final ϵ_conv ≤ CONVTOL
#   resume    it is not, and MAXITER > stored maxiter, or the stored run stopped early (a failed implicit step) after
#             fewer than MAXITER steps (and RESUME ≠ 0): more implicit steps from the stored state
#   rerun     it is not, and CONVTOL < stored convtol only (or RESUME = 0): the rerun starts from scratch
#   uptodate  it is not, but the same settings would give the same result
# <a> is used verbatim in the file names (the sweep formats it %.4f), <L> is an integer.
#
# Environment (required): TAG (the sweep tag, built by the dashboard), TAU_WARM, DTAU_WARM, D_WARM, DTAU, MAXD, MAXITER,
#   CONVTOL, DATA_DIR
# Optional: FILTER_CAP (empty or unset: no cap), BLAS_THREADS (default: as many as Julia threads), RESUME (default 1), SEED (default 20266001: the random
#   start and the randomized compressions; a run from scratch with another SEED gives an independent trajectory)
#
# Output: <DATA_DIR>/RandomGoldenChain_HybridITE/<TAG>/L<L>/a<a>.jld2 with ψ, info (per-step diagnostics of the
#   implicit stage), info_warm (of the warm-up), converged, nsteps (implicit steps), stopped (nothing, or the error of
#   an implicit step that failed: the run then stops and stores the last completed state, unconverged), params and meta

const MODEL = "RandomGoldenChain_HybridITE"

# ---- Parameters and paths (before loading DisorderKit, so --path and --status are fast)
path_only = !isempty(ARGS) && ARGS[1] == "--path"
status_only = !isempty(ARGS) && ARGS[1] == "--status"
args = path_only || status_only ? ARGS[2:end] : ARGS
length(args) == 2 || error("usage: julia --project=. hpc/$MODEL.jl [--path | --status] <L> <a>")
L_str, a_str = args
L = parse(Int, L_str)

param(k) = haskey(ENV, k) ? ENV[k] : error("environment variable $k not set; run parameters are set in hpc/condor/sweep_RGC.sh")
tag = param("TAG")
resume_enabled = get(ENV, "RESUME", "1") != "0"

data_root = param("DATA_DIR")
folder = joinpath(data_root, MODEL, tag, "L$(L)")
filename = joinpath(folder, "a$(a_str).jld2")

if path_only
    println(tag)
    println(filename)
    exit()
end

status_only && isfile(filename) && @eval using JLD2
function status(filename, maxiter, convtol)
    isfile(filename) || return "run", "no state"
    stored = try
        jldopen(filename, "r") do f
            ϵs = f["info"].ϵsconv
            (; maxiter = f["params"].maxiter, convtol = f["params"].convtol, ϵ = isempty(ϵs) ? Inf : last(ϵs),
             stopped = haskey(f, "stopped") && f["stopped"] !== nothing, nsteps = haskey(f, "nsteps") ? f["nsteps"] : length(ϵs))
        end
    catch e
        return "run", "unreadable state: $(sprint(showerror, e))"
    end
    ϵ = "ϵ = $(round(stored.ϵ; sigdigits = 2))"
    stored.ϵ <= convtol && return "uptodate", "converged: $ϵ ≤ convtol $convtol"
    resume_enabled && stored.stopped && stored.nsteps < maxiter &&
        return "resume", "stopped early after $(stored.nsteps) implicit steps ($ϵ), continues from the stored state"
    changes = String[]
    maxiter > stored.maxiter && push!(changes, "maxiter $(stored.maxiter) → $maxiter")
    convtol < stored.convtol && push!(changes, "convtol $(stored.convtol) → $convtol")
    isempty(changes) && return "uptodate", "unconverged ($ϵ), but run with maxiter $(stored.maxiter) ≥ $maxiter and convtol $(stored.convtol) ≤ $convtol"
    resume_enabled && maxiter > stored.maxiter && return "resume", "unconverged ($ϵ), $(join(changes, ", ")), continues from the stored state"
    return "rerun", "unconverged ($ϵ), $(join(changes, ", "))"
end
if status_only
    st, reason = status(filename, parse(Int, param("MAXITER")), parse(Float64, param("CONVTOL")))
    println(tag)
    println(filename)
    println(st)
    println(reason)
    exit()
end

# ---- Simulation
using TensorKit, MPSKit, DisorderKit, TimerOutputs, JLD2, Dates, LinearAlgebra, Logging, Random
BLAS.set_num_threads(parse(Int, get(ENV, "BLAS_THREADS", string(Threads.nthreads()))))

# Log messages start with the time (HH:MM:SS), so the condor dashboard can show how long a job is in its current step
struct TimestampLogger <: AbstractLogger
    inner::AbstractLogger
end
Logging.handle_message(l::TimestampLogger, level, message, args...; kwargs...) =
    Logging.handle_message(l.inner, level, "$(Dates.format(now(), "HH:MM:SS")) $message", args...; kwargs...)
Logging.shouldlog(l::TimestampLogger, args...) = Logging.shouldlog(l.inner, args...)
Logging.min_enabled_level(l::TimestampLogger) = Logging.min_enabled_level(l.inner)
Logging.catch_exceptions(l::TimestampLogger) = Logging.catch_exceptions(l.inner)
global_logger(TimestampLogger(global_logger()))

a = parse(Float64, a_str)
τ_warm = parse(Float64, param("TAU_WARM"))
Δτ_warm = parse(Float64, param("DTAU_WARM"))
D_warm = parse(Int, param("D_WARM"))
Δτ = parse(Float64, param("DTAU"))
maxD = parse(Int, param("MAXD"))
maxiter = parse(Int, param("MAXITER"))
convtol = parse(Float64, param("CONVTOL"))
filter_cap = let s = strip(get(ENV, "FILTER_CAP", ""))
    isempty(s) ? nothing : parse(Float64, s)
end
seed0 = parse(Int, get(ENV, "SEED", "20266001"))
Js = [1.0, a]
ps = [0.5, 0.5]
Hs = DisorderKit.golden_chain(Js)
P = space(Hs.Ds[1], 1)                                          # Vect[FibonacciAnyon](:τ => 1)
V0 = Vect[FibonacciAnyon](:I => 4, :τ => 4)                     # bond space of the random start
n_warm = round(Int, τ_warm / Δτ_warm)

# Initial state of the implicit stage: the stored state if it can be continued (see the header), else a warm-up
function load_resume(filename)
    resume_enabled || return nothing, "RESUME = 0"
    isfile(filename) || return nothing, "no stored state"
    stored = try
        jldopen(filename, "r") do f
            (; ψ = f["ψ"], info = f["info"], info_warm = f["info_warm"], params = f["params"], meta = f["meta"],
             nsteps = f["nsteps"], stopped = haskey(f, "stopped") ? f["stopped"] : nothing)
        end
    catch e
        return nothing, "unreadable stored state: $(sprint(showerror, e))"
    end
    sp = stored.params
    (sp.L == L && sp.Js == Js && sp.ps == ps && sp.τ_warm == τ_warm && sp.Δτ_warm == Δτ_warm && sp.D_warm == D_warm &&
     sp.Δτ == Δτ && sp.maxD == maxD && get(sp, :filter_cap, nothing) == filter_cap) || return nothing, "stored state has other parameters"
    ϵ = isempty(stored.info.ϵsconv) ? Inf : last(stored.info.ϵsconv)
    ϵ <= convtol && return nothing, "stored state is converged (ϵ = $ϵ)"
    stopped = haskey(stored, :stopped) && stored.stopped !== nothing    # a run that stopped early continues within its maxiter
    (sp.maxiter < maxiter || stopped) && stored.nsteps < maxiter || return nothing, "stored state already has maxiter $(sp.maxiter) ≥ $maxiter"
    return stored, "$(stopped ? "stopped early" : "unconverged") after $(stored.nsteps) implicit steps (ϵ = $(round(ϵ; sigdigits = 2)))"
end
stored, why = load_resume(filename)
n0 = stored === nothing ? 0 : stored.nsteps

params = (; L, a, Js, ps, τ_warm, Δτ_warm, D_warm, Δτ, maxD, filter_cap, maxiter, convtol, resumed_from = n0, seed = seed0, tag)
println("Random golden chain, hybrid ITE: L = $L, J ∈ {1, $a} (p = 1/2), warm-up τ = $τ_warm (Δτ = $Δτ_warm, D = $D_warm), ",
        "implicit Δτ = $Δτ (D = $maxD, filter cap $(something(filter_cap, "none"))), at most $maxiter implicit steps, convtol = $convtol")
println("Output: $filename")

astuple(info) = NamedTuple{fieldnames(typeof(info))}(Tuple(getfield(info, f) for f in fieldnames(typeof(info))))
to = TimerOutput()

# 1. Warm-up (skipped when resuming)
if stored === nothing
    println("Starting from a random state ($why)")
    Random.seed!(seed0)
    ψ0 = DisorderKit.FiniteDisorderMPS(FiniteMPS(randn, ComplexF64, L, P, V0), Hs, ps)
    @info "Warm-up: $n_warm explicit steps"
    warmup = DisorderKit.Groundstate_FiniteNormalizedITE(; maxD = D_warm, order = 2, maxiter = n_warm, convtol = 0.0,
                                                         verbosity = 1, timer_output = to, seed = seed0)
    t_warm = @elapsed ψw, _, info_w = DisorderKit.groundstate(ψ0, Hs, Δτ_warm, warmup)
    info_warm = astuple(info_w)
    println("Warm-up done: E/L = $(info_warm.Es[end]) after $n_warm steps, $(round(t_warm; digits = 1)) s")
else
    println("Resuming from $filename: $why, at most $(maxiter - n0) more implicit steps")
    ψw, info_warm, t_warm = stored.ψ, stored.info_warm, 0.0
end

# 2. Implicit steps
@info "Implicit: at most $(maxiter - n0) steps"
implicit = DisorderKit.Groundstate_FiniteImplicitITE(; maxD, maxiter = maxiter - n0, convtol, filter_cap, verbosity = 1,
                                                     timer_output = to, seed = seed0 + 1 + n0)
t_impl = @elapsed ψ, _, info_i = DisorderKit.groundstate(ψw, Hs, Δτ, implicit)

# A failed implicit step stops the run with the last completed state (info.stopped: the error), which is stored as an
# unconverged result: raising MAXITER continues it (with other random streams), nothing is lost
info = astuple(info_i)
# Diagnostics that a stored run predates (filter_retries, loose_resets) are padded with zeros for its steps
merged(k) = k == :stopped ? info[k] :
            haskey(stored.info, k) ? vcat(stored.info[k], info[k]) : vcat(zeros(eltype(info[k]), length(stored.info.Es)), info[k])
stored === nothing || (info = NamedTuple{keys(info)}(Tuple(merged(k) for k in keys(info))))
nsteps = length(info.Es)
converged = info.stopped === nothing && !isempty(info.ϵsconv) && info.ϵsconv[end] <= convtol
stopped = info.stopped

gitcmd(args...) = try readchomp(Cmd(`git -C $(pkgdir(DisorderKit)) $args`)) catch; "unknown" end
meta = (; walltime = t_warm + t_impl, walltime_warm = t_warm, walltime_implicit = t_impl, timer = TimerOutputs.todict(to),
        git_commit = gitcmd("rev-parse", "HEAD"), git_dirty = !isempty(gitcmd("status", "--porcelain", "--untracked-files=no")),
        julia_version = string(VERSION), hostname = gethostname(), threads = Threads.nthreads(),
        blas_threads = BLAS.get_num_threads(), date = string(now()), previous = stored === nothing ? nothing : stored.meta)

# Write to a temporary file and move it in place, so an interrupted job never leaves a partial result
mkpath(folder)
tmp = filename * ".tmp"
jldsave(tmp; ψ, info, info_warm, converged, nsteps, stopped, params, meta)
mv(tmp, filename; force = true)

stopped === nothing || println("Stopped early at implicit $stopped")
println("Done: E/L = $(isempty(info.Es) ? info_warm.Es[end] : info.Es[end]), $nsteps implicit steps$(n0 > 0 ? " ($n0 stored + $(nsteps - n0) new)" : ""), ",
        "converged = $converged, walltime = $(round(t_warm + t_impl; digits = 1)) s")
println("Saved $filename")
show(to; allocations = false, compact = true); println()
