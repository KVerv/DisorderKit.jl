# One point (L, W) of a sweep of the random transverse-field Ising chain at its critical point: an open chain of L sites with
#   H_w = -Σᵢ J_{wᵢ} Zᵢ Zᵢ₊₁ - Σᵢ h_{wᵢ} Xᵢ,   h, J ∈ {1, e^{-2W}} with probability 1/2 each (independent),
# critical for every W because h and J have the same distribution (W = 0: the clean Ising chain, c = 1/2). The tensors have
# no symmetry (SYMMETRY = none) or conserve the parity ∏ᵢ Xᵢ (SYMMETRY = Z2); both start from |+…+⟩. The hybrid recipe of
# examples/RTFIM_implicit.jl:
#   1. explicit disorder-normalized imaginary time steps of DTAU_WARM up to τ = TAU_WARM at cap D_WARM,
#   2. implicit Crank-Nicolson steps of DTAU at cap MAXD, at most MAXITER steps, until ϵ_conv ≤ CONVTOL; FILTER_CAP soft-caps
#      |log Z(u)| in their inverse-norm filters.
# DEVICE = gpu runs the linear solve of the implicit steps on the GPU (linear_device = CuArray; needs the environment
# bench/gpu), the rest stays on the CPU. Without a working GPU the job fails: it never falls back to the CPU silently.
#
# Time limit: the implicit steps run one groundstate call at a time, each with its own seed, so a run that is interrupted
# and resumed does the same steps as an uninterrupted one. With JOB_DEADLINE set (unix time, from run_julia.sh), the run stops
# before a step that may not fit in the time left (minus TIME_RESERVE for the observables) and stores the state with
# stopped = "time limit …". The state is also stored every SAVE_SECONDS, marked "interrupted …", so a run that is killed in
# the middle of a step can be resumed too. Submitting the point again continues it.
#
# Usage (from the repo root, normally through hpc/condor/sweep_RTFIM.sh):
#   julia --project=. hpc/RTFIM_HybridITE.jl <L> <W>            run and store (DEVICE = gpu: --project=bench/gpu)
#   julia hpc/RTFIM_HybridITE.jl --path <L> <W>                 only print the tag and the output file
#   julia --project=. hpc/RTFIM_HybridITE.jl --status <L> <W>   print the tag, the output file, the status (run, resume, rerun
#       or uptodate; as in hpc/RandomGoldenChain_HybridITE.jl) and the reason
# <W> is used verbatim in the file names (the sweep formats it %.4f), <L> is an integer.
#
# Environment (required): TAG, SYMMETRY, DEVICE, TAU_WARM, DTAU_WARM, D_WARM, DTAU, MAXD, MAXITER, CONVTOL, DATA_DIR
# Optional: FILTER_CAP (empty or unset: no cap), BLAS_THREADS (default: as many as Julia threads), RESUME (default 1), SEED
#   (default 20266001), JOB_DEADLINE, TIME_RESERVE (s, default 900), SAVE_SECONDS (default 300)
#
# Output: <DATA_DIR>/RTFIM_HybridITE/<TAG>/L<L>/W<W>.jld2, written by DisorderKit.save_state (read ψ with load_state), with
#   the metadata info (per-step diagnostics of the implicit stage), info_warm, converged, nsteps, stopped (nothing, or why the
#   run stopped before it converged or used up MAXITER), params and cost:
#     cost.t_step       wall time of every implicit step (s)      cost.first      it was the first of its job (includes compilation)
#     cost.ram          peak RAM of the process so far (bytes)    cost.gpu_mem    peak GPU memory so far (bytes, 0 without GPU)
#     cost.runs         one entry per job: host, hardware, threads, times (t_compile: Julia's compilation, part of walltime), steps, timer sections, git commit

const MODEL = "RTFIM_HybridITE"

# ---- Parameters and paths (before loading DisorderKit, so --path and --status are fast)
path_only = !isempty(ARGS) && ARGS[1] == "--path"
status_only = !isempty(ARGS) && ARGS[1] == "--status"
args = path_only || status_only ? ARGS[2:end] : ARGS
length(args) == 2 || error("usage: julia --project=. hpc/$MODEL.jl [--path | --status] <L> <W>")
L_str, W_str = args
L = parse(Int, L_str)

param(k) = haskey(ENV, k) ? ENV[k] : error("environment variable $k not set; run parameters are set in hpc/condor/sweep_RTFIM.sh")
tag = param("TAG")
resume_enabled = get(ENV, "RESUME", "1") != "0"
folder = joinpath(param("DATA_DIR"), MODEL, tag, "L$(L)")
filename = joinpath(folder, "W$(W_str).jld2")

if path_only
    println(tag)
    println(filename)
    exit()
end

maxiter = parse(Int, param("MAXITER"))
convtol = parse(Float64, param("CONVTOL"))

# What to do with the stored metadata m (nothing: no readable state) of a point: run, resume, rerun or uptodate, and why
function decide(m, why)
    m === nothing && return "run", why
    ϵ_last = isempty(m.info.ϵsconv) ? Inf : last(m.info.ϵsconv)
    ϵ = "ϵ = $(round(ϵ_last; sigdigits = 2))"
    ϵ_last <= convtol && return "uptodate", "converged: $ϵ ≤ convtol $convtol"
    resume_enabled && m.stopped !== nothing && m.nsteps < maxiter &&
        return "resume", "$(first(split(m.stopped, '\n'))) ($ϵ), continues from the stored state"
    changes = String[]
    maxiter > m.params.maxiter && push!(changes, "maxiter $(m.params.maxiter) → $maxiter")
    convtol < m.params.convtol && push!(changes, "convtol $(m.params.convtol) → $convtol")
    isempty(changes) && return "uptodate", "unconverged ($ϵ), but run with maxiter $(m.params.maxiter) ≥ $maxiter and convtol $(m.params.convtol) ≤ $convtol"
    resume_enabled && maxiter > m.params.maxiter && m.nsteps < maxiter &&
        return "resume", "unconverged ($ϵ), $(join(changes, ", ")), continues from the stored state"
    return "rerun", "unconverged ($ϵ), $(join(changes, ", "))"
end

using JLD2
function stored_meta(filename)
    isfile(filename) || return nothing, "no state"
    try
        return jldopen(f -> f["meta"], filename, "r"), ""
    catch e
        return nothing, "unreadable state: $(sprint(showerror, e))"
    end
end
meta0, why0 = stored_meta(filename)
todo, why = decide(meta0, why0)
if status_only
    foreach(println, (tag, filename, todo, why))
    exit()
end

# ---- Simulation
t_start = time()
Base.cumulative_compile_timing(true)                            # count Julia's compilation time (t_compile), a large part of short runs
compile_start = Base.cumulative_compile_time_ns()[1]
using TensorKit, DisorderKit, TimerOutputs, Dates, LinearAlgebra, Logging, Random
BLAS.set_num_threads(parse(Int, get(ENV, "BLAS_THREADS", string(Threads.nthreads()))))

# Log messages start with the time (HH:MM:SS), so the condor dashboard can show how long a job is in its current step
struct TimestampLogger <: AbstractLogger
    inner::AbstractLogger
end
function Logging.handle_message(l::TimestampLogger, level, message, args...; kwargs...)
    Logging.handle_message(l.inner, level, "$(Dates.format(now(), "HH:MM:SS")) $message", args...; kwargs...)
    flush(stdout); flush(stderr)                                # the live output of a job (condor_tail) is otherwise buffered
end
Logging.shouldlog(l::TimestampLogger, args...) = Logging.shouldlog(l.inner, args...)
Logging.min_enabled_level(l::TimestampLogger) = Logging.min_enabled_level(l.inner)
Logging.catch_exceptions(l::TimestampLogger) = Logging.catch_exceptions(l.inner)
global_logger(TimestampLogger(global_logger()))

W = parse(Float64, W_str)
symmetry = param("SYMMETRY")
symmetry in ("none", "Z2") || error("SYMMETRY = $symmetry should be none or Z2")
device = param("DEVICE")
device in ("cpu", "gpu") || error("DEVICE = $device should be cpu or gpu")
τ_warm = parse(Float64, param("TAU_WARM"))
Δτ_warm = parse(Float64, param("DTAU_WARM"))
D_warm = parse(Int, param("D_WARM"))
Δτ = parse(Float64, param("DTAU"))
maxD = parse(Int, param("MAXD"))
filter_cap = let s = strip(get(ENV, "FILTER_CAP", ""))
    isempty(s) ? nothing : parse(Float64, s)
end
seed0 = parse(Int, get(ENV, "SEED", "20266001"))
save_seconds = parse(Float64, get(ENV, "SAVE_SECONDS", "300"))
# The implicit steps end before `deadline` (unix time, Inf: no limit)
deadline = let s = get(ENV, "JOB_DEADLINE", "")
    isempty(s) ? Inf : parse(Float64, s) - parse(Float64, get(ENV, "TIME_RESERVE", "900"))
end

if device == "gpu"
    using CUDA, cuTENSOR
end
if device == "gpu"
    CUDA.functional() || error("DEVICE = gpu, but CUDA is not functional on $(gethostname())")
    CUDA.allowscalar(false)
    linear_device = CuArray
    gpu_name = CUDA.name(CUDA.device())
    # Highest use of the CUDA memory pool since the start of the process (bytes)
    gpu_peak() = Int(CUDA.attribute(UInt64, CUDA.memory_pool(CUDA.device()), CUDA.MEMPOOL_ATTR_USED_MEM_HIGH))
else
    linear_device, gpu_name = nothing, ""
    gpu_peak() = 0
end

hs = [1.0, exp(-2W)]
Js = [1.0, exp(-2W)]
ps = fill(0.25, 4)                                              # P(h, J), h running fastest
Hs = DisorderKit.random_transverse_field_ising(Js, hs; symmetry = symmetry == "Z2" ? Z2Irrep : Trivial)
n_warm = round(Int, τ_warm / Δτ_warm)

settings = (; L, W, Js, hs, ps, symmetry, device, τ_warm, Δτ_warm, D_warm, Δτ, maxD, filter_cap)
if todo == "resume" && any(k -> !isequal(getfield(meta0.params, k), getfield(settings, k)), keys(settings))
    todo, why = "run", "stored state has other parameters"
end
resuming = todo == "resume"
# A run that is asked for although the state is up to date (POINTS of the sweep script) starts from scratch
n0 = resuming ? meta0.nsteps : 0
# Steps that failed (DomainError) before: the same step with the same seed would fail again, so every failure shifts the seeds
failures = resuming ? meta0.params.failures + startswith(meta0.stopped === nothing ? "" : meta0.stopped, "step") : 0

println("RTFIM, hybrid ITE: L = $L, h, J ∈ {1, $(round(exp(-2W); sigdigits = 4))} (W = $W), symmetry $symmetry, device $device",
        device == "gpu" ? " ($gpu_name)" : "", ", warm-up τ = $τ_warm (Δτ = $Δτ_warm, D = $D_warm), implicit Δτ = $Δτ (D = $maxD, filter cap ",
        "$(something(filter_cap, "none"))), at most $maxiter implicit steps, convtol = $convtol")
println("Output: $filename")
isfinite(deadline) && println("Time limit: the implicit steps end before $(Dates.format(unix2datetime(deadline) + (now() - now(UTC)), "HH:MM:SS"))")

astuple(info) = NamedTuple{fieldnames(typeof(info))}(Tuple(getfield(info, f) for f in fieldnames(typeof(info))))
appended(a::NamedTuple, b::NamedTuple) = NamedTuple{keys(b)}(Tuple(b[k] isa AbstractVector ? vcat(a[k], b[k]) : b[k] for k in keys(b)))
gitcmd(args...) = try readchomp(Cmd(`git -C $(pkgdir(DisorderKit)) $args`)) catch; "unknown" end
commit = gitcmd("rev-parse", "HEAD")
to = TimerOutput()

# 1. Warm-up (skipped when resuming)
if resuming
    println("Resuming from $filename: $why, at most $(maxiter - n0) more implicit steps")
    ψ, _ = DisorderKit.load_state(filename)
    info, info_warm, t_warm = meta0.info, meta0.info_warm, 0.0
    t_step, first_step, ram, gpu_mem, runs = meta0.cost.t_step, meta0.cost.first, meta0.cost.ram, meta0.cost.gpu_mem, meta0.cost.runs
else
    println("Starting from the product state |+…+⟩ ($why)")
    @info "Warm-up: $n_warm explicit steps"
    warmup = DisorderKit.Groundstate_FiniteNormalizedITE(; maxD = D_warm, order = 2, maxiter = n_warm, convtol = 0.0,
                                                         verbosity = 1, timer_output = to, seed = seed0)
    t_warm = @elapsed ψ, _, info_w = DisorderKit.groundstate(DisorderKit.plus_state(Hs, ps, L), Hs, Δτ_warm, warmup)
    info, info_warm = astuple(DisorderKit.FiniteImplicitITEInfo()), astuple(info_w)
    t_step, first_step, ram, gpu_mem, runs = Float64[], Bool[], Int[], Int[], Any[]
    println("Warm-up done: E/L = $(info_warm.Es[end]) after $n_warm steps, $(round(t_warm; digits = 1)) s")
end

# 2. Implicit steps
# Store the state: to a temporary file, moved in place, so an interrupted job never leaves a partial result
function save(stopped)
    run = (; host = gethostname(), cpu_model = Sys.cpu_info()[1].model, gpu_model = gpu_name, threads = Threads.nthreads(),
           blas_threads = BLAS.get_num_threads(), walltime = time() - t_start,
           t_compile = (Base.cumulative_compile_time_ns()[1] - compile_start) / 1e9, t_warm, steps = (n0 + 1, nsteps), ram = Int(Sys.maxrss()),
           gpu_mem = gpu_peak(), timer = TimerOutputs.todict(to), git_commit = commit, julia_version = string(VERSION), date = string(now()))
    converged = !isempty(info.ϵsconv) && info.ϵsconv[end] <= convtol
    params = (; settings..., maxiter, convtol, resumed_from = n0, seed = seed0, failures, tag)
    cost = (; t_step, first = first_step, ram, gpu_mem, runs = vcat(runs, Any[run]))
    mkpath(folder)
    DisorderKit.save_state(filename, ψ; info, info_warm, converged, nsteps, stopped, params, cost)
    return converged
end

@info "Implicit: at most $(maxiter - n0) steps"
nsteps = n0
stopped = nothing
save("interrupted after $nsteps implicit steps")
last_save = time()
t_max = 0.0                                                     # longest step of this job
nothing_to_collect = DisorderKit.Finalizer(Nothing, (ψ, Hs) -> nothing)
while nsteps < maxiter && (isempty(info.ϵsconv) || info.ϵsconv[end] > convtol)
    if time() + 1.25 * t_max > deadline
        global stopped = "time limit reached after $nsteps implicit steps"
        break
    end
    n = nsteps + 1
    @info "Iteration $n, cap = $maxD"
    alg = DisorderKit.Groundstate_FiniteImplicitITE(; maxD, maxiter = 1, convtol = 0.0, filter_cap, timer_output = to,
                                                    seed = seed0 + n + 1_000_000 * failures, linear_device, finalizer = nothing_to_collect)
    t = @elapsed φ, _, info_i = DisorderKit.groundstate(ψ, Hs, Δτ, alg)
    if info_i.stopped !== nothing                               # a failed step: keep the last completed state
        global stopped = replace(info_i.stopped, r"^step 1:" => "step $n:")
        break
    end
    global ψ, nsteps, info = φ, n, appended(info, astuple(info_i))
    push!(first_step, n == n0 + 1)
    push!(t_step, t)
    push!(ram, Int(Sys.maxrss()))
    push!(gpu_mem, gpu_peak())
    global t_max = max(t_max, t)
    @info "Convergence error: (E, dE) = ($(info.Es[end]), $(info.ϵsconv[end]))"
    if time() - last_save > save_seconds
        save("interrupted after $nsteps implicit steps")
        global last_save = time()
    end
end
converged = save(stopped)

stopped === nothing || println("Stopped early: $stopped")
println("Done: E/L = $(isempty(info.Es) ? info_warm.Es[end] : info.Es[end]), $nsteps implicit steps$(n0 > 0 ? " ($n0 stored + $(nsteps - n0) new)" : ""), ",
        "converged = $converged, walltime = $(round(time() - t_start; digits = 1)) s, peak RAM $(round(Sys.maxrss() / 2^30; digits = 2)) GiB",
        device == "gpu" ? ", peak GPU memory $(round(gpu_peak() / 2^30; digits = 2)) GiB" : "")
println("Saved $filename")
show(to; allocations = false, compact = true); println()
