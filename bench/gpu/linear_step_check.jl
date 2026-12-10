# Phase 1 check (docs/gpu-plan.md): implicit_linear_step on a GPU state against the CPU.
#
# From a stored golden-chain state, the shift and the residual energy E are computed on the CPU (as the plan keeps the
# filters there); then the linear step runs once on the CPU state and once on adapt(CuArray, ψ), with scalar indexing
# disallowed. Compares the solve statistics, the energy density and the per-word norms log Z(u) of both results (the
# tensors themselves differ by the gauge of the SVDs, LAPACK vs cuSOLVER), and times both, with the time per section of
# the step (solve, split, environments; on the GPU only indicative, as GPU work is asynchronous and lands in the section
# that waits for it). On the GPU three times: every SVD on the GPU (gpu_svd_min_dim = 0, the default), and with the split
# SVDs of bonds below 1024 on the CPU, with the job's BLAS threads and with one (idle OpenBLAS threads spin for a while
# after a call and can slow down the thread that drives the GPU).
#
# Every variant runs --reps times (default 3), the variants taking turns; reported are the median and the minimum time.
# --cap n solves at cap n instead of the stored one.
#
# Usage: julia --project=bench/gpu bench/gpu/linear_step_check.jl [--cpu-only] [--reps n] [--cap n] <state.jld2> ...
using TensorKit, DisorderKit, JLD2, LinearAlgebra, Printf, Random, Statistics, TimerOutputs
const DK = DisorderKit

cpu_only = "--cpu-only" in ARGS
option(name, default) = (k = findfirst(==(name), ARGS); isnothing(k) ? default : parse(Int, ARGS[k+1]))
nrep, cap_arg = option("--reps", 3), option("--cap", 0)
files = filter(a -> endswith(a, ".jld2"), ARGS)
if !cpu_only
    using CUDA, cuTENSOR, Adapt
    CUDA.functional() || error("CUDA is not functional on $(gethostname()); use --cpu-only")
    CUDA.allowscalar(false)
end
cpu_only ? (sync(g) = g()) : @eval(sync(g) = CUDA.@sync(g()))   # @eval: the macro exists only once CUDA is loaded
println("host $(gethostname()), Julia $(VERSION), BLAS threads $(BLAS.get_num_threads()), Julia threads $(Threads.nthreads())")
cpu_only || println("GPU: $(CUDA.name(CUDA.device()))")

for file in files
    ψ, params = jldopen(f -> (f["ψ"], f["params"]), file, "r")
    Hs = DK.golden_chain(params.Js)
    L, cap = length(ψ), cap_arg > 0 ? cap_arg : params.maxD
    J = DK.FiniteJordanMPO(Hs, ψ.sectors)
    alg = DK.Groundstate_FiniteImplicitITE(; maxD = cap, filter_cap = get(params, :filter_cap, nothing))
    energy_rank, filter_rank, width = DK.stage_sizes(alg, cap)
    _, E, einfo = DK.normalized_shift_and_energy(ψ, J; energy_rank, filter_max_rank = filter_rank, cross_width = width,
                                                 filter_cap = alg.filter_cap, rng = Xoshiro(1))
    words = DK.assessment_words(ψ.ps, 128; rng = Xoshiro(2))
    step(φ; to = TimerOutput()) = DK.implicit_linear_step(φ, J, einfo.shift, E; dτ = params.Δτ, maxD = cap, to)
    @printf("\n== %s: L = %d, cap %d\n", file, L, cap)

    results = []
    svd_default = DK.gpu_svd_min_dim[]
    blas = BLAS.get_num_threads()
    variants = Tuple{String, Function, Int, Int}[("CPU", identity, svd_default, blas)]
    cpu_only || append!(variants, [("GPU, every SVD on the GPU", ψ -> adapt(CuArray, ψ), 0, blas),
                                   ("GPU, gpu_svd_min_dim = 1024", ψ -> adapt(CuArray, ψ), 1024, blas),
                                   ("GPU, gpu_svd_min_dim = 1024, 1 BLAS thread", ψ -> adapt(CuArray, ψ), 1024, 1)])
    # The variants take turns, nrep rounds (tensorval is shared: load from other jobs then hits every variant alike)
    states = [dev(ψ) for (_, dev, _, _) in variants]
    runs = [NamedTuple[] for _ in variants]
    for round in 0:nrep, (k, (name, dev, svd_min, nblas)) in enumerate(variants)
        DK.gpu_svd_min_dim[] = svd_min
        BLAS.set_num_threads(nblas)
        if round == 0                              # compile
            step(states[k])
            continue
        end
        to = TimerOutput()
        t0 = time()
        φ, stats = sync(() -> step(states[k]; to))
        t = time() - t0
        timers = TimerOutputs.todict(to)["inner_timers"]
        sec(key) = haskey(timers, key) ? timers[key]["time_ns"] / 1e9 : 0.0
        push!(runs[k], (; t, solve = sec("solve"), split = sec("split"), environments = sec("environments"), φ, stats))
    end
    for (k, (name, _, _, _)) in enumerate(variants)
        r = runs[k]
        med(f) = median(f.(r))
        φc = DK.to_cpu(r[end].φ)
        s = r[end].stats[end]
        e = DK.energy_density(φc, Hs)
        logZ = DK.normalization_residuals(φc, words)
        @printf("  %s: median %7.2f s, min %7.2f s over %d runs (median solve %.2f, split %.2f, environments %.2f)\n", name,
                med(x -> x.t), minimum(x -> x.t, r), length(r), med(x -> x.solve), med(x -> x.split), med(x -> x.environments))
        @printf("        solves %d, fallbacks %d, misses %d, iterations %d, residual max %.1e, keep max %d\n",
                s.solves, s.fallbacks, s.misses, s.iterations, s.residual_max, s.keep_max)
        @printf("        E/L = %.12f, RMS log Z(u) over %d words = %.3e\n", e, length(words), sqrt(mean(abs2, logZ)))
        push!(results, (; name, t = med(x -> x.t), e, logZ))
    end
    DK.gpu_svd_min_dim[] = svd_default
    BLAS.set_num_threads(blas)
    c = results[1]
    for g in results[2:end]
        @printf("  %s vs CPU: speedup of the medians %.2fx, |ΔE/L| = %.1e, max |Δ log Z(u)| = %.1e\n",
                g.name, c.t / g.t, abs(c.e - g.e), maximum(abs, c.logZ .- g.logZ))
    end
end
