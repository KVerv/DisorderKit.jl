# Phase 1 check (docs/gpu-plan.md): implicit_linear_step on a GPU state against the CPU.
#
# From a stored golden-chain state, the shift and the residual energy E are computed on the CPU (as the plan keeps the
# filters there); then the linear step runs once on the CPU state and once on adapt(CuArray, ψ), with scalar indexing
# disallowed. Compares the solve statistics, the energy density and the per-word norms log Z(u) of both results (the
# tensors themselves differ by the gauge of the SVDs, LAPACK vs cuSOLVER), and times both, with the time per section of
# the step (solve, split, environments; on the GPU only indicative, as GPU work is asynchronous and lands in the section
# that waits for it). On the GPU twice: every SVD on the GPU (gpu_svd_min_dim = 0, the default), and with the split SVDs
# of bonds below 1024 on the CPU.
#
# Usage: julia --project=bench/gpu bench/gpu/linear_step_check.jl [--cpu-only] <state.jld2> [<state.jld2> ...]
using TensorKit, DisorderKit, JLD2, LinearAlgebra, Printf, Random, Statistics, TimerOutputs
const DK = DisorderKit

cpu_only = "--cpu-only" in ARGS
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
    L, cap = length(ψ), params.maxD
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
    variants = Tuple{String, Function, Int}[("CPU", identity, svd_default)]
    cpu_only || append!(variants, [("GPU, every SVD on the GPU", ψ -> adapt(CuArray, ψ), 0),
                                   ("GPU, gpu_svd_min_dim = 1024", ψ -> adapt(CuArray, ψ), 1024)])
    for (name, dev, svd_min) in variants
        DK.gpu_svd_min_dim[] = svd_min
        ψd = dev(ψ)
        step(ψd)                                   # compile
        to = TimerOutput()
        t0 = time()
        φ, stats = sync(() -> step(ψd; to))
        t = time() - t0
        φc = DK.to_cpu(φ)
        s = stats[end]
        e = DK.energy_density(φc, Hs)
        logZ = DK.normalization_residuals(φc, words)
        timers = TimerOutputs.todict(to)["inner_timers"]
        sec(k) = haskey(timers, k) ? timers[k]["time_ns"] / 1e9 : 0.0
        @printf("  %s: %7.2f s (solve %.2f, split %.2f, environments %.2f)\n", name, t, sec("solve"), sec("split"), sec("environments"))
        @printf("        solves %d, fallbacks %d, misses %d, iterations %d, residual max %.1e, keep max %d\n",
                s.solves, s.fallbacks, s.misses, s.iterations, s.residual_max, s.keep_max)
        @printf("        E/L = %.12f, RMS log Z(u) over %d words = %.3e\n", e, length(words), sqrt(mean(abs2, logZ)))
        push!(results, (; name, t, e, logZ))
    end
    DK.gpu_svd_min_dim[] = svd_default
    c = results[1]
    for g in results[2:end]
        @printf("  %s vs CPU: speedup %.2fx, |ΔE/L| = %.1e, max |Δ log Z(u)| = %.1e\n",
                g.name, c.t / g.t, abs(c.e - g.e), maximum(abs, c.logZ .- g.logZ))
    end
end
