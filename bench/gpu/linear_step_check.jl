# Phase 1 check (docs/gpu-plan.md): implicit_linear_step on a GPU state against the CPU.
#
# From a stored golden-chain state, the shift and the residual energy E are computed on the CPU (as the plan keeps the
# filters there); then the linear step runs once on the CPU state and once on adapt(CuArray, ψ), with scalar indexing
# disallowed. Compares the solve statistics, the energy density and the per-word norms log Z(u) of both results (the
# tensors themselves differ by the gauge of the SVDs, LAPACK vs cuSOLVER), and times both.
#
# Usage: julia --project=bench/gpu bench/gpu/linear_step_check.jl [--cpu-only] <state.jld2> [<state.jld2> ...]
using TensorKit, DisorderKit, JLD2, LinearAlgebra, Printf, Random, Statistics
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
    step(φ) = DK.implicit_linear_step(φ, J, einfo.shift, E; dτ = params.Δτ, maxD = cap)
    @printf("\n== %s: L = %d, cap %d\n", file, L, cap)

    results = []
    devices = cpu_only ? [("CPU", identity)] : [("CPU", identity), ("GPU", ψ -> adapt(CuArray, ψ))]
    for (name, dev) in devices
        ψd = dev(ψ)
        step(ψd)                                   # compile
        t0 = time()
        φ, stats = sync(() -> step(ψd))
        t = time() - t0
        φc = DK.to_cpu(φ)
        s = stats[end]
        e = DK.energy_density(φc, Hs)
        logZ = DK.normalization_residuals(φc, words)
        @printf("  %s: %7.1f s   solves %d, fallbacks %d, misses %d, iterations %d, residual max %.1e, keep max %d\n",
                name, t, s.solves, s.fallbacks, s.misses, s.iterations, s.residual_max, s.keep_max)
        @printf("        E/L = %.12f, RMS log Z(u) over %d words = %.3e\n", e, length(words), sqrt(mean(abs2, logZ)))
        push!(results, (; t, e, logZ))
    end
    if length(results) == 2
        c, g = results
        @printf("  GPU vs CPU: speedup %.2fx, |ΔE/L| = %.1e, max |Δ log Z(u)| = %.1e\n",
                c.t / g.t, abs(c.e - g.e), maximum(abs, c.logZ .- g.logZ))
    end
end
