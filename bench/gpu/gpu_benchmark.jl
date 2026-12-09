# Phase 0 of docs/gpu-plan.md: does a GPU speed up the hot path of the implicit ITE?
#
# 1. Stored local problems (bench/gpu/extract_local_problem.jl): the operator f(Θ) of the two-site linear solve and one
#    full local_solve (KrylovKit CG, GMRES fallback), on the CPU and on the GPU, with the GPU result checked against the
#    CPU one.
# 2. Scaling series with random tensors, for trivial (ComplexSpace, the RTFIM) and Fibonacci (golden chain) bonds of
#    D = 32 … 1024: the MPO term of f(Θ) (DisorderKit.apply_mpo2) and the truncated SVD of the split of the fused block
#    (q = 2 labels on both sites, as split_block). Gives the bond dimension at which the GPU starts to win.
#
# Usage, on a GPU node (UGent: joltik V100, accelgor A100), from the repo root:
#   julia --project=bench/gpu -e 'using Pkg; Pkg.instantiate()'           # once, on the GPU node
#   julia --project=bench/gpu bench/gpu/gpu_benchmark.jl [--cpu-only] [--max-D 1024] [problem.jld2 ...]
# --cpu-only skips everything that needs CUDA (to test the script without a GPU, also with --project=.).
# Timings are the minimum over repeats after a warm-up; GPU timings synchronize (CUDA.@sync).
using TensorKit, DisorderKit, JLD2, LinearAlgebra, Printf, Random
const DK = DisorderKit

cpu_only = "--cpu-only" in ARGS
max_D = let k = findfirst(==("--max-D"), ARGS)
    isnothing(k) ? 1024 : parse(Int, ARGS[k+1])
end
problems = filter(a -> endswith(a, ".jld2"), ARGS)

if !cpu_only
    using CUDA, cuTENSOR, Adapt
    CUDA.functional() || error("CUDA is not functional on $(gethostname()); use --cpu-only")
    CUDA.allowscalar(false)
end
togpu(t) = cpu_only ? t : adapt(CuArray, t)
tocpu(t) = cpu_only ? t : adapt(Array, t)
cpu_only ? (sync(g) = g()) : @eval(sync(g) = CUDA.@sync(g()))   # @eval: the macro exists only once CUDA is loaded

function mintime(g, n)
    sync(g)
    return minimum(@elapsed(sync(g)) for _ in 1:n)
end

println("host $(gethostname()), Julia $(VERSION), BLAS threads $(BLAS.get_num_threads()), Julia threads $(Threads.nthreads())")
cpu_only || println("GPU: $(CUDA.name(CUDA.device())), CUDA runtime $(CUDA.runtime_version())")

# ---- 1. Stored local problems
for file in problems
    p = JLD2.load(file)
    m = p["meta"]
    terms(GLs, GRs, op1, op2) = [(mpo, c, GL, GR, o1, o2) for (mpo, c, GL, GR, o1, o2) in zip(p["lhs_mpo"], p["lhs_coef"], GLs, GRs, op1, op2)]
    apply(ts, Θ) = sum(c * (mpo ? DK.apply_mpo2(Θ, GL, o1, o2, GR) : DK.apply_energy2(Θ, GL, o1, o2, GR)) for (mpo, c, GL, GR, o1, o2) in ts)
    ts = terms(p["GLs"], p["GRs"], p["lhs_op1"], p["lhs_op2"])
    Θ, b = p["Θ0"], p["b"]
    f = x -> apply(ts, x)
    solve(f, b, Θ) = DK.local_solve(f, b, Θ; tol = p["krylov_tol"], maxiter = p["krylov_maxiter"])
    @printf("\n== %s: %s, L = %d, cap %d, bond %d, dim(Θ) = %d\n", file, m.model, m.L, m.cap, m.bond, dim(Θ))
    t_f = mintime(() -> f(Θ), 20)
    t_s = mintime(() -> solve(f, b, Θ), 3)
    @printf("  CPU: f(Θ) %8.3f ms   local_solve %8.1f ms (%d applications)\n", 1e3t_f, 1e3t_s, solve(f, b, Θ)[2].iterations)
    cpu_only && continue
    tg = terms(togpu.(p["GLs"]), togpu.(p["GRs"]), togpu.(p["lhs_op1"]), togpu.(p["lhs_op2"]))
    Θg, bg = togpu(Θ), togpu(b)
    fg = x -> apply(tg, x)
    err_f = norm(tocpu(fg(Θg)) - f(Θ)) / norm(f(Θ))
    t_fg = mintime(() -> fg(Θg), 20)
    xg, ig = solve(fg, bg, Θg)
    x, _ = solve(f, b, Θ)
    t_sg = mintime(() -> solve(fg, bg, Θg), 3)
    @printf("  GPU: f(Θ) %8.3f ms   local_solve %8.1f ms (%d applications)   speedup f %.2fx, solve %.2fx\n",
            1e3t_fg, 1e3t_sg, ig.iterations, t_f / t_fg, t_s / t_sg)
    @printf("  GPU vs CPU: relative difference of f(Θ) %.1e, of the solution %.1e (residual %.1e)\n",
            err_f, norm(tocpu(xg) - x) / norm(x), ig.residual)
end

# ---- 2. Scaling series with random tensors
# Bond space of D states (trivial) or D multiplets split over I and τ as in the golden-chain states (about 40 % I),
# physical space and MPO virtual space as in the RTFIM (ℂ², w = 3) and the golden chain (τ, I×3 ⊕ τ)
series = [("trivial", D -> ℂ^D, ℂ^2, ℂ^3),
          ("Fibonacci", D -> Vect[FibonacciAnyon](:I => round(Int, 0.4D), :τ => D - round(Int, 0.4D)),
           Vect[FibonacciAnyon](:τ => 1), Vect[FibonacciAnyon](:I => 3, :τ => 1))]
Ds = filter(<=(max_D), [32, 64, 128, 256, 512, 1024])
for (name, bond, P, Vw) in series
    @printf("\n== %s bonds: MPO term of f(Θ) and truncated SVD of the q = 2 fused block (times in ms)\n", name)
    @printf("  %6s %10s %10s %8s   %10s %10s %8s\n", "D", "f CPU", "f GPU", "speedup", "SVD CPU", "SVD GPU", "speedup")
    for D in Ds
        rng = Xoshiro(D)
        V = bond(D)
        Θ = randn(rng, ComplexF64, V ⊗ P ⊗ P ← V)
        GL = randn(rng, ComplexF64, V ⊗ Vw' ← V)
        W = randn(rng, ComplexF64, Vw ⊗ P ← P ⊗ Vw)
        GR = randn(rng, ComplexF64, V ⊗ Vw ← V)
        # fused block [x₁ a s₁ s₂ x₂; b] of split_block, with x = ℂ^2 in the trivial sector, split into (x₁ a s₁) ← (s₂ x₂ b)
        X = DK.trivial_space(V, 2)
        F = repartition(randn(rng, ComplexF64, X ⊗ V ⊗ P ⊗ P ⊗ X ← V), 3)
        svd(t) = DK.robust_svd_trunc(t; trunc = truncrank(D) & trunctol(; rtol = 1e-12, p = Inf))
        n = D <= 256 ? 10 : 3
        t_f = mintime(() -> DK.apply_mpo2(Θ, GL, W, W, GR), n)
        t_s = mintime(() -> svd(F), max(1, n ÷ 3))
        if cpu_only
            @printf("  %6d %10.3f %10s %8s   %10.2f %10s %8s\n", D, 1e3t_f, "-", "-", 1e3t_s, "-", "-")
            continue
        end
        Θg, GLg, Wg, GRg, Fg = togpu.((Θ, GL, W, GR, F))
        err = norm(tocpu(DK.apply_mpo2(Θg, GLg, Wg, Wg, GRg)) - DK.apply_mpo2(Θ, GL, W, W, GR)) / norm(DK.apply_mpo2(Θ, GL, W, W, GR))
        err < 1e-10 || @warn "GPU and CPU differ for $name D = $D: relative difference $err"
        t_fg = mintime(() -> DK.apply_mpo2(Θg, GLg, Wg, Wg, GRg), n)
        t_sg = try
            mintime(() -> svd(Fg), max(1, n ÷ 3))
        catch e
            @warn "GPU SVD failed for $name D = $D: $(sprint(showerror, e))" maxlog = 2
            NaN
        end
        @printf("  %6d %10.3f %10.3f %7.2fx   %10.2f %10.2f %7.2fx\n", D, 1e3t_f, 1e3t_fg, t_f / t_fg, 1e3t_s, 1e3t_sg, t_s / t_sg)
    end
end
