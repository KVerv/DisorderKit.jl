# Phase 3 profile (docs/gpu-plan.md): where the time of the split of the implicit linear step goes, CPU against GPU.
#
# From a stored state, the per-pair two-site blocks Θs[u₁, u₂] of the weighted cores at the middle bond (the sizes the
# sweep sees there), then the pieces of split_block(fuse_block(Θs)) one by one, each repeated and synchronized: the
# sector kets, fuse_block, the truncated SVD, S * Vh, split_left and split_right, and the whole split. On the GPU also a
# CUDA profile of one whole split (host and device time per call).
#
# Usage: julia --project=bench/gpu bench/gpu/split_profile.jl [--cpu-only] <state.jld2> [<state.jld2> ...]
using TensorKit, DisorderKit, JLD2, LinearAlgebra, Printf, Statistics
using MatrixAlgebraKit
using MatrixAlgebraKit: truncrank, trunctol
const DK = DisorderKit

cpu_only = "--cpu-only" in ARGS
files = filter(a -> endswith(a, ".jld2"), ARGS)
if !cpu_only
    using CUDA, cuTENSOR, Adapt
    CUDA.functional() || error("CUDA is not functional on $(gethostname()); use --cpu-only")
    CUDA.allowscalar(false)
end
cpu_only ? (sync(g) = g()) : @eval(sync(g) = CUDA.@sync(g()))   # @eval: the macros exist only once CUDA is loaded
cpu_only || @eval(profile(g) = CUDA.@profile(g()))
println("host $(gethostname()), Julia $(VERSION), BLAS threads $(BLAS.get_num_threads()), Julia threads $(Threads.nthreads())")
cpu_only || println("GPU: $(CUDA.name(CUDA.device()))")

# Median time in ms of n synchronized calls of g (after one call to compile)
function ms(g; n = 20)
    sync(g)
    return 1e3 * median([(t0 = time(); sync(g); time() - t0) for _ in 1:n])
end

for file in files
    ψ, params = jldopen(f -> (f["ψ"], f["params"]), file, "r")
    L, cap = length(ψ), params.maxD
    i = L ÷ 2
    variants = Tuple{String, Function}[("CPU", identity)]
    cpu_only || push!(variants, ("GPU", φ -> adapt(CuArray, φ)))
    for (name, dev) in variants
        x = DK.weighted_tensors(dev(ψ))
        q1, q2 = length(x[i]), length(x[i+1])
        Θs = [DK.two_site(x[i][u1], x[i+1][u2]) for u1 in 1:q1, u2 in 1:q2]
        Θ = DK.fuse_block(Θs)
        trunc = truncrank(cap) & trunctol(; rtol = 1e-12, p = Inf)
        U, S, Vh, = DK.robust_svd_trunc(repartition(Θ, 3); trunc)
        R = repartition(S * Vh, 3)
        @printf("\n== %s, %s: L = %d, bond %d, q = (%d, %d), Θ %s, kept %d\n", file, name, L, i, q1, q2,
                join(size(DK.dense_block(repartition(Θ, 3))), "×"), DK.bond_dim(domain(U)))
        rows = [("sector_ket (one)", () -> DK.sector_ket(Θ, q1, 1)),
                ("fuse_block", () -> DK.fuse_block(Θs)),
                ("repartition(Θ, 3)", () -> repartition(Θ, 3)),
                ("robust_svd_trunc", () -> DK.robust_svd_trunc(repartition(Θ, 3); trunc)),
                ("S * Vh", () -> S * Vh),
                ("split_left", () -> DK.split_left(U, q1)),
                ("split_right", () -> DK.split_right(R, q2)),
                ("norm(Θ)", () -> norm(Θ)),
                ("whole split", () -> DK.split_block(DK.fuse_block(Θs), q1, q2, cap, :right))]
        for (what, g) in rows
            @printf("  %-20s %9.3f ms\n", what, ms(g))
        end
        if name == "GPU"                           # the cuSOLVER SVD algorithms, against the singular values on the CPU
            σ_cpu = DK.dense_block(DK.robust_svd_trunc(DK.to_cpu(repartition(Θ, 3)); trunc)[2]).diag
            for alg in (MatrixAlgebraKit.CUSOLVER_QRIteration(), MatrixAlgebraKit.CUSOLVER_Jacobi(),
                        MatrixAlgebraKit.CUSOLVER_SVDPolar())
                DK.gpu_svd_alg[] = alg
                try
                    t_svd, t_split = ms(() -> DK.robust_svd_trunc(repartition(Θ, 3); trunc)), ms(() -> DK.split_block(DK.fuse_block(Θs), q1, q2, cap, :right))
                    U, S, Vh, = DK.robust_svd_trunc(repartition(Θ, 3); trunc)
                    σ = Array(DK.dense_block(S).diag)
                    err = length(σ) == length(σ_cpu) ? maximum(abs, σ .- σ_cpu) / σ_cpu[1] : NaN
                    rec = norm(U * S * Vh - repartition(Θ, 3)) / norm(Θ)
                    @printf("  %-24s SVD %8.3f ms, whole split %8.3f ms, kept %d, max |Δσ|/σ₁ = %.1e, ‖USVh - Θ‖/‖Θ‖ = %.1e\n",
                            nameof(typeof(alg)), t_svd, t_split, length(σ), err, rec)
                catch e
                    @printf("  %-24s failed: %s\n", nameof(typeof(alg)), first(sprint(showerror, e), 200))
                end
            end
            DK.gpu_svd_alg[] = nothing
        end
        if name == "GPU"
            println("\n  CUDA profile of one whole split:")
            show(stdout, profile(() -> DK.split_block(DK.fuse_block(Θs), q1, q2, cap, :right)))
            println()
        end
    end
end
