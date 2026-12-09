# Follow-up spike of Phase 0 (docs/gpu-plan.md): why the GPU local_solve is slower than the CPU one although its
# operator is 5× faster, and whether a different solver layout fixes it.
#
# A. Vector operations of a Krylov solver (dot, norm, axpy!, rmul!) on Θ: TensorMap (one call per sector block, a host
#    sync per scalar) against its flat data vector (one call), CPU and GPU.
# B. The stored local problem (all label pairs of the bond): the current local_solve (CG, GMRES fallback), CG only and
#    GMRES only, with TensorMap or flat Krylov vectors; and the q² pairs of the bond solved one after another or as one
#    batched block-diagonal system (one set of vector operations per iteration for all pairs).
# C. A CUDA profile of the current local_solve on the GPU (top of the host-side API and device-kernel tables).
# D. Cost per CG iteration at D = 64, 128, 256 (random tensors, a fixed number of iterations), TensorMap vs flat.
#
# Flat vectors drop TensorKit's dim(c) weights from the inner product. The operator maps every coupled-sector block to
# itself (it is a symmetric map), so it stays Hermitian and CG stays valid; only the norm used for the tolerance changes.
#
# Usage: julia --project=bench/gpu bench/gpu/solver_spike.jl [--cpu-only] [--max-D 256] <problem.jld2>
using TensorKit, DisorderKit, JLD2, LinearAlgebra, Printf, Random
import KrylovKit
const DK = DisorderKit

cpu_only = "--cpu-only" in ARGS
max_D = let k = findfirst(==("--max-D"), ARGS)
    isnothing(k) ? 256 : parse(Int, ARGS[k+1])
end
problem = only(filter(a -> endswith(a, ".jld2"), ARGS))

if !cpu_only
    using CUDA, cuTENSOR, Adapt
    CUDA.functional() || error("CUDA is not functional on $(gethostname()); use --cpu-only")
    CUDA.allowscalar(false)
end
togpu(t) = adapt(CuArray, t)
tocpu(t) = adapt(Array, t)
cpu_only ? (sync(g) = g()) : @eval(sync(g) = CUDA.@sync(g()))

function mintime(g, n)
    sync(g)
    return minimum(@elapsed(sync(g)) for _ in 1:n)
end

println("host $(gethostname()), Julia $(VERSION), BLAS threads $(BLAS.get_num_threads())")
cpu_only || println("GPU: $(CUDA.name(CUDA.device()))")
devices = cpu_only ? [("CPU", identity)] : [("CPU", identity), ("GPU", togpu)]

# Flat views: the data vector of a TensorMap, and back (no copies)
flat(t::TensorMap) = t.data
unflat(v, V) = TensorMap{eltype(v)}(v, V)
flat_operator(f, V) = v -> flat(f(unflat(v, V)))

# Solvers. The current one (DK.local_solve) needs TensorMaps (dim(b)); the others take any vector type
cg(f, b, x0; tol, maxiter) = KrylovKit.linsolve(f, b, x0, KrylovKit.CG(; maxiter, tol = tol * norm(b), verbosity = 0))
gmres(f, b, x0; tol, maxiter, krylovdim) =
    KrylovKit.linsolve(f, b, x0, KrylovKit.GMRES(; krylovdim, maxiter = max(1, cld(maxiter, 25)), tol = tol * norm(b), verbosity = 0))
relres(f, b, x) = norm(b - f(x)) / norm(b)

# ---- Problem
p = JLD2.load(problem)
haskey(p, "pairs") || error("$problem has no pair data: re-extract it with bench/gpu/extract_local_problem.jl")
tol, maxiter = p["krylov_tol"], p["krylov_maxiter"]
apply(ts, Θ) = sum(c * (mpo ? DK.apply_mpo2(Θ, GL, o1, o2, GR) : DK.apply_energy2(Θ, GL, o1, o2, GR)) for (mpo, c, GL, GR, o1, o2) in ts)
function pair_problems(dev)
    GLs, GRs = dev.(p["GLs"]), dev.(p["GRs"])
    map(eachindex(p["pairs"])) do k
        ts = collect(zip(p["lhs_mpo"], p["lhs_coef"], GLs, GRs, dev.(p["pair_op1"][k]), dev.(p["pair_op2"][k])))
        (f = Θ -> apply(ts, Θ), b = dev(p["pair_b"][k]), x0 = dev(p["pair_Θ0"][k]))
    end
end
V = space(p["Θ0"])
@printf("\n%s: %s, L = %d, cap %d, bond %d, %d label pairs, dim(Θ) = %d (%d stored numbers)\n", problem, p["meta"].model,
        p["meta"].L, p["meta"].cap, p["meta"].bond, length(p["pairs"]), dim(p["Θ0"]), length(flat(p["Θ0"])))

# ---- A. Vector operations
println("\n== A. Krylov vector operations on Θ (µs)")
@printf("  %-4s %-9s %9s %9s %9s %9s\n", "", "vector", "dot", "norm", "axpy!", "rmul!")
for (name, dev) in devices
    x, y = dev(p["pair_b"][1]), dev(p["pair_Θ0"][1])
    for (kind, a, b) in (("TensorMap", x, copy(y)), ("flat", flat(x), copy(flat(y))))
        ts = [mintime(() -> dot(a, b), 200), mintime(() -> norm(a), 200), mintime(() -> axpy!(1e-9, a, b), 200),
              mintime(() -> rmul!(b, 1.0), 200)]
        @printf("  %-4s %-9s %9.1f %9.1f %9.1f %9.1f\n", name, kind, (1e6 .* ts)...)
    end
end

# ---- B. Solver variants on the stored problem
println("\n== B. Solves of the stored problem (time in ms; iterations = operator applications; worst relative residual)")
@printf("  %-4s %-52s %10s %6s %9s\n", "", "variant", "time", "iters", "residual")
for (name, dev) in devices
    P = pair_problems(dev)
    variants = Pair{String, Function}[]
    # one pair, as the timers of the sweep count them
    push!(variants, "pair 1: local_solve (CG → GMRES), TensorMap" => () -> begin
        x, i = DK.local_solve(P[1].f, P[1].b, P[1].x0; tol, maxiter); [(x, i.iterations, P[1])] end)
    push!(variants, "pair 1: CG only, TensorMap" => () -> begin
        x, i = cg(P[1].f, P[1].b, P[1].x0; tol, maxiter); [(x, i.numops, P[1])] end)
    push!(variants, "pair 1: CG only, flat" => () -> begin
        x, i = cg(flat_operator(P[1].f, V), flat(P[1].b), flat(P[1].x0); tol, maxiter); [(unflat(x, V), i.numops, P[1])] end)
    push!(variants, "pair 1: GMRES only (krylovdim 100), TensorMap" => () -> begin
        x, i = gmres(P[1].f, P[1].b, P[1].x0; tol, maxiter, krylovdim = 100); [(x, i.numops, P[1])] end)
    push!(variants, "pair 1: GMRES only (krylovdim 100), flat" => () -> begin
        x, i = gmres(flat_operator(P[1].f, V), flat(P[1].b), flat(P[1].x0); tol, maxiter, krylovdim = 100)
        [(unflat(x, V), i.numops, P[1])] end)
    # all pairs of the bond, as solve_bond
    push!(variants, "all pairs one by one: local_solve, TensorMap" => () -> begin
        [(r = DK.local_solve(q.f, q.b, q.x0; tol, maxiter); (r[1], r[2].iterations, q)) for q in P] end)
    push!(variants, "all pairs one by one: CG only, flat" => () -> begin
        [(r = cg(flat_operator(q.f, V), flat(q.b), flat(q.x0); tol, maxiter); (unflat(r[1], V), r[2].numops, q)) for q in P] end)
    push!(variants, "all pairs batched (block-diagonal): CG only, flat" => () -> begin
        n = length(flat(P[1].b))
        parts(v) = [view(v, (k-1)*n+1:k*n) for k in eachindex(P)]
        F = v -> reduce(vcat, [flat(q.f(unflat(copy(w), V))) for (q, w) in zip(P, parts(v))])
        x, i = cg(F, reduce(vcat, [flat(q.b) for q in P]), reduce(vcat, [flat(q.x0) for q in P]); tol, maxiter = maxiter * length(P))
        [(unflat(copy(w), V), i.numops, q) for (q, w) in zip(P, parts(x))] end)
    for (label, run) in variants
        t = mintime(run, 3)
        res = run()
        @printf("  %-4s %-52s %10.1f %6d %9.1e\n", name, label, 1e3t, sum(r[2] for r in res),
                maximum(relres(r[3].f, r[3].b, r[1]) for r in res))
    end
end

# ---- C. CUDA profile of the current local_solve on the GPU
if !cpu_only
    println("\n== C. CUDA profile of one GPU local_solve (pair 1, current solver)")
    P = pair_problems(togpu)
    DK.local_solve(P[1].f, P[1].b, P[1].x0; tol, maxiter)
    f1, b1, x1 = P[1].f, P[1].b, P[1].x0
    prof = @eval CUDA.@profile trace = false DK.local_solve($f1, $b1, $x1; tol = $tol, maxiter = $maxiter)   # @eval: macro from CUDA
    io = IOBuffer()
    show(IOContext(io, :displaysize => (200, 160)), prof)
    for line in first(split(String(take!(io)), '\n'), 70)
        println("  ", line)
    end
end

# ---- D. Cost per CG iteration against D
println("\n== D. Cost per CG iteration, MPO term + identity, random tensors (ms per iteration, 30 iterations)")
@printf("  %-9s %6s %-4s %12s %12s\n", "bonds", "D", "", "TensorMap", "flat")
series = [("trivial", D -> ℂ^D, ℂ^2, ℂ^3),
          ("Fibonacci", D -> Vect[FibonacciAnyon](:I => round(Int, 0.4D), :τ => D - round(Int, 0.4D)),
           Vect[FibonacciAnyon](:τ => 1), Vect[FibonacciAnyon](:I => 3, :τ => 1))]
for (bname, bond, Pspace, Vw) in series, D in filter(<=(max_D), [64, 128, 256])
    rng = Xoshiro(D)
    Vb = bond(D)
    Θ = randn(rng, ComplexF64, Vb ⊗ Pspace ⊗ Pspace ← Vb)
    GL = randn(rng, ComplexF64, Vb ⊗ Vw' ← Vb)
    W = randn(rng, ComplexF64, Vw ⊗ Pspace ← Pspace ⊗ Vw)
    GR = randn(rng, ComplexF64, Vb ⊗ Vw ← Vb)
    b = randn(rng, ComplexF64, space(Θ))
    for (name, dev) in devices
        Θd, GLd, Wd, GRd, bd = dev.((Θ, GL, W, GR, b))
        f = x -> x + 1e-3 * DK.apply_mpo2(x, GLd, Wd, Wd, GRd)
        its = 30
        alg = KrylovKit.CG(; maxiter = its, tol = 0.0, verbosity = 0)   # tol 0: exactly `its` iterations
        tt = mintime(() -> KrylovKit.linsolve(f, bd, Θd, alg), 2)
        tf = mintime(() -> KrylovKit.linsolve(flat_operator(f, space(Θ)), flat(bd), flat(Θd), alg), 2)
        @printf("  %-9s %6d %-4s %12.3f %12.3f\n", bname, D, name, 1e3tt / its, 1e3tf / its)
    end
end
