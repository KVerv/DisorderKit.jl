# Phase 0 of docs/gpu-plan.md: the local two-site problem of the implicit linear step, extracted from a stored state.
#
# The stored timers of the golden-chain sweep (L ≥ 32, D = 64) put ~60 % of the wall time in linear_step > solve: one
# KrylovKit linsolve per bond and label pair, whose operator f(Θ) = Σ_t apply_term(t, Θ, GL_t, GR_t) is a handful of
# small planar contractions. This script rebuilds exactly that operator for the bond (L/2, L/2+1) and the label pair
# (1, 1), times it on the CPU (one f(Θ) per term, and one full local_solve), and saves the tensors to a JLD2 file that
# bench/gpu/gpu_benchmark.jl times on a GPU.
#
# Usage (from the repo root):
#   julia --project=. bench/gpu/extract_local_problem.jl <stored state .jld2> <output .jld2> [model]
# model: golden (default; the hpc/RandomGoldenChain_HybridITE.jl output, Js from its params) or rtfim (params.Js, params.hs)
using TensorKit, DisorderKit, JLD2, LinearAlgebra, Printf, Random, Statistics
const DK = DisorderKit

length(ARGS) in (2, 3) || error("usage: julia --project=. bench/gpu/extract_local_problem.jl <state.jld2> <out.jld2> [golden|rtfim]")
infile, outfile = ARGS[1], ARGS[2]
model = length(ARGS) == 3 ? ARGS[3] : "golden"

ψ, params = jldopen(f -> (f["ψ"], f["params"]), infile, "r")
Hs = model == "golden" ? DK.golden_chain(params.Js) : DK.random_transverse_field_ising(params.Js, params.hs)
L, cap, Δτ = length(ψ), params.maxD, params.Δτ
θ = 0.5
alg = DK.Groundstate_FiniteImplicitITE(; maxD = cap, filter_cap = get(params, :filter_cap, nothing))
energy_rank, filter_rank, width = DK.stage_sizes(alg, cap)
@printf("%s, L = %d, cap %d (energy rank %d, filter rank %d, cross width %d), sectors %s, BLAS threads %d\n",
        infile, L, cap, energy_rank, filter_rank, width, sectortype(ψ[1, 1]), BLAS.get_num_threads())

# The terms of M₊ and M₋ as in implicit_linear_step
J = DK.FiniteJordanMPO(Hs, ψ.sectors)
_, E, einfo = DK.normalized_shift_and_energy(ψ, J; energy_rank, filter_max_rank = filter_rank, cross_width = width,
                                             filter_cap = alg.filter_cap, rng = Xoshiro(1))
Kp = DK.hamiltonian_mpo(J; coefficient = θ * Δτ, identity_share = 1, onsite_shift = einfo.shift.epsilon)
Km = DK.hamiltonian_mpo(J; coefficient = -(1 - θ) * Δτ, identity_share = 1, onsite_shift = einfo.shift.epsilon)
lhs, rhs = DK.local_terms(Kp, Km, E, θ, Δτ)

# Environments of the middle bond, with x = y = the right-canonical weighted cores (the start of the first sweep)
y = DK.weighted_tensors(ψ)
x = DK.right_canonicalize!([copy(yi) for yi in y])
i, u1, u2 = L ÷ 2, 1, 1
GLs = [DK.left_environments(t, x, y)[i] for t in lhs]
GRs = [DK.right_environments(t, x, y)[i+1] for t in lhs]
GLr = [DK.left_environments(t, x, y)[i] for t in rhs]
GRr = [DK.right_environments(t, x, y)[i+1] for t in rhs]
b = DK.apply_terms(rhs, GLr, GRr, DK.two_site(y[i][u1], y[i+1][u2]), i, u1, u2)
Θ0 = DK.two_site(x[i][u1], x[i+1][u2])
f = Θ -> DK.apply_terms(lhs, GLs, GRs, Θ, i, u1, u2)

# Sizes: Θ[a s₁ s₂; b] and its blocks (one dense matrix per coupled sector)
blocksizes = [(c, size(block(Θ0, c))) for c in blocksectors(Θ0)]
println("Θ: ", space(Θ0))
println("Θ blocks: ", join(["$c => $(s[1])×$(s[2])" for (c, s) in blocksizes], ", "), "  (total dim(Θ) = $(dim(Θ0)))")
for (t, GL, GR) in zip(lhs, GLs, GRs)
    println(t.mpo ? "MPO term" : "energy term", ": GL ", space(GL), ", GR ", space(GR))
end

# Timings (minimum of n runs after a warm-up)
function mintime(g, n)
    g()
    return minimum(@elapsed(g()) for _ in 1:n)
end
n = 20
t_terms = [mintime(() -> DK.apply_term(t, Θ0, GL, GR, i, u1, u2), n) for (t, GL, GR) in zip(lhs, GLs, GRs)]
t_f = mintime(() -> f(Θ0), n)
t_solve = mintime(() -> DK.local_solve(f, b, Θ0; tol = alg.krylov_tol, maxiter = alg.krylov_maxiter), 5)
_, sinfo = DK.local_solve(f, b, Θ0; tol = alg.krylov_tol, maxiter = alg.krylov_maxiter)
@printf("CPU f(Θ): %.3f ms (terms: %s ms);  local_solve: %.1f ms, %d operator applications, residual %.1e, fallback %s\n",
        1e3t_f, join([@sprintf("%.3f", 1e3t) for t in t_terms], ", "), 1e3t_solve, sinfo.iterations, sinfo.residual, sinfo.fallback)
blas_default = BLAS.get_num_threads()
BLAS.set_num_threads(1)
t_f1 = mintime(() -> f(Θ0), n)
@printf("CPU f(Θ) with 1 BLAS thread: %.3f ms (ratio to the default: %.2f)\n", 1e3t_f1, t_f1 / t_f)

mkpath(dirname(abspath(outfile)))
jldsave(outfile; Θ0, b, lhs_mpo = [t.mpo for t in lhs], lhs_coef = [t.coef for t in lhs],
        lhs_op1 = [t.ops[i][u1] for t in lhs], lhs_op2 = [t.ops[i+1][u2] for t in lhs], GLs, GRs,
        krylov_tol = alg.krylov_tol, krylov_maxiter = alg.krylov_maxiter,
        meta = (; source = infile, model, L, cap, bond = i, pair = (u1, u2), cpu_f_ms = 1e3t_f, cpu_f_1blas_ms = 1e3t_f1,
                cpu_solve_ms = 1e3t_solve, solve_iterations = sinfo.iterations, hostname = gethostname(),
                blas_default))
println("Saved the local problem to $outfile")
