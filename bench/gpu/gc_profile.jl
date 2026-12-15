# GC diagnostic (docs/gpu-plan.md, "Garbage collection"): where do the dead CuArrays of a GPU linear step come from?
#
# From a stored golden-chain state (shift and residual energy E computed on the CPU, as in linear_step_check.jl), the
# pieces of the implicit linear step run on adapt(CuArray, ψ): the right environments, ten applications of the local
# operator of one label pair, one local solve, the solve of the first bond, its split, and the whole linear step. Each
# piece runs with the contraction allocators off and on (DK.use_contraction_allocators), after a run to compile, and
# reports: the time, the GPU arrays allocated and freed during the piece (eagerly, or by collections during it; the
# difference is left for the GC), the GPU and CPU bytes, and a full collection right after the piece (its result
# dropped): its time and the GPU arrays its finalizers free, i.e. the deferred finalizer cost of the piece.
#
# Usage: julia --project=bench/gpu bench/gpu/gc_profile.jl [--cap n] <state.jld2> ...
using TensorKit, DisorderKit, JLD2, LinearAlgebra, Printf, Random, TimerOutputs
using CUDA, cuTENSOR, Adapt
const DK = DisorderKit

CUDA.functional() || error("CUDA is not functional on $(gethostname())")
CUDA.allowscalar(false)
option(name, default) = (k = findfirst(==(name), ARGS); isnothing(k) ? default : parse(Int, ARGS[k+1]))
cap_arg = option("--cap", 0)
files = filter(a -> endswith(a, ".jld2"), ARGS)
println("host $(gethostname()), Julia $(VERSION), BLAS threads $(BLAS.get_num_threads()), Julia threads $(Threads.nthreads())")
println("GPU: $(CUDA.name(CUDA.device()))")

# GPU allocation statistics of CUDA.@timed, whatever the field names of this CUDA.jl version
field(x, names...) = (for n in names; hasproperty(x, n) && return getproperty(x, n); end; missing)

function measure(name, g)
    GC.gc(true)
    CUDA.synchronize()
    r = CUDA.@timed (g(); CUDA.synchronize(); nothing)
    m = field(r, :gpu_memstats, :gpu_alloc_stats)
    allocs, frees = field(m, :alloc_count), field(m, :free_count)
    gpu_bytes = coalesce(field(m, :alloc_bytes), field(r, :gpu_bytes), 0)
    cpu_bytes = coalesce(field(r, :cpu_bytes, :bytes), 0)
    r = nothing                                    # the result of g is dropped: the collection below frees it too
    rg = CUDA.@timed (GC.gc(true); CUDA.synchronize(); nothing)   # the arrays its finalizers free: dead ones of g
    tgc, gcfrees = rg.time, field(field(rg, :gpu_memstats), :free_count)
    @printf("    %-26s %7.3f s  GPU allocs %7s, freed during %7s, left %7s; %8.1f MiB GPU, %8.1f MiB CPU; full GC after: %.3f s, %s arrays freed\n",
            name, time_of[], string(allocs), string(frees),
            ismissing(allocs) || ismissing(frees) ? "?" : string(allocs - frees), gpu_bytes / 2^20, cpu_bytes / 2^20, tgc,
            string(gcfrees))
end
const time_of = Ref(0.0)
function timed(name, g)
    g()                                            # compile
    GC.gc(true)
    time_of[] = @elapsed (g(); CUDA.synchronize())
    measure(name, g)
end

first_run = true
for file in files
    ψ, params = jldopen(f -> (f["ψ"], f["params"]), file, "r")
    Hs = DK.golden_chain(params.Js)
    L, cap = length(ψ), cap_arg > 0 ? cap_arg : params.maxD
    J = DK.FiniteJordanMPO(Hs, ψ.sectors)
    alg = DK.Groundstate_FiniteImplicitITE(; maxD = cap, filter_cap = get(params, :filter_cap, nothing))
    energy_rank, filter_rank, width = DK.stage_sizes(alg, cap)
    _, E, einfo = DK.normalized_shift_and_energy(ψ, J; energy_rank, filter_max_rank = filter_rank, cross_width = width,
                                                 filter_cap = alg.filter_cap, rng = Xoshiro(1))
    θ, dτ = 0.5, params.Δτ
    @printf("\n== %s: L = %d, cap %d\n", file, L, cap)
    if first_run
        global first_run = false
        r = CUDA.@timed CUDA.zeros(4)
        println("  CUDA.@timed fields: ", propertynames(r), "; memstats fields: ",
                propertynames(coalesce(field(r, :gpu_memstats, :gpu_alloc_stats), (;))))
    end

    ψg = adapt(CuArray, ψ)
    like = ψg[1, 1]
    Kp = DK.on_storage_of(like, DK.hamiltonian_mpo(J; coefficient = θ * dτ, identity_share = 1, onsite_shift = einfo.shift.epsilon))
    Km = DK.on_storage_of(like, DK.hamiltonian_mpo(J; coefficient = -(1 - θ) * dτ, identity_share = 1, onsite_shift = einfo.shift.epsilon))
    Eg = DK.on_storage_of(like, E)
    y = DK.weighted_tensors(ψg)
    lhs, rhs = DK.local_terms(Kp, Km, Eg, θ, dτ)
    x = DK.right_canonicalize!([copy(yi) for yi in y])
    envs() = (lhs = [DK.right_environments(t, x, y) for t in lhs], rhs = [DK.right_environments(t, x, y) for t in rhs])
    GR = envs()
    GL = (lhs = [DK.left_boundary(t, x) for t in lhs], rhs = [DK.left_boundary(t, x) for t in rhs])
    GR2 = (lhs = [G[2] for G in GR.lhs], rhs = [G[2] for G in GR.rhs])
    Θ0 = DK.two_site(x[1][1], x[2][1])
    b = DK.apply_terms(rhs, GL.rhs, GR2.rhs, DK.two_site(y[1][1], y[2][1]), 1, 1, 1)
    solve_bond() = DK.solve_bond(lhs, rhs, GL, GR2, x, y, 1; tol = 1e-10, maxiter = 25)
    Θs, _ = solve_bond()
    q1, q2 = length(x[1]), length(x[2])

    for on in (false, true)
        DK.use_contraction_allocators[] = on
        println("  contraction allocators ", on ? "on" : "off", ":")
        timed("right environments", envs)
        timed("10 operator applications", () -> (f = DK.local_operator(lhs, GL.lhs, GR2.lhs, 1, 1, 1); for _ in 1:10; f(Θ0); end))
        timed("one local solve", () -> DK.local_solve(DK.local_operator(lhs, GL.lhs, GR2.lhs, 1, 1, 1), b, Θ0; tol = 1e-10, maxiter = 25))
        timed("solve of bond 1", solve_bond)
        timed("split of bond 1", () -> DK.split_block(DK.fuse_block(Θs), q1, q2, cap, :right))
        timed("whole linear step", () -> DK.implicit_linear_step(ψg, J, einfo.shift, E; dτ = dτ, θ = θ, maxD = cap))
    end
    DK.use_contraction_allocators[] = true
end
