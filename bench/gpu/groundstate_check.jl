# Phase 3 check (docs/gpu-plan.md): full implicit ITE steps (groundstate with Groundstate_FiniteImplicitITE) with the
# linear solve on the GPU (linear_device = CuArray, the rest of the step on the CPU) against the CPU.
#
# From a stored golden-chain state, `--steps` implicit steps (default 3, convtol 0 so all of them run) at the stored cap
# or at `--cap n`, with the stored settings and seed; once with every step on the CPU and once with linear_device =
# CuArray, after one step of each to compile. Compares per step the energy density, the RMS log Z(u), the linear solve
# statistics and whether the norm reset ran, and times the sections of the run (the GPU sections only indicative).
#
# Usage: julia --project=bench/gpu bench/gpu/groundstate_check.jl [--cpu-only] [--steps n] [--cap n] <state.jld2> ...
using TensorKit, DisorderKit, JLD2, LinearAlgebra, Printf, Random, Statistics, TimerOutputs
const DK = DisorderKit

cpu_only = "--cpu-only" in ARGS
option(name, default) = (k = findfirst(==(name), ARGS); isnothing(k) ? default : parse(Int, ARGS[k+1]))
nsteps, cap_arg = option("--steps", 3), option("--cap", 0)
files = filter(a -> endswith(a, ".jld2"), ARGS)
if !cpu_only
    using CUDA, cuTENSOR, Adapt
    CUDA.functional() || error("CUDA is not functional on $(gethostname()); use --cpu-only")
    CUDA.allowscalar(false)
end
println("host $(gethostname()), Julia $(VERSION), BLAS threads $(BLAS.get_num_threads()), Julia threads $(Threads.nthreads())")
cpu_only || println("GPU: $(CUDA.name(CUDA.device()))")

# Time in s of the timer at path (a list of nested section names), 0 if absent
function seconds(to::TimerOutput, path...)
    d = TimerOutputs.todict(to)
    for k in path
        haskey(d["inner_timers"], k) || return 0.0
        d = d["inner_timers"][k]
    end
    return d["time_ns"] / 1e9
end

for file in files
    ψ, params = jldopen(f -> (f["ψ"], f["params"]), file, "r")
    Hs = DK.golden_chain(params.Js)
    L, cap = length(ψ), cap_arg > 0 ? cap_arg : params.maxD
    @printf("\n== %s: L = %d, cap %d, %d steps of dτ = %g\n", file, L, cap, nsteps, params.Δτ)
    run(device, steps, to) = DK.groundstate(ψ, Hs, params.Δτ,
                                            DK.Groundstate_FiniteImplicitITE(; maxD = cap, maxiter = steps, convtol = 0.0,
                                                                             filter_cap = get(params, :filter_cap, nothing),
                                                                             seed = params.seed + 1, timer_output = to,
                                                                             linear_device = device))
    variants = Tuple{String, Any}[("CPU", nothing)]
    cpu_only || push!(variants, ("GPU linear solve", CuArray))
    results = []
    for (name, device) in variants
        run(device, 1, TimerOutput())                  # compile
        to = TimerOutput()
        GC.gc()
        r = @timed run(device, nsteps, to)
        _, _, info = r.value
        t = r.time
        s(path...) = seconds(to, "implicit_step", path...)
        @printf("  %s: %8.2f s (GC %.2f s); per step: shift and energy %.2f, linear step %.2f (solve %.2f, split %.2f, environments %.2f, to device %.2f, to CPU %.2f), reset filter %.2f, reset projection %.2f; energy density %.2f, assessment %.2f\n",
                name, t, r.gctime, s("shift_and_energy") / nsteps, s("linear_step") / nsteps, s("linear_step", "solve") / nsteps,
                s("linear_step", "split") / nsteps, s("linear_step", "environments") / nsteps, s("linear_step", "to_device") / nsteps,
                s("linear_step", "to_cpu") / nsteps, s("reset_filter") / nsteps, s("reset_projection") / nsteps,
                seconds(to, "energy_density") / (nsteps + 1), seconds(to, "assess_normalization") / nsteps)
        isnothing(info.stopped) || println("    stopped: ", info.stopped)
        for k in eachindex(info.Es)
            @printf("    step %d: E/L = %.12f, RMS log Z = %.3e, reset %s, misses %d, fallbacks %d, residual max %.1e, bonds max %d\n",
                    k, info.Es[k], info.residual_rms[k], info.reset[k], info.linear_misses[k], info.linear_fallbacks[k],
                    info.linear_residual_max[k], maximum(info.bond_dimensions[k]))
        end
        push!(results, (; name, t, info))
    end
    c = results[1]
    for g in results[2:end]
        n = min(length(c.info.Es), length(g.info.Es))
        @printf("  %s vs CPU: speedup %.2fx, max |ΔE/L| = %.1e, max |Δ RMS log Z| = %.1e, same resets %s, same misses %s\n",
                g.name, c.t / g.t, maximum(abs, c.info.Es[1:n] .- g.info.Es[1:n]),
                maximum(abs, c.info.residual_rms[1:n] .- g.info.residual_rms[1:n]), c.info.reset[1:n] == g.info.reset[1:n],
                c.info.linear_misses[1:n] == g.info.linear_misses[1:n])
    end
end
