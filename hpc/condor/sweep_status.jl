# Status of the condor sweeps under data/ as JSON, for the dashboard (hpc/condor/dashboard/server.py).
# One Julia call reads every stored state of a sweep, instead of one `--status` call per point.
#
# Usage (from the repo root), with <model> = RGC (the random golden chain, default) or RTFIM:
#   julia --project=. hpc/condor/sweep_status.jl --list            all sweeps: [{model, tag, axes, n_states, n_obs, mtime}]
#   julia --project=. hpc/condor/sweep_status.jl [<model>] <tag>   one sweep:
#     {model, tag, axes: ["L", "a"], points: [{x, y, state, error, converged, stopped, eps, nsteps, maxiter, convtol,
#      resumed_from, seed, mtime, obs, obs_version, values, labels}], planned: [[x, y], ...]}
# Files: data/<folder>/<tag>/L<L>/<Y><y>.jld2 (+ <Y><y>_obs.csv), Y the second axis of the model (RGC: a, RTFIM: W); x = L and y
# are the value strings of the file names (L an integer, y %.4f). `state` is true if the state file exists; `error` is set if it
# cannot be read. `converged` is the stored flag (final ϵ_conv ≤ CONVTOL of that run), `stopped` why the run stopped early
# (the error of a failed implicit step, or the time limit; null: it did not). `obs` is true if the observables file exists,
# `obs_version` the version stamp of the observables script, `values` every numeric column of it (for the dashboard's
# heatmaps) and `labels` the text columns. `planned` are the points of every points file the condor scripts wrote for this
# sweep (logs/.../<tag>/condor[/obs]/points_*.txt), so submitted points without a state are part of the grid too.

# model => folder under data/ and logs/, and the name of the second axis
const MODELS = ("RGC" => (dir = "RandomGoldenChain_HybridITE", y = "a"), "RTFIM" => (dir = "RTFIM_HybridITE", y = "W"))
settings(model) = (k = findfirst(m -> m.first == model, MODELS); isnothing(k) ? error("unknown model $model") : MODELS[k].second)

# Minimal JSON writer (no JSON package in the project)
json(x::AbstractString) = "\"" * escape_string(x) * "\""
json(x::Bool) = x ? "true" : "false"
json(x::Integer) = string(x)
json(x::Real) = isfinite(x) ? string(Float64(x)) : "null"
json(::Nothing) = "null"
json(x::Union{AbstractVector, Tuple}) = "[" * join(map(json, x), ",") * "]"
json(x::AbstractDict) = "{" * join(("$(json(string(k))):$(json(v))" for (k, v) in x), ",") * "}"
json(x::NamedTuple) = "{" * join(("$(json(string(k))):$(json(v))" for (k, v) in pairs(x)), ",") * "}"

dirs(path, re) = isdir(path) ? sort(filter(s -> occursin(re, s) && isdir(joinpath(path, s)), readdir(path))) : String[]

# State files of a sweep folder: (L, y, file), Y the name of the second axis
function statefiles(folder, Y)
    out = Tuple{String, String, String}[]
    for Ld in dirs(folder, r"^L\d+$"), f in readdir(joinpath(folder, Ld))
        m = match(Regex("^$Y(-?[\\d.]+)\\.jld2\$"), f)
        isnothing(m) || push!(out, (Ld[2:end], String(m[1]), joinpath(folder, Ld, f)))
    end
    return out
end

function list_sweeps()
    out = []
    for (model, m) in MODELS, tag in dirs(joinpath("data", m.dir), r".")
        folder = joinpath("data", m.dir, tag)
        states = statefiles(folder, m.y)
        obs = filter(s -> isfile(replace(s[3], r"\.jld2$" => "_obs.csv")), states)
        files = [s[3] for s in states]
        push!(out, (; model, tag, axes = ("L", m.y), n_states = length(states), n_obs = length(obs),
                    mtime = isempty(files) ? mtime(folder) : maximum(mtime, files)))
    end
    return out
end

# obs_version, the numeric columns and the text columns of an observables file (without the profiles)
function read_obs(file)
    lines = filter(!isempty, readlines(file))
    length(lines) >= 2 || return nothing, Dict{String, Float64}(), Dict{String, String}()
    header, row = split(lines[1], ','), split(lines[2], ',')
    values, labels = Dict{String, Float64}(), Dict{String, String}()
    version = nothing
    for (h, v) in zip(header, row)
        h == "obs_version" && (version = String(v))
        x = tryparse(Float64, v)
        if !isnothing(x)
            values[String(h)] = x
        elseif !occursin("profile", h) && !isempty(v)
            labels[String(h)] = v
        end
    end
    return version, values, labels
end

function sweep_status(model, tag)
    m = settings(model)
    folder = joinpath("data", m.dir, tag)
    points = []
    files = statefiles(folder, m.y)
    !isempty(files) && @eval using JLD2
    for (x, y, file) in files
        p = Dict{String, Any}("x" => x, "y" => y, "state" => true, "mtime" => mtime(file), "error" => nothing)
        try
            Base.invokelatest() do
                jldopen(file, "r") do f
                    r = haskey(f, "format") ? f["meta"] : f           # a DisorderKit.save_state file keeps all but ψ in meta
                    field(k, default) = (key = r isa NamedTuple ? k : String(k); haskey(r, key) ? r[key] : default)
                    ϵs = field(:info, nothing).ϵsconv
                    params = field(:params, nothing)
                    p["eps"] = isempty(ϵs) ? nothing : last(ϵs)
                    p["nsteps"] = field(:nsteps, length(ϵs))
                    p["maxiter"] = params.maxiter
                    p["convtol"] = params.convtol
                    p["resumed_from"] = haskey(params, :resumed_from) ? params.resumed_from : 0
                    p["seed"] = haskey(params, :seed) ? params.seed : nothing
                    p["stopped"] = field(:stopped, nothing)
                    p["converged"] = field(:converged, !isempty(ϵs) && last(ϵs) <= params.convtol)
                end
            end
        catch e
            p["error"] = sprint(showerror, e)
        end
        obsfile = replace(file, r"\.jld2$" => "_obs.csv")
        p["obs"] = isfile(obsfile)
        p["obs_version"], p["values"], p["labels"] = p["obs"] ? read_obs(obsfile) : (nothing, Dict{String, Float64}(), Dict{String, String}())
        push!(points, p)
    end
    planned = Set{Tuple{String, String}}()
    for dir in (joinpath("logs", m.dir, tag, "condor"), joinpath("logs", m.dir, tag, "condor", "obs"))
        isdir(dir) || continue
        for f in readdir(dir; join = true)
            occursin(r"points_\d+_\d+\.txt$", f) || continue
            for line in eachline(f)
                parts = split(line)
                length(parts) == 2 && push!(planned, (parts[1], parts[2]))
            end
        end
    end
    return (; model, tag, axes = ("L", m.y), points, planned = [collect(p) for p in sort!(collect(planned))])
end

if length(ARGS) == 1 && ARGS[1] == "--list"
    println(json(list_sweeps()))
elseif length(ARGS) in (1, 2)
    println(json(sweep_status(length(ARGS) == 2 ? ARGS[1] : "RGC", ARGS[end])))
else
    error("usage: julia --project=. hpc/condor/sweep_status.jl --list | [<model>] <tag>")
end
