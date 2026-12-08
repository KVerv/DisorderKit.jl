# Status of the random golden chain sweeps under data/ as JSON, for the dashboard (hpc/condor/dashboard/server.py).
# One Julia call reads every stored state of a sweep, instead of one `--status` call per point.
#
# Usage (from the repo root):
#   julia --project=. hpc/condor/sweep_status.jl --list    all sweeps: [{tag, axes, n_states, n_obs, mtime}]
#   julia --project=. hpc/condor/sweep_status.jl <tag>     one sweep:
#     {tag, axes: ["L", "a"], points: [{x, y, state, error, converged, stopped, eps, nsteps, maxiter, convtol, resumed_from,
#      seed, mtime, obs, obs_version, values}], planned: [[x, y], ...]}
# Files: data/RandomGoldenChain_HybridITE/<tag>/L<L>/a<a>.jld2 (+ a<a>_obs.csv); x = L and y = a are the value strings
# of the file names (L an integer, a %.4f). `state` is true if the state file exists; `error` is set if it cannot be
# read. `converged` is the stored flag (final ϵ_conv ≤ CONVTOL of that run), `stopped` the error of an implicit step that failed
# (the run then stored its last completed state; null: none). `obs` is true if the observables file
# exists, `obs_version` the version stamp of the observables script and `values` every numeric column of it (for the
# dashboard's heatmaps). `planned` are the points of every points file the condor scripts wrote for this sweep
# (logs/.../<tag>/condor[/obs]/points_*.txt), so submitted points without a state are part of the grid too.

const MODEL = "RandomGoldenChain_HybridITE"
const ROOT = joinpath("data", MODEL)
const LOGROOT = joinpath("logs", MODEL)
const AXES = ("L", "a")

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

# State files of a sweep folder: (L, a, file)
function statefiles(folder)
    out = Tuple{String, String, String}[]
    for Ld in dirs(folder, r"^L\d+$"), f in readdir(joinpath(folder, Ld))
        m = match(r"^a(-?[\d.]+)\.jld2$", f)
        isnothing(m) || push!(out, (Ld[2:end], String(m[1]), joinpath(folder, Ld, f)))
    end
    return out
end

function list_sweeps()
    out = []
    for tag in dirs(ROOT, r".")
        folder = joinpath(ROOT, tag)
        states = statefiles(folder)
        obs = filter(s -> isfile(replace(s[3], r"\.jld2$" => "_obs.csv")), states)
        files = [s[3] for s in states]
        push!(out, (; tag, axes = AXES, n_states = length(states), n_obs = length(obs),
                    mtime = isempty(files) ? mtime(folder) : maximum(mtime, files)))
    end
    return out
end

# obs_version and the numeric columns of an observables file
function read_obs(file)
    lines = filter(!isempty, readlines(file))
    length(lines) >= 2 || return nothing, Dict{String, Float64}()
    header, row = split(lines[1], ','), split(lines[2], ',')
    values = Dict{String, Float64}()
    version = nothing
    for (h, v) in zip(header, row)
        h == "obs_version" && (version = String(v))
        x = tryparse(Float64, v)
        isnothing(x) || (values[String(h)] = x)
    end
    return version, values
end

function sweep_status(tag)
    folder = joinpath(ROOT, tag)
    points = []
    files = statefiles(folder)
    !isempty(files) && @eval using JLD2
    for (x, y, file) in files
        p = Dict{String, Any}("x" => x, "y" => y, "state" => true, "mtime" => mtime(file), "error" => nothing)
        try
            Base.invokelatest() do
                jldopen(file, "r") do f
                    ϵs = f["info"].ϵsconv
                    params = f["params"]
                    p["eps"] = isempty(ϵs) ? nothing : last(ϵs)
                    p["nsteps"] = haskey(f, "nsteps") ? f["nsteps"] : length(ϵs)
                    p["maxiter"] = params.maxiter
                    p["convtol"] = params.convtol
                    p["resumed_from"] = haskey(params, :resumed_from) ? params.resumed_from : 0
                    p["seed"] = haskey(params, :seed) ? params.seed : nothing
                    p["stopped"] = haskey(f, "stopped") ? f["stopped"] : nothing
                    p["converged"] = haskey(f, "converged") ? f["converged"] : (!isempty(ϵs) && last(ϵs) <= params.convtol)
                end
            end
        catch e
            p["error"] = sprint(showerror, e)
        end
        obsfile = replace(file, r"\.jld2$" => "_obs.csv")
        p["obs"] = isfile(obsfile)
        p["obs_version"], p["values"] = p["obs"] ? read_obs(obsfile) : (nothing, Dict{String, Float64}())
        push!(points, p)
    end
    planned = Set{Tuple{String, String}}()
    for dir in (joinpath(LOGROOT, tag, "condor"), joinpath(LOGROOT, tag, "condor", "obs"))
        isdir(dir) || continue
        for f in readdir(dir; join = true)
            occursin(r"points_\d+_\d+\.txt$", f) || continue
            for line in eachline(f)
                parts = split(line)
                length(parts) == 2 && push!(planned, (parts[1], parts[2]))
            end
        end
    end
    return (; tag, axes = AXES, points, planned = [collect(p) for p in sort!(collect(planned))])
end

if length(ARGS) == 1 && ARGS[1] == "--list"
    println(json(list_sweeps()))
elseif length(ARGS) == 1
    println(json(sweep_status(ARGS[1])))
else
    error("usage: julia --project=. hpc/condor/sweep_status.jl --list | <tag>")
end
