# JLD2 checkpoints of a FiniteDisorderMPS. Every tensor is stored through TensorKit's Dict conversion (its codomain,
# domain and sectors as strings, the blocks as plain arrays), so a checkpoint does not depend on TensorKit's internal
# types and loads for every sector type (Trivial, U₁, SU₂, Fibonacci, …) across package versions. The probabilities, the
# Hamiltonian sectors and optional metadata (a NamedTuple of plain values, e.g. the step and the energy) are stored as is.
# Files are written to a temporary file first and then moved, so an interrupted write never leaves a broken checkpoint.
# Resume a run by passing the loaded state as ψ0 to groundstate (the algorithms write checkpoints with checkpoint_file).

const checkpoint_format = "DisorderKit.FiniteDisorderMPS/1"

# Write ψ (and the keyword arguments as metadata) to filename
function save_state(filename::AbstractString, ψ::FiniteDisorderMPS; meta...)
    ψ = to_cpu(ψ)                                                  # a state on a GPU is stored from a CPU copy
    tensors = [[convert(Dict, A) for A in ψ[i]] for i in 1:length(ψ)]
    tmp = filename * ".tmp"
    JLD2.jldsave(tmp; format = checkpoint_format, tensors, ps = ψ.ps, sectors = ψ.sectors, meta = NamedTuple(meta))
    mv(tmp, filename; force = true)
    return filename
end

# Read a checkpoint written by save_state: returns (FiniteDisorderMPS, metadata)
function load_state(filename::AbstractString)
    return JLD2.jldopen(filename, "r") do f
        format = haskey(f, "format") ? f["format"] : nothing
        format == checkpoint_format || throw(ArgumentError("$filename is not a DisorderKit checkpoint (format $(repr(format)))"))
        opp = [[convert(TensorMap, d) for d in ti] for ti in f["tensors"]]
        FiniteDisorderMPS(opp, f["ps"], f["sectors"]), f["meta"]
    end
end

# Checkpoint of step ix of a groundstate run, every `every` steps and at the last step (checkpoint_file = nothing: none)
function write_checkpoint(file, every::Int, ψ::FiniteDisorderMPS, ix::Int, last::Bool; meta...)
    isnothing(file) && return nothing
    (last || ix % every == 0) && save_state(file, ψ; step = ix, meta...)
    return nothing
end
