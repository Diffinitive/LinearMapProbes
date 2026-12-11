module LinearMapProbes

using SparseConnectivityTracer: TracerSparsityDetector, jacobian_sparsity
using SparseMatrixColorings: ColoringProblem, GreedyColoringAlgorithm, coloring,
    column_colors, decompress, ncolors, sparsity_pattern
using StaticArrays: SVector

export probe_coloring
export colored_probes
public matrix

"""
    probe_coloring(f, x)

Trace and color the sparsity pattern of the linear map `f`. The prototype
vector `x` supplies the input shape and scalar type.
"""
function probe_coloring(f, x)
    pattern = jacobian_sparsity(f, x, TracerSparsityDetector())
    return color_pattern(pattern)
end

function color_pattern(pattern)
    return coloring(pattern, ColoringProblem{:nonsymmetric,:column}(),
                    GreedyColoringAlgorithm())
end

"""
    colored_probes(f, x, result, batch=Val(1))

Recover the sparse matrix of the linear map `f` using an existing coloring
from `probe_coloring`. The coloring must cover the nonzeros of `f`.

With `Val(B)` for `B > 1`, each probe entry is an `SVector{B}` and `f`
must apply the map independently to each lane.
"""
function colored_probes(f, x, result, ::Val{1}=Val(1))
    colors = column_colors(result)
    seed = similar(x)
    compressed = Matrix{eltype(x)}(undef, size(sparsity_pattern(result), 1), ncolors(result))
    for color in 1:ncolors(result)
        for j in eachindex(seed, colors)
            seed[j] = colors[j] == color
        end
        compressed[:, color] = f(seed)
    end
    return decompress(compressed, result)
end

function colored_probes(f, x, result, ::Val{B}) where {B}
    check_batch_size(B)

    colors = column_colors(result)
    seed = similar(x, SVector{B,eltype(x)})
    count = ncolors(result)
    compressed = Matrix{eltype(x)}(undef, size(sparsity_pattern(result), 1), count)
    for first_color in 1:B:count
        lanes = min(B, count - first_color + 1)
        for j in eachindex(seed, colors)
            seed[j] = SVector{B,eltype(x)}(ntuple(Val(B)) do lane
                colors[j] == first_color + lane - 1
            end)
        end
        values = f(seed)
        for lane in 1:lanes
            for i in eachindex(values)
                compressed[i, first_color + lane - 1] = values[i][lane]
            end
        end
    end
    return decompress(compressed, result)
end

"""
    matrix(f, x, batch=Val(1))

Trace, color, and probe `f` to recover its sparse matrix. See
[`colored_probes`](@ref) for batching requirements.
"""
function matrix(f, x, batch::Val=Val(1))
    return colored_probes(f, x, probe_coloring(f, x), batch)
end

"""
    matrix(f!, y, x, batch=Val(1))

Recover the sparse matrix of an in-place linear map `f!(y, x)`. The vectors
`y` and `x` supply the output and input shapes and scalar types. The map must
write every output entry, and its return value is ignored. For batches larger
than one, the input and output buffers contain `SVector` entries.
"""
function matrix(f!, y, x, batch::Val{B}=Val(1)) where {B}
    check_batch_size(B)
    pattern = jacobian_sparsity(f!, y, x, TracerSparsityDetector())
    result = color_pattern(pattern)
    output = probe_buffer(y, batch)
    function evaluate(seed)
        f!(output, seed)
        return output
    end
    return colored_probes(evaluate, x, result, batch)
end

probe_buffer(y, ::Val{1}) = similar(y)
probe_buffer(y, ::Val{B}) where {B} = similar(y, SVector{B,eltype(y)})

function check_batch_size(size)
    if !(size isa Int && size > 0)
        throw(ArgumentError("batch size must be a positive Int"))
    end
end

end
