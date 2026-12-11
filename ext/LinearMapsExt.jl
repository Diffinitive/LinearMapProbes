module LinearMapsExt

using LinearAlgebra: mul!
using LinearMaps: LinearMap
using LinearMapProbes: LinearMapProbes

"""
    LinearMapProbes.matrix(A::LinearMap, batch=Val(1))

Recover the sparse matrix of `A`, using its dimensions and element type
to construct the input and output prototypes.
"""
function LinearMapProbes.matrix(A::LinearMap, batch::Val=Val(1))
    y = zeros(eltype(A), size(A, 1))
    x = zeros(eltype(A), size(A, 2))
    apply!(output, input) = mul!(output, A, input)
    return LinearMapProbes.matrix(apply!, y, x, batch)
end

end
