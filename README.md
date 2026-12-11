# LinearMapProbes.jl

Recover a sparse matrix from a callable linear map. LinearMapProbes traces the
map's sparsity pattern, colors columns that can be probed together, and
decompresses the probe results into a sparse matrix.

## Installation

LinearMapProbes requires Julia 1.12 or later and is not available in Julia's
General registry. The recommended installation method is to add the
Diffinitive registry once, then add LinearMapProbes by name in your project's
active Julia environment.

```text
pkg> registry add https://github.com/Diffinitive/diffinitive_registry.git
pkg> add LinearMapProbes
```

Alternatively, install directly from the repository URL.

```text
pkg> add https://github.com/Diffinitive/LinearMapProbes.git
```

## Usage

Suppose you have a function that applies a linear operator and need its sparse
matrix representation. This example recovers the matrix from `f`, then shows
how to batch probes and reuse a coloring across calls.

```julia
using LinearMapProbes

f(x) = [2x[1] - x[2], x[2] + 3x[3]]
x = zeros(3)

A = LinearMapProbes.matrix(f, x)          # Scalar probes
B = LinearMapProbes.matrix(f, x, Val(2))  # Two colors per call

pattern_coloring = probe_coloring(f, x)
C = colored_probes(f, x, pattern_coloring, Val(2))
```

All three calls return the sparse matrix with rows `[2, -1, 0]` and
`[0, 1, 3]`. The prototype `x` supplies the input length and scalar type.
The map must accept the scalar types used by SparseConnectivityTracer when
discovering sparsity. With `Val(B)` for `B > 1`, it must also accept vectors
whose entries are `StaticArrays.SVector{B}` and apply the same map to each lane.
You can reuse a coloring across calls as long as it covers every nonzero
of the map being probed and the dimensions match.

For an in-place map `f!(y, x)` that writes every output entry, call
`LinearMapProbes.matrix(f!, y, x)` with output and input prototypes. For
batched probes, pass `Val(B)` as the fourth argument.

With LinearMaps loaded, call `LinearMapProbes.matrix(A)` or
`LinearMapProbes.matrix(A, Val(B))` directly on a `LinearMap`. The extension
uses the map's dimensions and element type to construct the prototypes.
The map's multiplication must support tracing and, for batched probes,
`SVector` entries.
