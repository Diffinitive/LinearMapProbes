# LinearMapProbes.jl

Recover a sparse matrix from a callable linear map. LinearMapProbes traces the
map's sparsity pattern, colors columns that can be probed together, and
decompresses the probe results into a sparse matrix. The implementation comes
from the colored-probe benchmark in Tokens.jl.

## Usage

Use Julia 1.12 or later. From the package directory, run `julia --project=.`
and instantiate the environment with `] instantiate` on first use.

```julia
using LinearMapProbes

f(x) = [2x[1] - x[2], x[2] + 3x[3]]
x = zeros(3)

A = colored_probe_matrix(f, x)          # Scalar probes
B = colored_probe_matrix(f, x, Val(2))  # Two colors per call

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

## Tests

```sh
jlpkg --project=. test
```

## Benchmarks

```sh
jlpkg --project=. 'instantiate --workspace'
julia --project=benchmark benchmark/benchmarks.jl
```

The script runs a 1,024 × 1,024 banded
operator with lower and upper bandwidths of 0, 1, 4, 16, and 32. It tries
batch sizes 1, 2, 4, 8, and 16 for each bandwidth. Pass one integer after the
script path to select another operator size.

Each case checks the recovered matrix against an explicitly assembled sparse
reference. The output shows the number of colors and probe calls, plus median
time, memory, and allocation count for both cached coloring and the full
trace, color, and probe workflow.
