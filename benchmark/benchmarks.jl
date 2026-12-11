# Instantiate the workspace from the repository root with its project active.
#
# pkg> instantiate --workspace
#
# Run the benchmarks from your shell.
#
# julia --project=benchmark benchmark/benchmarks.jl
#
# By default, the script runs a 1,024 × 1,024 banded operator with lower and
# upper bandwidths of 0, 1, 4, 16, and 32. It tries
# batch sizes 1, 2, 4, 8, and 16 for each bandwidth. Pass one integer after the
# script path to select another operator size.
#
# Each case checks the recovered matrix against an explicitly assembled sparse
# reference. The output shows the number of colors and probe calls, plus median
# time, memory, and allocation count for both cached coloring and the full
# trace, color, and probe workflow.

using BenchmarkTools
using LinearMapProbes
using SparseArrays: spdiagm
using SparseMatrixColorings: ncolors

function banded_map(x, half_bandwidth)
    n = length(x)
    return map(1:n) do i
        sum(j -> (1 + abs(j - i)) * x[j],
            max(1, i - half_bandwidth):min(n, i + half_bandwidth))
    end
end

function benchmark_probes(n; half_bandwidths=(0, 1, 4, 16, 32),
                          batch_sizes=(1, 2, 4, 8, 16))
    x = zeros(n)
    println("Operator size: ", n, " × ", n)
    for half_bandwidth in half_bandwidths
        f = x -> banded_map(x, half_bandwidth)
        reference = spdiagm(n, n, [
            offset => fill(Float64(1 + abs(offset)), n - abs(offset))
            for offset in -half_bandwidth:half_bandwidth
        ]...)
        result = probe_coloring(f, x)
        colors = ncolors(result)
        println("\nLower and upper bandwidth: ", half_bandwidth, ", colors: ", colors)
        for batch_size in batch_sizes
            batch = Val(batch_size)
            @assert colored_probes(f, x, result, batch) == reference
            cached = median(@benchmark colored_probes($f, $x, $result, $batch) evals=1 seconds=1)
            full = median(@benchmark LinearMapProbes.matrix($f, $x, $batch) evals=1 seconds=1)
            println("batch=", batch_size, " calls=", cld(colors, batch_size),
                " cached=", cached.time, " ns / ", cached.memory, " bytes / ", cached.allocs, " allocs",
                " full=", full.time, " ns / ", full.memory, " bytes / ", full.allocs, " allocs")
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    n = isempty(ARGS) ? 1024 : parse(Int, only(ARGS))
    if n < 1
        throw(ArgumentError("operator size must be positive"))
    end
    benchmark_probes(n; half_bandwidths=filter(<(n), (0, 1, 4, 16, 32)))
end
