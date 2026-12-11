using LinearMapProbes
using LinearMaps: LinearMap
using SparseArrays: SparseMatrixCSC, sparse
using Test

@testset "LinearMapProbes" begin
    @test Base.ispublic(LinearMapProbes, :matrix)
    @test !Base.isexported(LinearMapProbes, :matrix)

    @testset "Rectangular map" begin
        f(x) = [2x[1] - x[2] + 4x[3], 3x[2] + x[4], zero(x[1])]
        x = zeros(Float32, 5)
        expected = sparse(Float32[2 -1 4 0 0; 0 3 0 1 0; 0 0 0 0 0])
        result = probe_coloring(f, x)

        matrix = LinearMapProbes.matrix(f, x)
        @test matrix isa SparseMatrixCSC{Float32}
        @test matrix == expected
        @test colored_probes(f, x, result) == expected
        for batch in (Val(1), Val(2), Val(3), Val(8))
            @test colored_probes(f, x, result, batch) == expected
            @test LinearMapProbes.matrix(f, x, batch) == expected
        end
        calls = Ref(0)
        function counted_map(x)
            calls[] += 1
            return f(x)
        end
        @test colored_probes(counted_map, x, result, Val(2)) == expected
        @test calls[] == 2
        @test_throws ArgumentError colored_probes(f, x, result, Val(0))
    end

    @testset "In-place rectangular map" begin
        function f!(y, x)
            y[1] = 2x[1] - x[2] + 4x[3]
            y[2] = 3x[2] + x[4]
            return nothing
        end
        x = zeros(Float32, 4)
        y = fill(-1.0f0, 2)
        expected = sparse(Float32[2 -1 4 0; 0 3 0 1])

        matrix = LinearMapProbes.matrix(f!, y, x)
        @test matrix isa SparseMatrixCSC{Float32}
        @test matrix == expected
        @test LinearMapProbes.matrix(f!, y, x, Val(2)) == expected
        @test y == fill(-1.0f0, 2)
        @test_throws ArgumentError LinearMapProbes.matrix(f!, y, x, Val(0))
    end

    @testset "LinearMaps extension" begin
        f(x) = [2x[1] - x[2] + 4x[3], 3x[2] + x[4]]
        function f!(y, x)
            y[1] = 2x[1] - x[2] + 4x[3]
            y[2] = 3x[2] + x[4]
            return nothing
        end
        expected = sparse(Float32[2 -1 4 0; 0 3 0 1])
        for A in (LinearMap{Float32}(f, 2, 4; ismutating=false),
                  LinearMap{Float32}(f!, 2, 4; ismutating=true))
            recovered = LinearMapProbes.matrix(A)
            @test recovered isa SparseMatrixCSC{Float32}
            @test recovered == expected
            @test LinearMapProbes.matrix(A, Val(2)) == expected
        end

        rational_map(x) = [1//2 * x[1] - 2//3 * x[2] + 3//4 * x[3],
                           4//5 * x[2] + 5//6 * x[4]]
        A = LinearMap{Rational{Int}}(rational_map, 2, 4; ismutating=false)
        expected = sparse(Rational{Int}[1//2 -2//3 3//4 0; 0 4//5 0 5//6])
        for batch in (Val(1), Val(2))
            recovered = LinearMapProbes.matrix(A, batch)
            @test recovered isa SparseMatrixCSC{Rational{Int}}
            @test recovered == expected
        end
    end

    @testset "Coloring reuse" begin
        f(x) = [x[1] + x[2], x[2] - x[3]]
        g(x) = [2x[1] + 3x[2], 4x[2] + 5x[3]]
        x = zeros(3)
        result = probe_coloring(f, x)
        @test colored_probes(g, x, result, Val(2)) == sparse([2.0 3 0; 0 4 5])
    end

    @testset "Zero map" begin
        f(x) = [zero(x[1]), zero(x[2])]
        x = zeros(3)
        @test LinearMapProbes.matrix(f, x) == sparse(zeros(2, 3))
        @test LinearMapProbes.matrix(f, x, Val(4)) == sparse(zeros(2, 3))
    end
end
