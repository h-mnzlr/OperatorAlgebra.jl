using Test
using LinearAlgebra, SparseArrays

@info "Testing Op constructors and basic operations..."

@testset "Op Constructor Tests" begin
    @testset "Basic Construction" begin
        mat = [1 0; 0 1]
        op = Op(mat, 1)
        @test op.mat == mat
        @test op.site == 1
        @test op isa Op{Int64, Int64}
    end

    @testset "Type Inference" begin
        # Float matrix, Int site
        op_float = Op([1.0 0.0; 0.0 1.0], 1)
        @test op_float isa Op{Int64, Float64}
        
        # Complex matrix, String site
        op_complex = Op([1.0+0im 0.0; 0.0 1.0], "site_A")
        @test op_complex isa Op{String, ComplexF64}
        
        # Integer matrix, Symbol site
        op_symbol = Op([1 2; 3 4], :site1)
        @test op_symbol isa Op{Symbol, Int64}
    end

    @testset "Different Matrix Types" begin
        # Sparse matrix
        mat_sparse = sparse([1, 2], [1, 2], [1.0, 1.0], 2, 2)
        op_sparse = Op(mat_sparse, 1)
        @test op_sparse.mat == mat_sparse
        
        # Diagonal matrix
        mat_diag = Diagonal([1, 2, 3])
        op_diag = Op(mat_diag, 2)
        @test op_diag.mat == mat_diag
    end
end

@testset "Op Display Tests" begin
    # Assertions check structure (delimiters, the site, the presence of a matrix) rather
    # than byte-exact output, so reformatting a matrix does not break them while a
    # genuinely broken layout still does.
    compact(x) = sprint(show, x)

    @testset "show method" begin
        mat = [1 2; 3 4]
        op = Op(mat, 1)
        str = compact(op)
        @test occursin("Op(site=1", str)
        @test occursin("mat=", str)
    end

    @testset "the site is shown as written, whatever its type" begin
        @test occursin("site=a", compact(Op(PAULI_X, :a)))
        @test occursin("site=(1, 2)", compact(Op(PAULI_X, (1, 2))))
        @test occursin("site=fermion(1)", compact(fermion(Op(PAULI_X, 1))))
    end

    @testset "single-line, and repr round-trips through show" begin
        op = Op(PAULI_X, 1)
        @test !occursin("\n", compact(op))
        @test repr(op) == compact(op)
    end
end

@testset "AbstractOp Inherited Methods" begin
    mat = [2 3; 4 5]
    op = Op(mat, 1)

    @testset "one method" begin
        op_one = one(op)
        @test op_one.mat == I(2)
        @test op_one.site == op.site
        @test size(op_one.mat) == size(op.mat)

        # `one` follows the operator's element type. Building it from `I(n)`, which is
        # Bool-valued, silently narrowed every identity to `Op{Tid,Bool}`.
        @test eltype(op_one) == eltype(op)
        @test eltype(one(Op([1.0 0.0; 0.0 1.0], 1))) == Float64
        @test eltype(one(Op(ComplexF64[0 1; 1 0], 1))) == ComplexF64

        # it also inherits the matrix representation, so a sparse Op stays sparse
        @test issparse(one(Op(sparse([1 0; 0 1]), 1)).mat)
        @test_throws Exception one(Op(rand(2, 3), 1))

        # `mat` is declared as `AbstractMatrix{Tmat}`, so inference cannot recover the
        # parameters from `one(op.mat)`; the signature names them to pin the result type
        @test (@inferred one(op)) isa Op{Int64,Int64}
        @test (@inferred one(Op([1.0 0.0; 0.0 1.0], 1))) isa Op{Int64,Float64}
    end

    @testset "zero method" begin
        op_zero = zero(op)
        @test op_zero.mat == zeros(2, 2)
        @test op_zero.site == op.site
        @test size(op_zero.mat) == size(op.mat)

        @test eltype(op_zero) == eltype(op)
        @test eltype(zero(Op([1.0 0.0; 0.0 1.0], 1))) == Float64
        @test eltype(zero(Op(ComplexF64[0 1; 1 0], 1))) == ComplexF64

        @test (@inferred zero(op)) isa Op{Int64,Int64}
        @test (@inferred zero(Op([1.0 0.0; 0.0 1.0], 1))) isa Op{Int64,Float64}
    end

    @testset "iszero and isone predicates" begin
        @test iszero(zero(op))
        @test !iszero(op)
        @test iszero(Op([0 0; 0 0], 1))

        @test isone(one(op))
        @test !isone(op)
        @test isone(Op([1 0; 0 1], 1))
        @test !isone(Op([2 0; 0 2], 1))
    end
end

@testset "Op Adjoint Tests" begin
    @testset "Adjoint transposes and conjugates, preserves site and types" begin
        real_adj = adjoint(Op([1 2; 3 4], 1))
        @test real_adj isa Op{Int64, Int64}
        @test real_adj.mat == [1 3; 2 4]
        @test real_adj.site == 1

        complex_adj = adjoint(Op([1+2im 3-im; 4+5im 6], :site_a))
        @test complex_adj.mat == [1-2im 4-5im; 3+im 6]
        @test complex_adj.site == :site_a

        float_adj = adjoint(Op([1.0 2.0; 3.0 4.0], 1))
        @test float_adj.mat == [1.0 3.0; 2.0 4.0]
        @test eltype(float_adj.mat) == Float64
    end

    @testset "Double adjoint returns to original" begin
        mat = [1 2; 3 4]
        op_adj_adj = adjoint(adjoint(Op(mat, 1)))

        @test op_adj_adj.mat == mat
        @test op_adj_adj.site == 1
    end

    @testset "Hermitian matrix is a fixed point" begin
        mat = [1 2+3im; 2-3im 4]
        @test adjoint(Op(mat, 1)).mat ≈ mat
    end

    @testset "Special matrix types" begin
        @test adjoint(Op(Diagonal([1+im, 2-im, 3]), 5)).mat == Diagonal([1-im, 2+im, 3])
        @test adjoint(Op(sparse([1 2; 0 3]), 1)).mat == sparse([1 0; 2 3])
    end
end

@testset "Op Transpose Tests" begin
    @testset "Transpose flips indices without conjugating, preserves site and types" begin
        real_t = transpose(Op([1 2; 3 4], 1))
        @test real_t isa Op{Int64,Int64}
        @test real_t.mat == [1 3; 2 4]
        @test real_t.site == 1

        complex_t = transpose(Op([1+2im 3-im; 4+5im 6], :site_a))
        @test complex_t.mat == [1+2im 4+5im; 3-im 6]
        @test complex_t.site == :site_a

        float_t = transpose(Op([1.0 2.0; 3.0 4.0], 1))
        @test float_t.mat == [1.0 3.0; 2.0 4.0]
        @test eltype(float_t.mat) == Float64
    end

    @testset "Double transpose returns to original" begin
        mat = [1+2im 3; 4 5-im]
        op_t_t = transpose(transpose(Op(mat, 1)))

        @test op_t_t.mat == mat
        @test op_t_t.site == 1
    end

    @testset "Symmetric matrix is a fixed point" begin
        mat = [1 2+3im; 2+3im 4]
        @test transpose(Op(mat, 1)).mat == mat
    end

    @testset "Special matrix types" begin
        @test transpose(Op(Diagonal([1+im, 2-im, 3]), 5)).mat == Diagonal([1+im, 2-im, 3])
        @test transpose(Op(sparse([1 2; 0 3]), 1)).mat == sparse([1 0; 2 3])
    end
end

@testset "Op Real and Complex Conversion Tests" begin
    @testset "Real operator is returned unchanged by real" begin
        op = Op([1 2; 3 4], 1)
        @test real(op) === op

        float_op = Op([1.0 2.0; 3.0 4.0], :a)
        @test real(float_op) === float_op
    end

    @testset "Complex operator is returned unchanged by complex" begin
        op = Op([1+2im 3; 4 5-im], 1)
        @test complex(op) === op
    end

    @testset "real drops the imaginary part, preserving site" begin
        op_real = real(Op([1+2im 3; 4 5-im], :a))

        @test op_real isa Op{Symbol,Int64}
        @test op_real.mat == [1 3; 4 5]
        @test op_real.site == :a

        @test real(Op([1.5+2.5im 0; 0 3.0], 1)) isa Op{Int64,Float64}
    end

    @testset "complex widens the element type, preserving values and site" begin
        op_complex = complex(Op([1 2; 3 4], :a))

        @test op_complex isa Op{Symbol,Complex{Int64}}
        @test op_complex.mat == [1 2; 3 4]
        @test op_complex.site == :a

        @test complex(Op([1.0 2.0; 3.0 4.0], 1)) isa Op{Int64,ComplexF64}
    end

    @testset "real after complex returns the original operator" begin
        op = Op([1 2; 3 4], 1)

        round_trip = real(complex(op))

        @test round_trip isa Op{Int64,Int64}
        @test round_trip.mat == op.mat
        @test round_trip.site == op.site
    end
end

@testset "Commutator Tests" begin
    @testset "Op-Op commutator on same site uses matrix commutator" begin
        opx = Op([0 1; 1 0], 1)
        opz = Op([1 0; 0 -1], 1)

        result = commutator(opx, opz)

        @test result isa Op
        @test result.site == 1
        @test result.mat == opx.mat * opz.mat - opz.mat * opx.mat
    end

    @testset "Op-Op commutator on different sites stays symbolic" begin
        op1 = Op([0 1; 1 0], 1)
        op2 = Op([1 0; 0 -1], 2)

        result = commutator(op1, op2)

        @test result isa OpSum
        @test length(result.ops) == 2
        @test all(term -> term isa OpChain, result.ops)
        @test all(term -> length(term.ops) == 2, result.ops)
        @test sites(result) == [1, 2]
    end

    @testset "Op-Op commutator of odd fermionic operators on different sites" begin
        bi = [fermion(1) => 2, fermion(2) => 2]
        c1 = fermion(Op(LOWER, 1))
        c2d = fermion(Op(RAISE, 2))
        A, B = Matrix(Array(c1, bi)), Matrix(Array(c2d, bi))

        result = Matrix(Array(commutator(c1, c2d), bi))

        @test result ≈ A * B - B * A
        @test norm(result) ≈ 2
    end

    @testset "Commutator is antisymmetric" begin
        A = Op([1 2; 3 4], 1)
        B = Op([0 1; 1 0], 1)

        ab = commutator(A, B)
        ba = commutator(B, A)

        @test ab.mat == -ba.mat
        @test ab.site == ba.site
    end
end

@testset "Edge Cases" begin
    @testset "1x1 Matrix" begin
        op_scalar = Op([5;;], 0)
        @test op_scalar.mat == [5;;]
        @test op_scalar.site == 0
    end
    
    @testset "Large Matrix" begin
        large_mat = rand(100, 100)
        op_large = Op(large_mat, 999)
        @test size(op_large.mat) == (100, 100)
        @test op_large.site == 999
    end
    
    @testset "Non-square Matrix" begin
        rect_mat = [1 2 3; 4 5 6]
        op_rect = Op(rect_mat, "rect")
        @test size(op_rect.mat) == (2, 3)
    end
end

@testset "Op Hash Tests" begin
    m1 = [0 1; 2 0]
    m2 = [1 0; 0 -1]
    op = Op(m1, 1)

    @testset "isequal operators hash equal" begin
        for other in (
            Op(copy(m1), 1),
            Op(float(m1), 1),
            Op(complex(float(m1)), 1),
            Op(sparse(m1), 1),
            Op(m1, 1.0),
            Op(collect(m1'), 1)',
        )
            @test isequal(op, other)
            @test hash(op) == hash(other)
            @test hash(op, UInt(7)) == hash(other, UInt(7))
        end
    end

    @testset "site, matrix and seed enter the hash" begin
        @test hash(op) != hash(Op(m1, 2))
        @test hash(op) != hash(Op(m2, 1))
        @test hash(op) != hash(Op(m1, fermion(1)))
        @test hash(op, UInt(1)) != hash(op, UInt(2))
    end

    @testset "Set, Dict and unique use structural equality" begin
        @test length(Set([op, Op(copy(m1), 1), Op(float(m1), 1)])) == 1
        @test length(unique([op, Op(copy(m1), 1), Op(m2, 1)])) == 2

        d = Dict(op => :m1)
        @test d[Op(copy(m1), 1)] == :m1
        @test d[Op(sparse(m1), 1)] == :m1
        @test !haskey(d, Op(m1, 2))
    end
end