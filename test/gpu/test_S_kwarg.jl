using Test, LinearOperators, LinearAlgebra

function test_S_kwarg(; arrayType, notMetal = true)
  mat = arrayType(rand(Float32, 32, 32))
  vec = arrayType(rand(Float32, 32))
  vecT = typeof(vec)

  if notMetal
    # To test operators which can derive a default storage_type from their arguments
    vecTother = typeof(arrayType(rand(Float32, 32)))
  end

  @testset "S Kwarg with arrayType $(arrayType)" begin
    @test vecT == LinearOperators.storage_type(mat)

    # constructors.jl
    @test LinearOperators.storage_type(LinearOperator(mat)) == LinearOperators.storage_type(mat) # default
    notMetal && @test LinearOperators.storage_type(LinearOperator(mat; S = vecTother)) == vecTother
    @test LinearOperators.storage_type(LinearOperator(Symmetric(mat); S = vecT)) == vecT
    #notMetal && @test LinearOperators.storage_type(LinearOperator(SymTridiagonal(Symmetric(mat)); S = vecT)) == vecT
    @test LinearOperators.storage_type(LinearOperator(Hermitian(mat); S = vecT)) == vecT
    @test LinearOperators.storage_type(
      LinearOperator(Float32, 32, 32, true, true, () -> 0; S = vecT),
    ) == vecT

    # special-operators.jl
    @test LinearOperators.storage_type(opEye(Float32, 32; S = vecT)) == vecT
    @test LinearOperators.storage_type(opEye(Float32, 16, 32; S = vecT)) == vecT
    @test LinearOperators.storage_type(opEye(Float32, 32, 32; S = vecT)) == vecT

    @test LinearOperators.storage_type(opOnes(Float32, 32, 32; S = vecT)) == vecT
    @test LinearOperators.storage_type(opZeros(Float32, 32, 32; S = vecT)) == vecT

    @test LinearOperators.storage_type(opDiagonal(vec)) == vecT
    @test LinearOperators.storage_type(opDiagonal(32, 32, vec)) == vecT

    @test LinearOperators.storage_type(opRestriction([1, 2, 3], 32; S = vecT)) == vecT
    @test LinearOperators.storage_type(opExtension([1, 2, 3], 32; S = vecT)) == vecT

    R = opRestriction([2, 4], 5; S = vecT)
    x = arrayType(Float32[1, 2, 3, 4, 5])
    u = arrayType(Float32[1, 1])
    mul!(u, R, x, 2.0f0, 3.0f0)
    @test Array(u) == [7, 11]
    fill!(x, NaN32)
    mul!(x, R', u, -1.0f0, 0.0f0)
    @test Array(x) == [0, -7, 0, -11, 0]
    fill!(x, 1.0f0)
    mul!(x, R', u, 2.0f0, 3.0f0)
    @test Array(x) == [3, 17, 3, 25, 3]

    @test LinearOperators.storage_type(BlockDiagonalOperator(mat, mat)) == vecT # default
    notMetal &&
      @test LinearOperators.storage_type(BlockDiagonalOperator(mat, mat; S = vecTother)) ==
            vecTother
  end
end
