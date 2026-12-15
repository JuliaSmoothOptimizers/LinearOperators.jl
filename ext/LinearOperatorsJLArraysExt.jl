module LinearOperatorsJLArraysExt

using LinearOperators, LinearAlgebra
isdefined(Base, :get_extension) ? (using JLArrays) : (using ..JLArrays)

LinearOperators.storage_type(::JLArray{T, 2}) where {T} = JLArray{T, 1}

# Compact L-BFGS: work on the full arrays instead of views on the stored pairs.
LinearOperators._active(v::JLVector, k) = v
LinearOperators._active(A::JLMatrix, k) = A
LinearOperators._active(A::JLMatrix, k, l) = A

# `cholesky!` and `rdiv!` fail for JLArrays (≥ 0.4).
# Wrap the memory in an Array (no copy) for the Cholesky factorization and send to LAPACK.
_host(A::JLArray) = unsafe_wrap(Array, pointer(A), size(A))

function LinearAlgebra.cholesky!(
  A::Symmetric{T, <:JLMatrix{T}},
  ::NoPivot = NoPivot();
  check::Bool = true,
) where {T <: LinearAlgebra.BlasReal}
  M = parent(A)
  F = GC.@preserve M cholesky!(Symmetric(_host(M), Symbol(A.uplo)), NoPivot(); check = check)
  return Cholesky(M, F.uplo, F.info)
end

function LinearAlgebra.rdiv!(
  A::JLMatrix{T},
  B::UpperTriangular{T, <:JLMatrix{T}},
) where {T <: LinearAlgebra.BlasFloat}
  M = parent(B)
  GC.@preserve A M rdiv!(_host(A), UpperTriangular(_host(M)))
  return A
end

end # module
