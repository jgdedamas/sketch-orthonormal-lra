"""
Low-rank approximation and single-pass SVD with sketch-orthonormal bases.

Notation, as in the paper: `A` is m x n, `X` is the n x r test matrix, `Y` is the (r+l) x m
sketching matrix (written Y^T in the paper, so that the code reads `Y * A` for Y^T A), and `Psi`
is the d x n sketching matrix used for the row space. A basis `Q` is sketch-orthonormal when
`Y * Q` has orthonormal columns.
"""
module SketchOrthonormalLRA

using LinearAlgebra
using Random
using SparseArrays
using StatsBase: sample

include("matrices.jl")
export householder_times_diagonal, singular_values, singular_values_illcond

include("sketching.jl")
export gaussian_test_matrix, sparse_sign, distortion

include("orthogonalization.jl")
export householder_qr, mgs, rcholesky_qr, rcholesky_qr2, rgs, orthogonality_loss

include("lowrank.jl")
export hmt, sohmt, phmt, gn, gn_unstable, sogn, sogn_full

include("svd.jl")
export sosvd, sosvd_gram, tyuc17, cemt25, mn24, randsvd

end
