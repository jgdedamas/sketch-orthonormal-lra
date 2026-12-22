# Random matrices: Gaussian test matrix X, and Sparse Sign sketching matrices Y^T and Psi.

"""Gaussian n x r test matrix, with entries of variance 1/r."""
gaussian_test_matrix(n, r) = randn(n, r) ./ sqrt(r)

"""
    sparse_sign(s, m; ζ = 4)

Sparse Sign sketching matrix of size s x m, returned as a sparse matrix. Each column has `ζ`
non-zeros equal to ±1/√ζ, with uniformly random signs and distinct uniformly random rows.
"""
function sparse_sign(s, m; ζ = 4)
    rows = zeros(Int, ζ * m)
    for j in 1:m
        rows[(j-1)*ζ+1:j*ζ] = sample(1:s, ζ, replace = false)
    end
    cols = repeat(1:m, inner = ζ)
    vals = rand([-1, 1] ./ sqrt(ζ), ζ * m)
    return sparse(rows, cols, vals, s, m)
end

"""
    distortion(k, s)

Estimate √(k/s) of the distortion ε of a sketch of size `s` for a subspace of dimension `k`, in
the convention (1-ε)‖x‖ ≤ ‖Y^T x‖ ≤ (1+ε)‖x‖ used in the paper.
"""
distortion(k, s) = sqrt(k / s)
