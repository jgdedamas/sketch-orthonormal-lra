# Low-rank approximation methods.
#
# Each function returns `(; left, right, Q)`: the approximation is `left * right`, with `left` of
# size m x r and `right` of size r x n, and `Q` is the basis computed by the method (`nothing` for
# GN, which has no basis of the large dimension).

"""HMT (double-pass): Â = Q (Q'A) with `Q` an ℓ2-orthonormal basis of AX, by default from MGS."""
function hmt(A, X; orth = mgs)
    Q, _ = orth(A * X)
    return (; left = Q, right = Q' * A, Q)
end

"""
soHMT (double-pass): Â = Q (Q'Q)^{-1} Q'A with `Q` a sketch-orthonormal basis of AX. The full
orthogonal projector is applied through a Cholesky factorization of the well-conditioned Q'Q.
"""
function sohmt(A, X, Y)
    Q, _, _ = rcholesky_qr(A * X, Y)
    C = cholesky(Hermitian(Q' * Q))
    return (; left = Q, right = C \ (Q' * A), Q)
end

"""pHMT (double-pass): HMT with the ℓ2-orthonormal basis given by RCholeskyQR2."""
function phmt(A, X, Y)
    Q, _ = rcholesky_qr2(A * X, Y)
    return (; left = Q, right = Q' * A, Q)
end

"""
GN (single-pass): Â = (AX) (R^{-1} (S' (Y A))) with `Y A X = S R`, in the stable evaluation order,
which never forms the pseudo-inverse of the core sketch.
"""
function gn(A, X, Y)
    AX = A * X
    YA = Y * A
    S, R = householder_qr(Y * AX)
    return (; left = AX, right = R \ (S' * YA), Q = nothing)
end

"""GN in the unstable evaluation order, where the core matrix R^{-1} S' is formed explicitly."""
function gn_unstable(A, X, Y)
    AX = A * X
    YA = Y * A
    S, R = householder_qr(Y * AX)
    core = inv(R) * S'
    return (; left = AX, right = core * YA, Q = nothing)
end

"""
soGN (single-pass): Â = Q (S' (Y A)) with `Q` a sketch-orthonormal basis of AX and `S = Y Q`, from
`orth`, either `rcholesky_qr` or `rgs`.
"""
function sogn(A, X, Y; orth = rcholesky_qr)
    Q, _, S = orth(A * X, Y)
    return (; left = Q, right = S' * (Y * A), Q)
end

"""soGN with the full oblique projector: Â = Q (S^+ (Y A)), which does not assume S'S = I."""
function sogn_full(A, X, Y; orth = rcholesky_qr)
    Q, _, S = orth(A * X, Y)
    U, R = householder_qr(S)
    return (; left = Q, right = R \ (U' * (Y * A)), Q)
end
