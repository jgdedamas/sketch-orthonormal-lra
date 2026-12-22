# SVD of a low-rank approximation.
#
# Each function returns `(U, σ, V)` with Â = U * Diagonal(σ) * V', except `mn24`, which only
# computes values. All of them are single-pass except `randsvd`.

"""Factors of soGN with two sketch-orthonormal bases: Â = Q1 M Q2', with M = S1' R2' of size r x (r+l)."""
function sketch_orthonormal_factors(A, X, Y, Psi)
    Q1, _, S1 = rcholesky_qr(A * X, Y)
    Q2, R2, _ = rcholesky_qr(Matrix((Y * A)'), Psi)
    return Q1, Q2, S1' * R2'
end

"""
soSVD: approximate singular values σ(M) of the soGN approximation. The factors `U` and `V` are
sketch-orthonormal, not ℓ2-orthonormal.
"""
function sosvd(A, X, Y, Psi)
    Q1, Q2, M = sketch_orthonormal_factors(A, X, Y, Psi)
    F = svd(M)
    return Q1 * F.U, F.S, Q2 * F.V
end

"""
soSVD + Gram: exact SVD of the soGN approximation. With the Cholesky factorizations
Q1'Q1 = L1 L1' and Q2'Q2 = L2 L2', the singular values of Â are those of the small matrix L1' M L2.
"""
function sosvd_gram(A, X, Y, Psi)
    Q1, Q2, M = sketch_orthonormal_factors(A, X, Y, Psi)
    L1 = cholesky(Hermitian(Q1' * Q1)).L
    L2 = cholesky(Hermitian(Q2' * Q2)).L
    F = svd(L1' * M * L2)
    return Q1 * (L1' \ F.U), F.S, Q2 * (L2' \ F.V)
end

"""TYUC17 (Tropp, Yurtsever, Udell, Cevher 2017, Section 5): ℓ2-orthonormal basis of AX, sketched
least squares problem, and SVD of an r x n matrix."""
function tyuc17(A, X, Y, Psi = nothing)
    Q, _ = householder_qr(A * X)
    YA = Y * A
    G, R = householder_qr(Y * Q)
    F = svd(R \ (G' * YA))
    return Q * F.U, F.S, F.V
end

"""CEMT25 (Camaño, Epperly, Meyer, Tropp 2025, Algorithm 5): ℓ2-orthonormal bases of AX and of
(Y A)', and SVD of a small matrix."""
function cemt25(A, X, Y, Psi = nothing)
    Q, _ = householder_qr(A * X)
    P, T = householder_qr(Matrix((Y * A)'))
    G = svd(Y * Q)
    k = count(>(5 * eps() * G.S[1]), G.S)          # truncated pseudo-inverse of Y Q
    F = svd(G.V[:, 1:k] * (Diagonal(G.S[1:k]) \ (G.U[:, 1:k]' * T')))
    return Q * F.U, F.S, P * F.V
end

"""MN24 (Meier, Nakatsukasa 2024): singular values of the core sketch Y A X, without vectors."""
mn24(A, X, Y, Psi = nothing) = (nothing, svdvals(Y * (A * X)), nothing)

"""Randomized SVD (Halko, Martinsson, Tropp 2011), double-pass: SVD of the HMT approximation."""
function randsvd(A, X, Y = nothing, Psi = nothing)
    Q, _ = householder_qr(A * X)
    F = svd(Q' * A)
    return Q * F.U, F.S, F.V
end
