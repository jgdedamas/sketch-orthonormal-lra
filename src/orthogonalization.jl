# Orthonormalization (ℓ2) and sketch-orthonormalization procedures.

"""Thin QR factorization `W = Q R` with the blocked Householder QR of LAPACK."""
function householder_qr(W)
    F = qr(W)
    return Matrix(F.Q), UpperTriangular(F.R)
end

"""Thin QR factorization `W = Q R` with modified Gram-Schmidt (BLAS1)."""
@views function mgs(W)
    r = size(W, 2)
    Q = similar(W)
    R = zeros(eltype(W), r, r)
    q = similar(W, size(W, 1))
    for j in 1:r
        copyto!(q, W[:, j])
        for i in 1:j-1
            R[i, j] = dot(Q[:, i], q)
            BLAS.axpy!(-R[i, j], Q[:, i], q)
        end
        R[j, j] = norm(q)
        q ./= R[j, j]
        Q[:, j] = q
    end
    return Q, UpperTriangular(R)
end

"""
    Q, R, S = rcholesky_qr(W, Y)

RCholeskyQR: sketch-orthonormal factorization `W = Q R` from the QR factorization `Y W = S R` of
the small sketch, with `Q = W R^{-1}`. The orthonormal matrix `S` equals `Y * Q` in exact
arithmetic, and is returned so that no method has to sketch `Q` again.
"""
function rcholesky_qr(W, Y)
    S, R = householder_qr(Y * W)
    return W / R, R, S
end

"""
    Q, R = rcholesky_qr2(W, Y)

RCholeskyQR followed by a Cholesky QR of the resulting well-conditioned basis: `Q` is
ℓ2-orthonormal.
"""
function rcholesky_qr2(W, Y)
    Q, R, _ = rcholesky_qr(W, Y)
    U = cholesky(Q' * Q).U
    rdiv!(Q, U)
    return Q, lmul!(U, R)
end

"""
    Q, R, S = rgs(W, Y)

Randomized Gram-Schmidt: sketch-orthonormal factorization `W = Q R`, where the coefficients are
the solutions of small sketched least squares problems. `S = Y * Q` is computed along the way.
"""
@views function rgs(W, Y)
    r = size(W, 2)
    Q = similar(W)
    R = zeros(eltype(W), r, r)
    S = zeros(eltype(W), size(Y, 1), r)
    q = similar(W, size(W, 1))
    s = similar(W, size(Y, 1))
    for j in 1:r
        copyto!(q, W[:, j])
        mul!(s, Y, q)
        if j > 1
            ldiv!(R[1:j-1, j], qr(S[:, 1:j-1]), s)
            mul!(q, Q[:, 1:j-1], R[1:j-1, j], -true, true)
            mul!(s, Y, q)
        end
        R[j, j] = norm(s)
        BLAS.scal!(1 / R[j, j], q)
        BLAS.scal!(1 / R[j, j], s)
        Q[:, j] = q
        S[:, j] = s
    end
    return Q, UpperTriangular(R), S
end

"""Loss of orthonormality ‖I - Q'Q‖₂; apply it to `Y * Q` for the loss of sketch-orthonormality."""
orthogonality_loss(Q) = opnorm(I - Q' * Q)
