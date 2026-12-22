# Checks of the mathematical properties the experiments rely on, on small matrices (a few seconds).
using SketchOrthonormalLRA, LinearAlgebra, Random, Test

Random.seed!(1)
m, n, r, l = 300, 200, 20, 10
σ = singular_values(n, 10)
A = householder_times_diagonal(m, n, σ)
X = gaussian_test_matrix(n, r)
Y = sparse_sign(r + l, m)
Psi = sparse_sign(round(Int, 2.25r), n)
approx(F) = F.left * F.right
rec(F) = F[1] * Diagonal(F[2]) * F[3]'

@testset "test matrices and sketches" begin
    @test svdvals(A) ≈ σ
    @test all(sum(!iszero, Y; dims = 1) .== 4)
    @test all(abs.(filter(!iszero, Y)) .≈ 0.5)
    s = singular_values_illcond(n, r, 1e8)
    @test s[1] == 1 && s[r] ≈ 1e-8 && issorted(s; rev = true)
end

@testset "orthogonalization" begin
    W = A * X
    for f in (householder_qr, mgs, W -> rcholesky_qr2(W, Y))
        Q, R = f(W)
        @test Q * R ≈ W && orthogonality_loss(Q) < 1e-9
    end
    for f in (rcholesky_qr, rgs)
        Q, R, S = f(W, Y)
        @test Q * R ≈ W && S ≈ Y * Q && orthogonality_loss(Y * Q) < 1e-9
        @test orthogonality_loss(Q) > 1e-2           # sketch-orthonormal, not orthonormal
    end
end

@testset "low-rank approximations" begin
    H = approx(hmt(A, X))
    @test approx(hmt(A, X; orth = householder_qr)) ≈ H
    @test approx(sohmt(A, X, Y)) ≈ H
    @test approx(phmt(A, X, Y)) ≈ H
    G = approx(gn(A, X, Y))
    for f in (gn_unstable, sogn, sogn_full)
        @test approx(f(A, X, Y)) ≈ G
    end
    @test approx(sogn(A, X, Y; orth = rgs)) ≈ G
    opt = norm(σ[r+1:end])
    @test opt <= norm(A - H) <= norm(A - G)
end

@testset "SVD" begin
    G = approx(sogn(A, X, Y))
    exact = svdvals(G)[1:r]
    for f in (sosvd_gram, tyuc17, cemt25)
        F = f(A, X, Y, Psi)
        @test F[2][1:r] ≈ exact
        @test rec(F) ≈ G
        @test orthogonality_loss(F[1]) < 1e-10 && orthogonality_loss(F[3]) < 1e-10
    end
    F = sosvd(A, X, Y, Psi)
    @test rec(F) ≈ G
    @test orthogonality_loss(Y * F[1]) < 1e-10 && orthogonality_loss(Psi * F[3]) < 1e-10
    # Two-sided bound of the paper, with the measured distortions of Y and Psi.
    dist(S, Q) = maximum(abs.(svdvals(S * householder_qr(Q)[1]) .- 1))
    a, b = dist(Y, F[1]), dist(Psi, F[3])
    @test all((1 - a) * (1 - b) .* exact .<= F[2] .* (1 + 1e-10)) || a >= 1 || b >= 1
    @test all(F[2] .<= (1 + a) * (1 + b) .* exact .* (1 + 1e-10))
    @test rec(randsvd(A, X)) ≈ approx(hmt(A, X))
end
