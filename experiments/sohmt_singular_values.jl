# Figure "soHMT singular values" (appendix): singular values of A, of the soHMT approximation, and
# of the triangular factor R2 of the sketch-orthonormal QR factorization (Q1' A)' = Q2 R2.
# A of size 600 x 600, r = 50. The sketch is larger here than in errors.jl, l = 4r instead of r/2,
# i.e. ε ≈ 0.45. One draw of the random matrices.
#
#     julia --project=. experiments/sohmt_singular_values.jl

include("common.jl")

function sohmt_singular_values(; n = 600, r = 50, l = 200)
    for (name, decay, title) in (("soHMT_svals_expo", n / 10, raw"$\sigma_i(A) = e^{-i/60}$"),
                                 ("soHMT_svals_polynom", :polynomial, raw"$\sigma_i(A) = 1/i$"))
        Random.seed!(SEED)
        σ = singular_values(n, decay)
        A = householder_times_diagonal(n, n, σ)
        X, Y, Psi = gaussian_test_matrix(n, r), sparse_sign(r + l, n), sparse_sign(r + l, n)
        F = sohmt(A, X, Y)
        exact = svdvals(F.left * F.right)[1:r]
        _, R2, _ = rcholesky_qr(Matrix((F.Q' * A)'), Psi)
        θ = svdvals(R2)
        @printf("%s: σ_i(R2)/σ_i(Â) between %.2f and %.2f\n", name, extrema(θ ./ exact)...)
        write_csv(name, ("i", "sigma_A", "sigma_Ahat", "sigma_R2"), zip(1:r, σ, exact, θ))

        axis = @pgf Axis({footnotesize, title = title, height = "6cm", width = "6cm", grid = "both",
            ymode = "log", xlabel = raw"index $i$", ylabel = raw"$\sigma_i$", mark_repeat = 5, xtick = "{0,10,20,30,40,50}",
            legend_style = "{nodes={scale=0.7, transform shape}}",
            legend_pos = name == "soHMT_svals_expo" ? "south west" : "north east"})
        add_curve!(axis, 1:r, σ[1:r], raw"$\sigma_i(A)$"; color = "teal", mark = "diamond")
        add_curve!(axis, 1:r, exact, raw"$\sigma_i(\Arh{\soHMT})$"; color = "olive", mark = "o")
        add_curve!(axis, 1:r, θ, raw"$\sigma_i(R_2)$"; color = "violet", mark = "triangle")
        write_figure(name, axis)
    end
end

sohmt_singular_values()
