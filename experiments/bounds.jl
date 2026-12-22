# Figure "bounds" (Section 5): approximate singular values σ_i(M) of soSVD against the bounds
#     (1-ε_Y)(1-ε_Ψ) σ_i(Â) <= σ_i(M) <= (1+ε_Y)(1+ε_Ψ) σ_i(Â),
# where Â is the soGN approximation, whose exact singular values are given by soSVD + Gram.
# One draw of the random matrices. The distortions ε are the estimates √(k/s).
#
#     julia --project=. experiments/bounds.jl

include("common.jl")

function bounds(; n = 300, r = 100, l = 50, d = 200)
    ε_Y, ε_Psi = distortion(r, r + l), distortion(r + l, d)
    lower, upper = (1 - ε_Y) * (1 - ε_Psi), (1 + ε_Y) * (1 + ε_Psi)
    for (name, decay) in (("so_SVD_expo", n / 10), ("so_SVD_polynom", :polynomial))
        Random.seed!(SEED)
        σ = singular_values(n, decay)
        A = householder_times_diagonal(n, n, σ)
        X, Y, Psi = gaussian_test_matrix(n, r), sparse_sign(r + l, n), sparse_sign(d, n)
        θ = sosvd(A, X, Y, Psi)[2]
        exact = sosvd_gram(A, X, Y, Psi)[2]

        ratio = θ ./ exact
        @printf("%s: σ_i(M)/σ_i(Â) between %.2f and %.2f, bounds %.3f and %.2f\n",
                name, extrema(ratio)..., lower, upper)
        all(lower .<= ratio .<= upper) || @warn "bounds violated: the estimated ε are too small here"
        write_csv(name, ("i", "sigma_M", "sigma_Ahat", "sigma_A"), zip(1:r, θ, exact, σ))

        axis = @pgf Axis({footnotesize, height = "7.1cm", width = "7.1cm", xlabel = raw"index $i$",
            ylabel = "singular values", grid = "both", ymode = "log", xtick = "{0,25,50,75,100}", ymax = 100, legend_pos = "north east",
            legend_style = "{nodes={scale=0.7, transform shape}}", legend_columns = 2})
        bound = (color = "black", style = "densely dashdotdotted", line_width = "1.5pt")
        add_curve!(axis, 1:r, upper .* exact, nothing; bound...)
        add_curve!(axis, 1:r, lower .* exact, raw"bounds \cref{eq:soSVD_bounds}"; bound...)
        for (y, label, color, mark) in ((θ, raw"$\sigma_i(S_1^T R_2^T)$", "teal", "o"),
                                        (exact, raw"$\sigma_i(\Arh{\soGN})$", "olive", "diamond"),
                                        (σ[1:r], raw"$\sigma_i(A)$", "brown", "square"))
            add_curve!(axis, 1:r, y, label; color, mark, mark_repeat = 25)
        end
        write_figure(name, axis)
    end
end

bounds()
