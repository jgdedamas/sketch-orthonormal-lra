# Figures "same errors" (appendix): on well-conditioned matrices, HMT, soHMT and pHMT have the same
# error, and so do GN and soGN. A of size 1000 x 1000, target ranks 20 to 500, l = r/2.
# Medians over 10 draws.
#
#     julia --project=. experiments/errors.jl            # both decays of the singular values
#     julia --project=. experiments/errors.jl poly       # or only one, `poly` or `expo`

include("common.jl")

const METHODS = ["HMT" => (A, X, Y) -> hmt(A, X), "soHMT" => sohmt, "pHMT" => phmt, "GN" => gn, "soGN" => sogn]

function errors(cases; n = 1000, ranks = 20:20:500, draws = 10)
    for (name, decay) in (("poly", :polynomial), ("expo", n / 10))
        name in cases || continue
        Random.seed!(SEED)
        σ = singular_values(n, decay)
        A = householder_times_diagonal(n, n, σ)
        E = Dict(("SVD", r) => norm(σ[r+1:end]) for r in ranks)      # optimal error
        for r in ranks
            draw = map(1:draws) do _
                X, Y = gaussian_test_matrix(n, r), sparse_sign(r + r ÷ 2, n)
                [approximation_error(A, method(A, X, Y)) for (_, method) in METHODS]
            end
            for (k, (method, _)) in enumerate(METHODS)
                E[method, r] = median(getindex.(draw, k))
            end
        end
        names = [first.(METHODS); "SVD"]
        ratio(a, b) = extrema(E[a, r] / E[b, r] for r in ranks)
        @printf("%s: soHMT/HMT - 1 at most %.0e, soGN/GN - 1 at most %.0e, GN/HMT from %.2f to %.2f\n", name,
                maximum(abs.(ratio("soHMT", "HMT") .- 1)), maximum(abs.(ratio("soGN", "GN") .- 1)), ratio("GN", "HMT")...)
        write_csv("errors_$name", ("method", "r", "error"), [(k, r, E[k, r]) for k in names for r in ranks])

        for (suffix, shown) in (("", ["HMT", "soHMT", "pHMT", "SVD"]), ("_single", ["HMT", "GN", "soGN", "SVD"]))
            ax = @pgf Axis({footnotesize, height = "6cm", width = "6cm", xlabel = raw"rank $r$",
                ylabel = raw"$\|A - \hat{A}_r\|_{\mathrm{F}}$", grid = "both", ymode = "log", xtick = "{100,200,300,400,500}",
                legend_pos = "south west", legend_style = "{nodes={scale=0.7, transform shape}}"})
            for k in shown
                add_curve!(ax, ranks, [E[k, r] for r in ranks], k; STYLE[k]...)
            end
            write_figure("same_errors_$name$suffix", ax)
        end
    end
end

errors(isempty(ARGS) ? ["poly", "expo"] : ARGS)
