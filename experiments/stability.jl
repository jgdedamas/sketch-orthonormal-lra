# Figure "stability" (Section 6.1): accuracy and orthogonality when the sample AX becomes
# ill-conditioned, κ(AX) ≈ κ from 1e2 to 1e16. Medians over 10 draws.
#
#     julia --project=. experiments/stability.jl

include("common.jl")

const METHODS = [
    "HMT"              => (A, X, Y) -> hmt(A, X),
    "soHMT"            => sohmt,
    "pHMT"             => phmt,
    "GN"               => gn,
    "GN unstable"      => gn_unstable,
    "soGN"             => sogn,
    "soGN (RGS)"       => (A, X, Y) -> sogn(A, X, Y; orth = rgs),
    "soGN (RGS, full)" => (A, X, Y) -> sogn_full(A, X, Y; orth = rgs),
]

"""Error and diagnostics of one method: ℓ2 loss, sketch loss and condition number of its basis."""
function diagnose(A, F, Y)
    err = approximation_error(A, F)
    F.Q === nothing && return (err, NaN, NaN, NaN)
    return (err, orthogonality_loss(F.Q), orthogonality_loss(Y * F.Q), cond(F.Q))
end

function stability(; n = 600, r = 50, l = 25, κs = 10.0 .^ (2:2:16), draws = 10)
    Random.seed!(SEED)
    rows = []
    for κ in κs
        σ = singular_values_illcond(n, r, κ)
        optimal = norm(σ[r+1:end])
        condAX = Float64[]
        results = Dict(name => [] for (name, _) in METHODS)
        for _ in 1:draws
            A = householder_times_diagonal(n, n, σ)
            X, Y = gaussian_test_matrix(n, r), sparse_sign(r + l, n)
            push!(condAX, cond(A * X))
            for (name, method) in METHODS
                push!(results[name], diagnose(A, method(A, X, Y), Y))
            end
        end
        for (name, _) in METHODS
            err, loss, sketch_loss, condQ = (median(getindex.(results[name], k)) for k in 1:4)
            push!(rows, (name, κ, median(condAX), err / optimal, loss, sketch_loss, condQ))
        end
        @printf("κ = %.0e done\n", κ)
    end
    header = ("method", "kappa", "cond_AX", "error_over_optimal", "loss_l2", "loss_sketch", "cond_Q")
    # The quotes protect the commas of the method names.
    write_csv("stability", header, [("\"$(row[1])\"", row[2:end]...) for row in rows])
    return rows
end

function plot_stability(rows)
    curve(name, k) = ([row[3] for row in rows if row[1] == name], [row[k] for row in rows if row[1] == name])
    axis(ylabel, ymin, ytick) = @pgf Axis({footnotesize, height = "5.6cm", width = "7.5cm", grid = "both",
        xmode = "log", ymode = "log", legend_pos = "north west", legend_style = "{font=\\tiny}",
        xtick = "{1e2,1e6,1e10,1e14}", ymin = ymin, ymax = 1e16, ytick = ytick,
        xlabel = raw"$\kappa(AX)$", ylabel = ylabel})

    for (panel, names) in (("double", ["HMT", "soHMT", "pHMT"]),
                           ("single", ["GN", "GN unstable", "soGN", "soGN (RGS)", "soGN (RGS, full)"]))
        ax = axis(raw"$\|A - \hat{A}_r\|_{\mathrm{F}} \,/\, \|A - A_r\|_{\mathrm{F}}$", 1, "{1e0,1e4,1e8,1e12,1e16}")
        for name in names
            add_curve!(ax, curve(name, 4)..., name; STYLE[name]...)
        end
        write_figure("stability_$(panel)_err", ax)
    end

    diagnostics() = axis("", 1e-16, "{1e-16,1e-12,1e-8,1e-4,1e0}")
    l2, sketched, condQ = raw": $\|I - Q^TQ\|_2$", raw": $\|I - (Y^TQ)^T(Y^TQ)\|_2$", raw": $\kappa(Q)$"
    ax = diagnostics()
    for name in ("HMT", "pHMT")
        add_curve!(ax, curve(name, 5)..., name * l2; STYLE[name]...)
    end
    add_curve!(ax, curve("soHMT", 6)..., "soHMT" * sketched; STYLE["soHMT"]...)
    add_curve!(ax, curve("soHMT", 7)..., "soHMT" * condQ; STYLE["soHMT"]..., style = "dashed")
    write_figure("stability_double_diag", ax)

    ax = diagnostics()
    for name in ("soGN", "soGN (RGS)")
        add_curve!(ax, curve(name, 6)..., name * sketched; STYLE[name]...)
        add_curve!(ax, curve(name, 7)..., name * condQ; STYLE[name]..., style = "dashed")
    end
    write_figure("stability_single_diag", ax)
end

plot_stability(stability())
