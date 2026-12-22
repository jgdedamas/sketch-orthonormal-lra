# Figure "speed-up" (Section 6.2): execution time relative to HMT, for A of size 20000 x 5000 and
# target ranks 100 to 500. Medians over 7 runs. Timings: run on an idle machine.
#
#     julia --project=. experiments/speedup.jl

include("common.jl")

"""
Times of all methods for one draw of `X` and `Y`. The products with `A` are the same operation in
every method that needs them: they are timed once and shared, so that the ratios between methods
only reflect what differs between them.
"""
function time_methods(A, r)
    m, n = size(A)
    X, Y = gaussian_test_matrix(n, r), sparse_sign(r + r ÷ 2, m)

    AX, t_AX = @clean_timed A * X
    _, t_YA = @clean_timed Y * A
    _, t_mgs = @clean_timed mgs(AX)
    _, t_householder = @clean_timed householder_qr(AX)
    (Q, _, _), t_rchol = @clean_timed rcholesky_qr(AX, Y)
    _, t_gram = @clean_timed cholesky(Hermitian(Q' * Q))
    _, t_rchol2 = @clean_timed rcholesky_qr2(AX, Y)
    _, t_core = @clean_timed householder_qr(Y * AX)
    _, t_QA = @clean_timed Q' * A

    double, single = t_AX + t_QA, t_AX + t_YA
    return Dict("HMT" => double + t_mgs, "HMT (Householder)" => double + t_householder,
                "soHMT" => double + t_rchol + t_gram, "pHMT" => double + t_rchol2,
                "GN" => single + t_core, "soGN" => single + t_rchol,
                # Building blocks, for the discussion in the text.
                "[A X]" => t_AX, "[Q' A]" => t_QA, "[Y A]" => t_YA, "[MGS]" => t_mgs,
                "[Householder QR]" => t_householder, "[RCholeskyQR]" => t_rchol)
end

function speedup(; m = 20_000, n = 5_000, ranks = 100:100:500, runs = 7)
    Random.seed!(SEED)
    A = householder_times_diagonal(m, n, singular_values(n, n / 10))
    time_methods(randn(600, 300), 20)            # compilation
    rows, S = [], Dict()
    for r in ranks
        T = [time_methods(A, r) for _ in 1:runs]
        for name in sort(collect(keys(T[1])))
            t = getindex.(T, name)
            S[name, r] = median(getindex.(T, "HMT") ./ t)
            push!(rows, (name, r, S[name, r], median(t), spread(t)))
        end
        @printf("r = %d: soHMT %.2f, pHMT %.2f, GN %.2f, soGN %.2f times faster than HMT\n",
                r, S["soHMT", r], S["pHMT", r], S["GN", r], S["soGN", r])
    end
    write_csv("speedup", ("method", "r", "time_speedup", "time_seconds", "time_spread"), rows)

    for (panel, names) in (("double", ["soHMT", "pHMT"]), ("single", ["GN", "soGN"]))
        ax = @pgf Axis({footnotesize, height = "6cm", width = "8cm", xlabel = raw"target rank $r$",
            ylabel = "runtime(HMT) / runtime", grid = "both", xtick = "{100,200,300,400,500}",
            legend_style = "{at={(0.5,-0.24)}, anchor=north, legend columns=2, nodes={scale=0.7, transform shape}}"})
        for name in ["HMT"; "HMT (Householder)"; names]
            label = get(Dict("HMT" => "HMT (MGS)", "HMT (Householder)" => "HMT (Householder QR)"), name, name)
            add_curve!(ax, ranks, [S[name, r] for r in ranks], label; STYLE[name]...)
        end
        write_figure("$(panel)_pass_speedup_diffr", ax)
    end
end

speedup()
