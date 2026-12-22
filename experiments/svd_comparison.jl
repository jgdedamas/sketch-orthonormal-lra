# Section 6.3: accuracy and cost of the single-pass SVD, for A of size 6000 x 3000 with
# σ_i = exp(-i/20). Timings: run on an idle machine.
#
#     julia --project=. experiments/svd_comparison.jl figure   # figure, medians over 9 runs
#     julia --project=. experiments/svd_comparison.jl table    # table on l/r, medians over 15 runs

include("common.jl")

const METHODS = ["soSVD" => sosvd, "soSVD + Gram" => sosvd_gram, "TYUC17" => tyuc17,
                 "CEMT25" => cemt25, "MN24" => mn24, "randSVD" => randsvd]

"""Largest relative error on the dominant half of the computed singular values."""
relative_error(θ, σ, r) = maximum(abs.(θ[1:r÷2] .- σ[1:r÷2]) ./ σ[1:r÷2])

function test_matrix(m, n)
    σ = singular_values(n, 20)
    return householder_times_diagonal(m, n, σ), σ
end

function figure(; m = 6000, n = 3000, ranks = 100:100:400, runs = 9)
    Random.seed!(SEED)
    A, σ = test_matrix(m, n)
    names = first.(METHODS)
    E = Dict((name, r) => Float64[] for name in names, r in ranks)
    T = deepcopy(E)
    gaps = Dict(r => 0.0 for r in ranks)          # between the three exact single-pass SVDs
    losses = Dict((name, r) => NaN for name in names, r in ranks)
    for r in ranks
        for run in 0:runs                         # run 0: compilation and orthogonality checks
            X, Y, Psi = gaussian_test_matrix(n, r), sparse_sign(r + r ÷ 2, m), sparse_sign(round(Int, 2.25r), n)
            θ = Dict{String,Vector{Float64}}()
            for i in eachindex(METHODS)           # the order of the methods rotates between runs
                name, method = METHODS[mod1(i + run, length(METHODS))]
                (U, s, V), t = @clean_timed method(A, X, Y, Psi)
                θ[name] = s
                if run == 0
                    U === nothing || (losses[name, r] = max(orthogonality_loss(U), orthogonality_loss(V)))
                else
                    push!(T[name, r], t)
                    push!(E[name, r], relative_error(s, σ, r))
                end
            end
            for name in ("TYUC17", "CEMT25")
                gaps[r] = max(gaps[r], relative_error(θ[name], θ["soSVD + Gram"], r))
            end
        end
        @printf("r = %d: soSVD + Gram, TYUC17 and CEMT25 agree to %.0e\n", r, gaps[r])
    end
    for name in names, r in ranks
        @printf("%-13s r = %d  error %.2e  time %.3f s  loss of orthogonality %.0e\n",
                name, r, median(E[name, r]), median(T[name, r]), losses[name, r])
    end
    write_csv("svd_comparison", ("method", "r", "error", "time_seconds", "time_spread", "loss_l2"),
              [(name, r, median(E[name, r]), median(T[name, r]), spread(T[name, r]), losses[name, r])
               for name in names for r in ranks])

    legend = "{at={(0.5,-0.24)}, anchor=north, legend columns=2, font=\\tiny}"
    accuracy = @pgf Axis({footnotesize, height = "6.5cm", width = "7.5cm", grid = "major", ymode = "log",
        ytick = "{1e-10,1e-8,1e-6,1e-4,1e-2,1e0}", legend_style = legend, xtick = "{100,200,300,400}",
        xlabel = raw"target rank $r$", ylabel = raw"$\max_{i \leq r/2} |\theta_i - \sigma_i(A)| / \sigma_i(A)$"})
    timing = @pgf Axis({footnotesize, height = "6.5cm", width = "7.5cm", grid = "both", ymin = 0,
        legend_style = legend, xtick = "{100,200,300,400}", xlabel = raw"target rank $r$",
        ylabel = "execution time (s)"})
    for name in names
        passes = name == "randSVD" ? "2-pass" : name == "MN24" ? "1-pass, values only" : "1-pass"
        for (axis, D) in ((accuracy, E), (timing, T))
            add_curve!(axis, ranks, [median(D[name, r]) for r in ranks], "$name ($passes)"; STYLE[name]...)
        end
    end
    write_figure("svd_accuracy", accuracy)
    write_figure("svd_time", timing)
end

function table(; m = 6000, n = 3000, r = 200, oversampling = (0.5, 1, 2, 4, 8), runs = 15)
    Random.seed!(SEED)
    A, σ = test_matrix(m, n)
    rows = []
    for c in oversampling                         # c = l/r
        s = round(Int, (1 + c) * r)
        errors, times = Float64[], Float64[]
        for run in 0:runs                         # run 0: compilation
            X, Y, Psi = gaussian_test_matrix(n, r), sparse_sign(s, m), sparse_sign(round(Int, 1.5s), n)
            (_, θ, _), t = @clean_timed sosvd(A, X, Y, Psi)
            run == 0 && continue
            push!(errors, relative_error(θ, σ, r))
            push!(times, t)
        end
        ε = distortion(r, s)
        push!(rows, (c, ε, median(errors), median(times)))
        @printf("l/r = %.1f  ε = %.2f  error %.2f  time %.2f s\n", rows[end]...)
    end
    write_csv("svd_table", ("l_over_r", "epsilon", "error", "time_seconds"), rows)
end

isempty(ARGS) && error("choose `figure`, `table`, or both")
"figure" in ARGS && figure()
"table" in ARGS && table()
