# Runs all the experiments of the paper one after the other, then compares the results with the
# reference values. About 7 minutes; use an idle machine, since several experiments are timed.
#
#     julia --project=. run_all.jl

const EXPERIMENTS = [`bounds.jl`, `stability.jl`, `speedup.jl`, `svd_comparison.jl figure table`,
                     `errors.jl`, `sohmt_singular_values.jl`, `compare.jl`]

for experiment in EXPERIMENTS
    script, args... = experiment.exec
    println("\n=== ", join(experiment.exec, " "), " ===")
    flush(stdout)
    run(`$(Base.julia_cmd()) --project=$(@__DIR__) $(joinpath(@__DIR__, "experiments", script)) $args`)
end
