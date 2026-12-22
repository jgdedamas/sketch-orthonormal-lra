# Compares the files of `output/`, just computed, with the reference values of `results/`.
#
#     julia --project=. experiments/compare.jl
#
# - Errors, singular values and condition numbers must agree within 1%.
# - Quantities at the level of the rounding errors depend on the processor and on the BLAS
#   library, so they only have to agree within a factor 10. These are the losses of orthogonality,
#   and in the stability experiment the errors of the methods that break down, for κ >= 1e10.
# - Times and speed-ups depend on the machine: their differences are shown, but never fail.

using Printf

const ROOT = joinpath(@__DIR__, "..")

"""Rows of a CSV file as vectors of strings; commas between quotes are part of the text."""
read_csv(path) = [strip.(split(line, r",(?=(?:[^\"]*\"[^\"]*\")*[^\"]*$)")) for line in eachline(path)]

"""Is this value determined by rounding errors?"""
function is_roundoff(column, row, header)
    startswith(column, "loss") && return true
    i = findfirst(==("kappa"), header)
    return column == "error_over_optimal" && parse(Float64, row[i]) >= 1e10
end

function compare(file)
    new, ref = read_csv(joinpath(ROOT, "output", file)), read_csv(joinpath(ROOT, "results", file))
    header = ref[1]
    if new[1] != header || length(new) != length(ref)
        println("$file: DIFFERENT layout")
        return false
    end
    ok = true
    for (j, column) in enumerate(header)
        column in ("method", "i", "r", "kappa", "l_over_r", "epsilon", "time_spread") && continue
        worst = 0.0                                 # largest relative difference
        good = true
        for (a, b) in zip(new[2:end], ref[2:end])
            x, y = parse(Float64, a[j]), parse(Float64, b[j])
            isnan(x) && isnan(y) && continue
            worst = max(worst, abs(x - y) / abs(y))
            roundoff = is_roundoff(column, a, header)
            good &= roundoff ? 0.1 <= x / y <= 10 : abs(x - y) <= 0.01 * abs(y)
        end
        time = startswith(column, "time")
        status = time ? "(machine-dependent)" : good ? "ok" : "DIFFERENT"
        ok &= time || good
        @printf("%-26s %-20s largest relative difference %8.1e  %s\n", file, column, worst, status)
    end
    return ok
end

function main()
    files = filter(endswith(".csv"), readdir(joinpath(ROOT, "results")))
    missing_files = filter(f -> !isfile(joinpath(ROOT, "output", f)), files)
    results = [compare(f) for f in files if !(f in missing_files)]
    foreach(f -> println(f, ": not computed yet"), missing_files)
    isempty(results) && error("nothing to compare: run the experiments first")
    println(all(results) ? "\nAll computed results agree with the reference values." :
                           "\nSome results differ from the reference values.")
    exit(all(results) ? 0 : 1)
end

main()
