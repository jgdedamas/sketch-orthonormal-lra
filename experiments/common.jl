# Shared by all experiment scripts: setup, output files and plot styles.

using SketchOrthonormalLRA
using LinearAlgebra, Random, Statistics, Printf
using PGFPlotsX

BLAS.set_num_threads(1)      # all the results of the paper are single-threaded
const SEED = 1234

const OUTPUT = joinpath(@__DIR__, "..", "output")
mkpath(OUTPUT)

"""Write `rows` (tuples) to `output/<name>.csv`."""
function write_csv(name, header, rows)
    open(joinpath(OUTPUT, name * ".csv"), "w") do io
        println(io, join(header, ","))
        foreach(row -> println(io, join(row, ",")), rows)
    end
    println("wrote output/$name.csv")
end

"""Write a figure to `output/<name>.pgf`, to be included in LaTeX with \\input."""
function write_figure(name, axis)
    PGFPlotsX.save(joinpath(OUTPUT, name * ".pgf"), axis)
    println("wrote output/$name.pgf")
end

"""Add the curve `(x, y)` to `axis`, with its legend entry (none if `label` is `nothing`)."""
function add_curve!(axis, x, y, label; options...)
    p = @pgf Plot({}, Coordinates(collect(x), collect(y)))
    for (k, v) in options
        p[replace(string(k), "_" => " ")] = v
    end
    if label === nothing
        p["forget plot"] = nothing
        push!(axis, p)
    else
        push!(axis, p, LegendEntry(label))
    end
end

# One color and marker per method, the same in all figures.
const STYLE = Dict(
    "HMT"               => (color = "teal",          mark = "o"),
    "HMT (Householder)" => (color = "teal",          mark = "+", style = "dashed"),
    "soHMT"             => (color = "brown",         mark = "triangle"),
    "pHMT"              => (color = "olive",         mark = "square"),
    "GN"                => (color = "violet",        mark = "diamond"),
    "GN unstable"       => (color = "gray",          mark = "x"),
    "soGN"              => (color = "purple",        mark = "asterisk"),
    "soGN (RGS)"        => (color = "orange",        mark = "star"),
    "soGN (RGS, full)"  => (color = "pink!80!black", mark = "pentagon"),
    "SVD"               => (color = "black",         mark = "-"),
    "soSVD"             => (color = "brown",         mark = "asterisk"),
    "soSVD + Gram"      => (color = "olive",         mark = "star"),
    "TYUC17"            => (color = "violet",        mark = "diamond"),
    "CEMT25"            => (color = "orange",        mark = "square"),
    "MN24"              => (color = "gray",          mark = "x"),
    "randSVD"           => (color = "teal",          mark = "o"),
)

"""Error ‖A - Â‖_F of the approximation returned by a method of `lowrank.jl`."""
approximation_error(A, F) = norm(A - F.left * F.right)

"""Run `ex` after a garbage collection, and return `(result, seconds)`."""
macro clean_timed(ex)
    quote
        GC.gc(false)
        local t = @elapsed local value = $(esc(ex))
        value, t
    end
end

"""Interquartile range relative to the median, a measure of the spread of the timings."""
spread(v) = (quantile(v, 0.75) - quantile(v, 0.25)) / median(v)
