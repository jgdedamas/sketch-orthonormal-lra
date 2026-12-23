# Sketch-orthonormal low-rank approximation

Julia code for the experiments of the paper

> Jean-Guillaume de Damas, *From least squares to single-pass SVD: low-rank approximation
> with sketch-orthonormal bases*, 2026.

It contains short implementations of the methods (soHMT, pHMT, soGN, soSVD) and of the methods they
are compared with, and one script per experiment, which writes the figures of the paper.

## Quick start

You need [Julia](https://julialang.org/downloads/) 1.12. The versions of all packages are fixed in
`Manifest.toml`. From the root of the repository:

```
julia --project=. -e 'using Pkg; Pkg.instantiate()'    # install the packages, once
julia --project=. test/runtests.jl                     # check the installation, a few seconds
julia --project=. run_all.jl                           # all experiments, about 7 minutes
```

The results are written to `output/`, as `.csv` files for the numbers and `.pgf` files for the
figures. `run_all.jl` ends by comparing them with the reference values stored in `results/`.
To see all the figures in one PDF, run `pdflatex figures.tex`.

## Using the methods

This computes the SVD of a rank-100 approximation, reading the matrix only once:

```julia
using SketchOrthonormalLRA

m, n, r = 6000, 3000, 100
A   = householder_times_diagonal(m, n, singular_values(n, 20))   # σ_i = exp(-i/20)
X   = gaussian_test_matrix(n, r)        # test matrix
Y   = sparse_sign(150, m)               # Y^T in the paper, of size r+l = 1.5r
Psi = sparse_sign(225, n)               # sketch of the row space, of size d = 2.25r

U, σ, V = sosvd_gram(A, X, Y, Psi)      # A ≈ U * Diagonal(σ) * V'
```

| Function | Method | Passes over A |
|---|---|---|
| `hmt` | HMT, by default with modified Gram–Schmidt | 2 |
| `sohmt`, `phmt` | soHMT and pHMT | 2 |
| `gn`, `gn_unstable` | generalized Nyström, in the stable and unstable evaluation orders | 1 |
| `sogn`, `sogn_full` | soGN, and soGN with the full oblique projector | 1 |
| `sosvd` | soSVD: approximate singular values, sketch-orthonormal factors | 1 |
| `sosvd_gram` | soSVD + Gram: exact SVD of the soGN approximation | 1 |
| `tyuc17`, `cemt25` | single-pass SVDs of Tropp et al. (2017) and Camaño et al. (2025) | 1 |
| `mn24` | singular values of the core sketch, Meier and Nakatsukasa (2024) | 1 |
| `randsvd` | randomized SVD of Halko, Martinsson and Tropp (2011) | 2 |

The low-rank approximation methods return `(; left, right, Q)`, with `A ≈ left * right`. The SVD
methods return `(U, σ, V)`. In the code, `Y` stands for the matrix written Y^T in the paper.

## Reproducing each figure

Each script runs on its own, with `julia --project=. experiments/<script>`.

| Paper | Script | Files in `output/` | Time |
|---|---|---|---|
| Section 5, bounds on the soSVD values | `bounds.jl` | `so_SVD_*` | 5 s |
| Section 6.1, stability | `stability.jl` | `stability*` | 10 s |
| Section 6.2, speed-up over HMT | `speedup.jl` | `speedup.csv`, `*_pass_speedup_diffr.pgf` | 2 min |
| Section 6.3, figure | `svd_comparison.jl figure` | `svd_comparison.csv`, `svd_accuracy.pgf`, `svd_time.pgf` | 90 s |
| Section 6.3, table | `svd_comparison.jl table` | `svd_table.csv` | 45 s |
| Appendix, approximation errors | `errors.jl` | `errors_*.csv`, `same_errors_*.pgf` | 2 min |
| Appendix, singular values from soHMT | `sohmt_singular_values.jl` | `soHMT_svals_*` | 5 s |

These times were measured on an Apple M3 Max. `speedup.jl` uses a 20000 × 5000 matrix and needs
about 3 GB of memory.

## What to expect

**Errors, singular values and condition numbers** should agree with `results/` within 1%. All
experiments use a fixed random seed. Julia may change its random number generator between
minor versions, so other versions than 1.12 can give different draws, and slightly different values.

**Quantities at the level of the rounding errors** depend on the processor and on the BLAS library.
These are the losses of orthogonality, and the errors of the methods that break down when
κ(AX) is large. They should have the same order of magnitude.

**Times and speed-ups** depend on the machine. The paper reports medians on an Apple M3 Max, with
the OpenBLAS library shipped with Julia and a single thread, which the scripts set themselves. Run
the timed scripts (`speedup.jl` and `svd_comparison.jl`) on an otherwise idle machine. With another
BLAS library or more threads, the ratios between methods can change.

`experiments/compare.jl` applies these rules, and says which results agree.

## Contents

```
src/            the methods
  matrices.jl           test matrices with prescribed singular values
  sketching.jl          Gaussian and Sparse Sign matrices
  orthogonalization.jl  Householder QR, MGS, RCholeskyQR, RCholeskyQR2, RGS
  lowrank.jl            HMT, soHMT, pHMT, GN, soGN
  svd.jl                soSVD, soSVD + Gram, and the SVDs they are compared with
experiments/    one script per experiment, and compare.jl
results/        reference values; the times are those reported in the paper
test/           checks of the methods on small matrices
run_all.jl      runs everything
figures.tex     shows all the figures of output/ in one PDF
```

## Citation and licence

Please cite the paper if you use this code; see `CITATION.cff`. The code is released under the MIT
licence.
