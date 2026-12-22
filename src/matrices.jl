# Test matrices with prescribed singular values.

"""
    householder_times_diagonal(m, n, σ)

m x n matrix `A = P * diagm(σ)`, where `P` is a random Householder reflector. Its singular values
are exactly `σ`, and it costs only O(mn) operations to build, without any QR factorization.
"""
function householder_times_diagonal(m, n, σ)
    v, β = householder_vector(randn(m))
    A = zeros(m, n)
    @views for j in 1:n
        A[:, j] .= (-σ[j] * v[j] * β) .* v
        A[j, j] += σ[j]
    end
    return A
end

"""Vector `v` with `v[1] = 1` and scalar `β` such that `I - β v v'` maps `x` to a multiple of e_1."""
@views function householder_vector(x)
    v = copy(x)
    s = dot(x[2:end], x[2:end])
    s <= 1e-14 && return v, 0.0
    μ = sqrt(x[1]^2 + s)
    v[1] = x[1] <= 0 ? x[1] - μ : -s / (x[1] - μ)     # avoids cancellation
    β = 2 * v[1]^2 / (s + v[1]^2)
    v ./= v[1]
    return v, β
end

"""
    singular_values(n, decay)

The two families of singular values of the paper: `:polynomial` for σ_i = 1/i, or a number `c`
for the exponential decay σ_i = exp(-i/c).
"""
singular_values(n, decay::Symbol) =
    decay == :polynomial ? [1.0 / i for i in 1:n] : error("unknown decay $decay")
singular_values(n, c::Real) = [exp(-i / c) for i in 1:n]

"""
    singular_values_illcond(n, r, κ)

Geometric decay from 1 to 1/κ over the first `r` values, so that κ(AX) ≈ κ for a sample of size
`r`, followed by the slow tail σ_i = r / (κ i), so that the optimal rank-r error is not negligible.
"""
singular_values_illcond(n, r, κ) =
    [i <= r ? κ^(-(i - 1) / (r - 1)) : κ^(-1.0) * (r / i) for i in 1:n]
