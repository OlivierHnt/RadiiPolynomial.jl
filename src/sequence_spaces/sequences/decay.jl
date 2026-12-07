# decay of a sequence, fitted on its coefficients: log|aₖ| ≈ α - β x(|k|) in each direction

"""
    geometricweight(a::Sequence{<:SequenceSpace})

Compute an approximation of the geometric decay rate of `a`, by a least squares
fit of the logarithm of the absolute value of its coefficients, up to the index
where they reach the level of the noise.

See also: [`GeometricWeight`](@ref), [`IdentityWeight`](@ref),
[`AlgebraicWeight`](@ref), [`algebraicweight`](@ref) and [`BesselWeight`](@ref).

# Examples

```jldoctest
julia> rate(geometricweight(Sequence(Taylor(10), [inv(2.0^i) for i in 0:10]))) ≈ 2
true

julia> rate.(geometricweight(Sequence(Taylor(10) ⊗ Fourier(3, 1.0), vec([inv(2.0^i * 3.0^abs(j)) for i in 0:10, j in -3:3])))) .≈ (2, 3)
(true, true)
```
"""
geometricweight(a::Sequence{<:SequenceSpace}) = _per_space(space(a), _fit_decay(GeometricWeight, space(a), coefficients(a))[1])

"""
    algebraicweight(a::Sequence{<:SequenceSpace})

Compute an approximation of the algebraic decay rate of `a`, by a least squares
fit of the logarithm of the absolute value of its coefficients, up to the index
where they reach the level of the noise.

See also: [`AlgebraicWeight`](@ref), [`IdentityWeight`](@ref),
[`GeometricWeight`](@ref), [`geometricweight`](@ref) and [`BesselWeight`](@ref).

# Examples

```jldoctest
julia> rate(algebraicweight(Sequence(Taylor(10), [inv((1.0 + i)^2) for i in 0:10]))) ≈ 2
true

julia> rate.(algebraicweight(Sequence(Taylor(10) ⊗ Fourier(3, 1.0), vec([inv((1.0 + i)^2 * (1.0 + abs(j))^3) for i in 0:10, j in -3:3])))) .≈ (2, 3)
(true, true)
```
"""
algebraicweight(a::Sequence{<:SequenceSpace}) = _per_space(space(a), _fit_decay(AlgebraicWeight, space(a), coefficients(a))[1])

# the weight, geometric or algebraic, fitting the coefficients the best
weight(a::Sequence{<:SequenceSpace}) = _per_space(space(a), _fitted_weight(space(a), coefficients(a)))

# one weight for a space with a single direction, one per direction otherwise
_per_space(::BaseSpace, w::Tuple{Any}) = w[1]
_per_space(::TensorSpace, w::Tuple) = w

# a weight is fitted by dispatch on its type: `GeometricWeight` for x(k) = k, that is |aₖ| ≈ C ν^-|k| with the
# rate ν = e^β, and `AlgebraicWeight` for x(k) = log(1 + k), that is |aₖ| ≈ C (1 + |k|)^-s with the rate s = β

_abscissa(::Type{GeometricWeight}, k::Int) = float(k)
_abscissa(::Type{AlgebraicWeight}, k::Int) = log1p(k)

_decay_rate(::Type{GeometricWeight}, β) = exp(β)
_decay_rate(::Type{AlgebraicWeight}, β) = β

# weight of each direction and residual of the fit. Each
# direction is fitted on its coefficients before the noise, for coefficients known down to the rounding floor
# (see `NoiseLevel`), followed by the largest one of the noise: the level the sequence has decayed to
function _fit_decay(W::Union{Type{GeometricWeight},Type{AlgebraicWeight}}, s::SequenceSpace, A::AbstractVector)
    tol = _relative_level(A, _rounding_floor(A))
    fits = map(_log_marginals(s, A)) do yᵢ
        K = _before_plateau(exp.(yᵢ), tol)
        _fit_marginal(W, K == length(yᵢ) ? yᵢ : push!(yᵢ[1:K], maximum(view(yᵢ, K+1:length(yᵢ)))))
    end
    return map(f -> W(_decay_rate(W, f[1])), fits), sum(f -> f[2], fits)
end

# weight of the type fitting the coefficients the best
function _fitted_weight(s::SequenceSpace, A::AbstractVector)
    geo, geo_err = _fit_decay(GeometricWeight, s, A)
    alg, alg_err = _fit_decay(AlgebraicWeight, s, A)
    return geo_err ≤ alg_err ? geo : alg
end

# a tensor space is fitted one direction at a time, on the marginal of this direction: the logarithm of the
# largest coefficient at each index |kᵢ|, among all the indices of the other directions
function _log_marginals(s::SequenceSpace, A::AbstractVector)
    y = map(sᵢ -> fill(-Inf, order(sᵢ) + 1), _directions(desymmetrize(s)))
    for (i, k) ∈ enumerate(indices(s))
        yₖ = _log_abs(A[i])
        foreach((yᵢ, kᵢ) -> (@inbounds yᵢ[abs(kᵢ)+1] = max(yᵢ[abs(kᵢ)+1], yₖ)), y, Tuple(k))
    end
    return y
end

_log_abs(x) = Float64(log(abs(mid(x))))

#= Fit of a marginal y₀, …, y_N by a line on the indices 0:j and a constant past j; j is the one of the
   smallest residual. What is noise is not decided here but by `NoiseLevel`, before the fit: the constant
   only keeps noise which went unnoticed from flattening the line. The coefficients past j are not
   discarded: they say that the sequence has decayed to their level at the index j + 1. When fewer than 3
   coefficients are left to fit the line, its slope is the one reaching this level at j + 1. A coefficient
   equal to zero has no logarithm and says nothing: it is left out.

   Returns the slope β ≥ 0 and the residual. =#
function _fit_marginal(W::Union{Type{GeometricWeight},Type{AlgebraicWeight}}, y::Vector{Float64})
    N = length(y) - 1
    best_β, best_err = 0.0, Inf
    for j ∈ N:-1:0
        level, noise_err = _fit_noise(y, j)
        β, line_err = _fit_line(W, y, j, level)
        err = line_err + noise_err
        if err < best_err
            best_β, best_err = β, err
        end
    end
    isfinite(best_err) || return 0.0, 0.0 # no coefficient but zeros
    return ifelse(isfinite(best_β) & (best_β > 0), best_β, 0.0), best_err
end

# level of the noise past j, `nothing` if there is no coefficient past j, and its residual
function _fit_noise(y::Vector{Float64}, j::Int)
    n, sum_y, sum_y² = 0, 0.0, 0.0
    @inbounds for i ∈ j+2:length(y)
        isfinite(y[i]) || continue
        n += 1
        sum_y += y[i]
        sum_y² += y[i]^2
    end
    n == 0 && return nothing, 0.0
    return sum_y / n, max(sum_y² - sum_y^2 / n, 0.0)
end

# slope of the line on the indices 0:j, and its residual
function _fit_line(W::Union{Type{GeometricWeight},Type{AlgebraicWeight}}, y::Vector{Float64}, j::Int, level)
    n, sum_x, sum_y, sum_x², sum_xy, sum_y² = 0, 0.0, 0.0, 0.0, 0.0, 0.0
    k_max, y_max = 0, -Inf
    @inbounds for i ∈ 1:j+1
        isfinite(y[i]) || continue
        x = _abscissa(W, i - 1)
        n += 1
        sum_x += x
        sum_y += y[i]
        sum_x² += x^2
        sum_xy += x * y[i]
        sum_y² += y[i]^2
        if y[i] > y_max
            k_max, y_max = i - 1, y[i]
        end
    end
    n == 0 && return 0.0, Inf
    if n ≥ 3
        var_x = sum_x² - sum_x^2 / n
        slope = (sum_xy - sum_x * sum_y / n) / var_x
        return -slope, max(sum_y² - sum_y^2 / n - slope^2 * var_x, 0.0)
    elseif level !== nothing # from the largest coefficient down to the noise at j + 1
        return (y_max - level) / (_abscissa(W, j + 1) - _abscissa(W, k_max)), 0.0
    elseif n == 2
        var_x = sum_x² - sum_x^2 / n
        return -(sum_xy - sum_x * sum_y / n) / var_x, 0.0
    else # a single coefficient, and none past it: no decay to read
        return 0.0, 0.0
    end
end





# best rate

# rates between ν (t = 0) and ν̂ (t = 1), and beyond: the half-line from log(ν) through log(ν̂)
_interpolate(ν::Tuple, ν̂::Tuple, t) = ν .* (ν̂ ./ ν) .^ t

# rate on the half-line from ν through the proposal ν̂ which minimizes `objective` among those passing `test`,
# a test which only fails as the rates grow; `nothing` if none passes. The proposal can overestimate the rate,
# then the half-line is cut back to where the test passes, or underestimate it, then it is followed further
# while the objective decreases
function _best_rate(objective, test, ν::Tuple, ν̂::Tuple)
    function g(t)
        μ = _interpolate(ν, ν̂, t)
        return all(isfinite, μ) && test(μ) ? objective(μ) : Inf
    end
    t, g_t = 1.0, g(1.0)
    if isfinite(g_t)
        lo, hi = 0.0, 1.0
        while true
            hi = 2hi
            g_hi = g(hi)
            g_hi < g_t || break
            lo, t, g_t = t / 2, hi, g_hi
        end
    else
        t = _largest_passing(s -> isfinite(g(s)), t)
        t === nothing && return nothing
        lo, hi, g_t = 0.0, 17t / 16, g(t)
    end
    return _interpolate(ν, ν̂, _golden_section(g, lo, hi, t, g_t, hi / 100))
end

# largest t ∈ (0, t_fail), within 1/16, passing a test that only fails as t grows; `nothing` if none
# above t_fail / 2^depth
function _largest_passing(test, t_fail, depth = 30)
    t_ok, t_min = zero(t_fail), t_fail / 2^depth
    while t_fail - t_ok > max(t_ok, t_min) / 16
        t = (t_ok + t_fail) / 2
        if test(t)
            t_ok = t
        else
            t_fail = t
        end
    end
    return t_ok > 0 ? t_ok : nothing
end

# best point seen by a golden section on [lo, hi], given the value at a starting point
function _golden_section(g, lo, hi, best_s, best_g, tol)
    ϕ = (sqrt(5) - 1) / 2
    c, d = hi - ϕ * (hi - lo), lo + ϕ * (hi - lo)
    g_c, g_d = g(c), g(d)
    while true
        if g_c < best_g
            best_s, best_g = c, g_c
        end
        if g_d < best_g
            best_s, best_g = d, g_d
        end
        hi - lo > tol || return best_s
        if g_c ≤ g_d
            hi, d, g_d = d, c, g_c
            c = hi - ϕ * (hi - lo)
            g_c = g(c)
        else
            lo, c, g_c = c, d, g_d
            d = lo + ϕ * (hi - lo)
            g_d = g(d)
        end
    end
end
