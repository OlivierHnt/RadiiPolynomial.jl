# auxiliary radii ν̄ of the Cauchy estimates

#= The radii are searched, then verified. The search is not trusted, and only chooses the radii: it runs in
   Float64 whatever the precision of the input. What is rigorous is done in the precision of the input: f is
   verified to be analytic within each radii, here, and the bound is computed with them, by the caller =#
function _optimize_decay(nl::Nonlinearity, c, d, a, ν, ρ)
    ν_mag = _mag.(ν)
    radii = typeof(ν_mag)[]
    for μ ∈ _float64_search_radii(nl, c, d, a, ν, ρ)
        μ = _verified_radius(nl, a, ν_mag, ρ, map(oftype, ν_mag, μ))
        μ === nothing || push!(radii, μ)
    end
    isempty(radii) && return throw(AnalyticityError("no auxiliary radius ν̄ > ν = $(ν_mag) keeps `f` analytic within $(ρ) of the contour: analyticity violated"))
    return radii
end

# the radii μ if f is analytic within them, or else the largest verified ones between ν and μ; `nothing` if none
function _verified_radius(nl::Nonlinearity, a, ν::Tuple, ρ, μ::Tuple)
    _isentire(nl) && return μ
    verified(μ) = _check_branch_cut_poles(nl, a, _maybe_interval.(eltype(a), μ), ρ)
    verified(μ) && return μ
    t = _largest_passing(t -> verified(_interpolate(ν, μ, t)), 1.0, 8)
    return t === nothing ? nothing : _interpolate(ν, μ, t)
end

# the search on the input converted to Float64. It runs in the precision of the input instead when a value
# leaves the range of Float64, when f cannot be evaluated in Float64, or when the search finds no radii
function _float64_search_radii(nl::Nonlinearity, c, d, a, ν, ρ)
    _float64_type(eltype(a)) == eltype(a) && return _search_radii(nl, c, d, a, ν, ρ)
    radii = _try_float64_search_radii(nl, c, d, a, ν, ρ)
    return isempty(radii) ? _search_radii(nl, c, d, a, ν, ρ) : radii
end

function _try_float64_search_radii(nl::Nonlinearity, c, d, a, ν::NTuple{N}, ρ) where {N}
    none = NTuple{N,Float64}[]
    all(_fits_float64, coefficients(c)) & all(_fits_float64, coefficients(d)) & all(_fits_float64, coefficients(a)) &
        all(_fits_float64, ν) & _fits_float64(ρ) || return none
    try
        return _search_radii(nl, _float64(c), _float64(d), _float64(a), map(_float64, ν), _float64(ρ))
    catch e # the search is not trusted: whatever fails in Float64 is left to the precision of the input
        e isa InterruptException && rethrow()
        return none
    end
end

_float64_type(::Type{T}) where {T<:Real} = Float64
_float64_type(::Type{<:Interval}) = Interval{Float64}
_float64_type(::Type{Complex{T}}) where {T} = Complex{_float64_type(T)}

# enclosure in Float64
_float64(x::Real) = Float64(x)
_float64(x::Interval) = interval(Float64(inf(x), RoundDown), Float64(sup(x), RoundUp))
_float64(x::Complex) = complex(_float64(real(x)), _float64(imag(x)))
_float64(a::Sequence) = Sequence(space(a), map(_float64, coefficients(a)))

# the magnitude neither overflows nor underflows
function _fits_float64(x)
    m = _mag(x)
    return iszero(m) || floatmin(Float64) ≤ m ≤ floatmax(Float64)
end

#= The search of the radii. The input error does not enter: to the first order, its bound does not depend on
   the radii. The first radii minimize the bound, on the half-line from ν towards the decay rate of the
   coefficients of f ∘ a. The largest radius of a direction is traded against the ones of the others, and no
   radii suit every index: past one dimension, each direction adds the radii of a half-line tilted towards
   it, whose estimate bounds the indices it suits. No radii are returned if f is analytic within none =#
function _search_radii(nl::Nonlinearity, c, d, a, ν, ρ)
    T = eltype(a)
    function total(args...)
        finite_err, tail_err, _, _, noise = _grid_error(nl.f, args...)
        s = _mag(finite_err + tail_err + noise) # the noise widens the coefficients
        return isfinite(s) ? s : Inf
    end

    # the radius is searched with the bound on midpoints, which reads the magnitudes of c to trim the same noise as
    # the bound
    a_mid, c_mag, d_mag, ν_mag = mid.(a), Sequence(space(c), _mag.(coefficients(c))), Sequence(space(d), _mag.(coefficients(d))), _mag.(ν)
    analytic = _analyticity_test(nl, a_mid, _mag(ρ))
    # the interval check is slow when it fails: it only runs once the floating-point check `analytic` has passed
    verified(μ) = _isentire(nl) || (analytic(μ) && _check_branch_cut_poles(nl, a, _maybe_interval.(T, μ), ρ))
    function search(ν̂)
        μ = _best_rate(μ -> total(a_mid, c_mag, d_mag, ν_mag, μ), analytic, ν_mag, ν̂)
        return μ === nothing ? nothing : _refine_radius(μ -> total(a, c, d, ν, _maybe_interval.(T, μ)), verified, ν_mag, μ)
    end

    ν̂ = _proposed_radius(c, ν_mag)
    ν̄ = search(ν̂)
    ν̄ === nothing && return typeof(ν_mag)[]
    radii = [ν̄]
    for i ∈ 1:ifelse(length(ν̂) == 1, 0, length(ν̂)) # in one dimension, the half-line is the only one
        μ = search(_tilted(ν_mag, ν̂, i))
        μ === nothing || push!(radii, μ)
    end
    return radii
end

# the proposal ν̂ with the direction i taken twice as far from ν, and the others half as far
_tilted(ν::NTuple{N}, ν̂::NTuple{N}, i) where {N} = ntuple(j -> ν[j] * (ν̂[j] / ν[j]) ^ ifelse(j == i, 2.0, 0.5), Val(N))

# golden section of the bound on the half-line from ν through ν̄, t ∈ [1/2, 3/2], below the largest verified t
function _refine_radius(bound, verified, ν, ν̄)
    μ(t) = _interpolate(ν, ν̄, t)
    t_up = verified(μ(1.5)) ? 1.5 : verified(μ(1.0)) ? 1.0 : _largest_passing(t -> verified(μ(t)), 1.0, 8)
    t_up === nothing && return nothing
    b(t) = bound(μ(t))
    t₀ = min(1.0, t_up)
    return μ(_golden_section(b, min(0.5, t_up / 2), t_up, t₀, b(t₀), 0.03))
end

# analyticity only fails as μ grows: radii below a verified one, or above a refuted one, need no check
function _analyticity_test(nl::Nonlinearity, a::Sequence, ρ)
    _isentire(nl) && return _ -> true
    verified, refuted = Tuple[], Tuple[]
    return function (μ)
        any(v -> all(μ .≤ v), verified) && return true
        any(v -> all(μ .≥ v), refuted) && return false
        isanalytic = _check_branch_cut_poles(nl, a, _maybe_interval.(eltype(a), μ), ρ)
        push!(isanalytic ? verified : refuted, μ)
        return isanalytic
    end
end

# proposal for ν̄: the decay rate fitted on the coefficients of f ∘ a. A direction where the fit reads no decay
# above ν, as when the coefficients past the first are all zero, is given the rate at which it reaches the
# rounding level at its order
function _proposed_radius(c::Sequence, ν::Tuple)
    w, = _fit_decay(GeometricWeight, space(c), coefficients(c))
    return map(w, ν, Tuple(order(space(c)))) do wᵢ, νᵢ, Nᵢ
        rate(wᵢ) > νᵢ ? oftype(νᵢ, rate(wᵢ)) : νᵢ * exp(-log(eps(Float64)) / (Nᵢ + 1))
    end
end
