# auxiliary radii ν̄ of the Cauchy estimates

#= The first radii minimize the bound, on the half-line from ν towards the decay rate of the coefficients of
   f ∘ a. The largest radius of a direction is traded against the ones of the others, and no radii suit every
   index: past one dimension, each direction adds the radii of a half-line tilted towards it, whose estimate
   bounds the indices it suits =#
function _optimize_decay(nl::Nonlinearity, c, d, a, ν, ε, ρ)
    T = eltype(a)
    function total(args...)
        finite_err, tail_err, pert, _, _, noise = _grid_error(nl.f, args...)
        s = _mag(finite_err + tail_err + pert + noise) # the noise widens the coefficients
        return isfinite(s) ? s : Inf
    end

    # the radius is searched with the bound on midpoints, which reads the magnitudes of c to trim the same noise as
    # the bound
    a_mid, c_mag, d_mag, ν_mag = mid.(a), Sequence(space(c), _mag.(coefficients(c))), Sequence(space(d), _mag.(coefficients(d))), _mag.(ν)
    analytic = _analyticity_test(nl, a_mid, _mag(ρ))
    # the rigorous check is slow when it fails: it only runs once the floating-point check `analytic` has passed
    verified(μ) = _isentire(nl) || (analytic(μ) && _check_branch_cut_poles(nl, a, _maybe_interval.(T, μ), ρ))
    function search(ε, ν̂)
        μ = _best_rate(μ -> total(a_mid, c_mag, d_mag, ν_mag, _mag(ε), _mag(ρ), μ, 4), analytic, ν_mag, ν̂)
        return μ === nothing ? nothing : _refine_radius(μ -> total(a, c, d, ν, ε, ρ, _maybe_interval.(T, μ)), verified, ν_mag, μ)
    end

    ν̂ = _proposed_radius(c, ν_mag)
    ν̄ = search(ε, ν̂)
    ν̄ === nothing && return throw(AnalyticityError("no auxiliary radius ν̄ > ν = $(ν_mag) keeps `f` analytic within $(ρ) of the contour: analyticity violated"))
    radii = [ν̄]
    for i ∈ 1:ifelse(length(ν̂) == 1, 0, length(ν̂)) # in one dimension, the half-line is the only one
        μ = search(zero(ε), _tilted(ν_mag, ν̂, i)) # the input error is bounded with the first radii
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
