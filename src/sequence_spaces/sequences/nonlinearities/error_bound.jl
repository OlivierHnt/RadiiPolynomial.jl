# error of the grid evaluation of f ∘ a, by Cauchy's estimates on the polyannuli of radii μ

#= finite error, tail error, the order of the coefficients kept, their envelope, and the norm of the envelopes
   of the noise among them.

   c holds the coefficients which may be kept, and d all the ones computed by the grid, c among them. The
   tail is made of the coefficients of d which are not kept, and of the ones past d, which were not
   computed and are bounded by Cauchy's estimate.

   μ is one tuple of radii, or several: each gives an estimate, and each index is bounded by the smallest =#
function _grid_error(f, a, c, d, ν, μ)
    envelope = _cauchy_envelope(f, a, μ)
    N_v = _kept_order(c, envelope)
    noise = _charge(c, envelope, N_v, ν)
    kept, discarded = _computed_error(d, envelope, _coef_fft_size(space(c), space(a)), ν, N_v)
    tail = discarded + _tail(space(d), envelope, ν)
    return kept, tail, N_v, envelope, noise
end

_cauchy_envelope(f, a, μ::Tuple) = CauchyEnvelope(maximum(μᵢ -> _contour(f, a, μᵢ), _polyannulus_corners(space(a), μ)), μ)
_cauchy_envelope(f, a, μ::AbstractVector) = JointEnvelope(map(μₘ -> _cauchy_envelope(f, a, μₘ), μ))

#= Error on the coefficients computed by the grid, all held by d, in the norm of weight ∏ νᵢ^|kᵢ|: on the
   ones kept, in the box |kᵢ| ≤ Nᵢ, and on the others, which are discarded.

   A coefficient kept is within its alias of the true one. A coefficient discarded leaves the true one,
   which is within its alias of the computed one and within Cauchy's estimate: the smallest of the two =#
function _computed_error(d::Sequence, e::Envelope, N_fft::NTuple{N,Int}, ν::NTuple{N}, N_v::NTuple{N,Int}) where {N}
    s = space(d)
    estimates = _estimates(e, s, N_fft)
    weights = map((νᵢ, Kᵢ) -> map(κ -> νᵢ ^ exact(κ), 0:Kᵢ), ν, Tuple(order(s)))
    kept = discarded = zero(_scale(e) * prod(ν))
    for k ∈ indices(s)
        κ = abs.(Tuple(k))
        alias, cauchy = estimates(κ)
        weight = _unit_weight(s, κ) * prod(map((wᵢ, κᵢ) -> wᵢ[κᵢ+1], weights, κ))
        if all(κ .≤ N_v)
            kept += weight * alias
        else
            discarded += weight * min(abs(d[k]) + alias, cauchy)
        end
    end
    return kept, discarded
end

#= the alias and Cauchy's estimate at the indices ±k of the space s, as a function of |k|.

   The grid of N_fft points of a direction folds the index k + j N_fft onto k, for every j ≠ 0. With Cauchy's
   estimate C μ^-|k|, the indices above weigh μ^-|k + j N_fft| = μ^-k μ^-j N_fft for j ≥ 1, and the ones
   below μ^-|k - j N_fft| = μ^k μ^-j N_fft: summed over j, the alias at the index k is

       C (μ^-k + μ^k) / (μ^N_fft - 1)

   In a Taylor direction there is no index below 0: nothing is folded from below. This holds as f ∘ a is
   analytic on the whole disc of radius μ, which the analyticity check covers (see `_direction_range`) =#
function _estimates(e::CauchyEnvelope, s::SequenceSpace, N_fft::Tuple)
    # in each direction and for each |k|: the decay μ^-|k|, and the alias over C
    table = map(_directions(s), e.μ, N_fft, Tuple(order(s))) do sᵢ, μᵢ, Nᵢ, Kᵢ
        map(0:Kᵢ) do κ
            decay = μᵢ ^ exact(-κ)
            (decay, _folds(sᵢ, μᵢ, κ, decay) / (μᵢ ^ exact(Nᵢ) - exact(1)))
        end
    end
    return function (κ)
        entry = map((tᵢ, κᵢ) -> tᵢ[κᵢ+1], table, κ)
        decay = map(first, entry)
        return e.C * _prod_with_one_of(decay, map(last, entry)), e.C * prod(decay)
    end
end

# each one is an estimate: the smallest
function _estimates(e::JointEnvelope, s::SequenceSpace, N_fft::Tuple)
    estimates = map(eₘ -> _estimates(eₘ, s, N_fft), e.envelopes)
    return κ -> mapreduce(estimate -> estimate(κ), (x, y) -> min.(x, y), estimates)
end

# μ^-|k + j N_fft| summed over j ≠ 0, times μ^N_fft - 1: from above and from below; from above only in a
# Taylor direction
_folds(::Taylor, μ, κ, decay) = decay
_folds(::Fourier, μ, κ, decay) = decay + μ ^ exact(κ)
_folds(::Chebyshev, μ, κ, decay) = decay + μ ^ exact(κ)

#= norm of the envelope of the coefficients which are not computed, of indices outside the box |kᵢ| ≤ Nᵢ. The
   outside is made of the regions |kⱼ| ≤ Nⱼ for j < i and |kᵢ| > Nᵢ, one for each direction i: on each,
   several estimates give the smallest of their sums =#
_tail(s::SequenceSpace, e::CauchyEnvelope, ν::Tuple) = e.C * sum(_tails(s, ν ./ e.μ))
_tail(s::SequenceSpace, e::JointEnvelope, ν::Tuple) =
    sum(mapreduce(eₘ -> eₘ.C .* _tails(s, ν ./ eₘ.μ), (x, y) -> min.(x, y), e.envelopes))

# ∏ ρᵢ^|kᵢ| summed over each region
function _tails(s::SequenceSpace, ρ::NTuple{N}) where {N}
    directions, K = _directions(s), Tuple(order(s))
    box, tail = map(_geometric_box, directions, ρ, K), map(_geometric_tail, directions, ρ, K)
    return ntuple(i -> prod(ntuple(j -> j < i ? box[j] : j == i ? tail[j] : box[j] + tail[j], Val(N))), Val(N))
end

# Σ ρ^|k| over |k| ≤ N and over |k| > N; over 0 ≤ k ≤ N and k > N in a Taylor direction
_geometric_box(::Taylor, ρ, N) = (exact(1) - ρ ^ exact(N + 1)) / (exact(1) - ρ)
_geometric_box(::Fourier, ρ, N) = (exact(1) + ρ - exact(2) * ρ ^ exact(N + 1)) / (exact(1) - ρ)
_geometric_box(::Chebyshev, ρ, N) = (exact(1) + ρ - exact(2) * ρ ^ exact(N + 1)) / (exact(1) - ρ)
_geometric_tail(::Taylor, ρ, N) = ρ ^ exact(N + 1) / (exact(1) - ρ)
_geometric_tail(::Fourier, ρ, N) = exact(2) * ρ ^ exact(N + 1) / (exact(1) - ρ)
_geometric_tail(::Chebyshev, ρ, N) = exact(2) * ρ ^ exact(N + 1) / (exact(1) - ρ)

#= the largest space whose coefficients are all computed by the grid of f ∘ a on the space c: in each
   direction, the indices below half the size of its FFT, where an index is told from the one it is folded
   with =#
_grid_space(c::BaseSpace, a::SequenceSpace) = _largest_space(c, _coef_fft_size(c, a)[1])
_grid_space(c::TensorSpace, a::SequenceSpace) = TensorSpace(map(_largest_space, spaces(c), _coef_fft_size(c, a)))

_largest_space(::Taylor, N_fft::Int) = Taylor(N_fft - 1) # no index below 0: none is folded with another
_largest_space(c::Fourier, N_fft::Int) = Fourier(max(order(c), (N_fft - 1) ÷ 2), frequency(c))
_largest_space(c::Chebyshev, N_fft::Int) = Chebyshev(max(order(c), N_fft ÷ 2 - 1))

# order of the smallest box |kᵢ| ≤ Nᵢ holding every coefficient which is not noise, -1 in each direction if
# there is none. Past one dimension the noise is not the complement of a box: some is kept
function _kept_order(c::Sequence, e::Envelope)
    s = space(c)
    N = map(_ -> -1, _directions(s))
    for k ∈ indices(s)
        _isnoise(c[k], _envelope(e, s, k)) || (N = max.(N, abs.(Tuple(k))))
    end
    return N
end

# norm, with the weight ∏ νᵢ^|kᵢ|, of the envelopes of the noise within the box of order N
function _charge(c::Sequence, e::Envelope, N::Tuple, ν::Tuple)
    s = space(c)
    charge = zero(_scale(e) * prod(ν))
    for k ∈ indices(s)
        κ = abs.(Tuple(k))
        μₖ = _envelope(e, s, k)
        all(κ .≤ N) && _isnoise(c[k], μₖ) && (charge += _unit_weight(s, κ) * prod(ν .^ exact.(κ)) * μₖ)
    end
    return charge
end

_unit_weight(s::SequenceSpace, k::Tuple) = mapreduce((sᵢ, kᵢ) -> _getindex(IdentityWeight(), sᵢ, kᵢ), *, _directions(s), k)

# ∏ᵢ (xᵢ + yᵢ) - ∏ᵢ xᵢ without the cancellation
function _prod_with_one_of(x::NTuple{N}, y::NTuple{N}) where {N}
    p = zero(x[1] * y[1])
    p_x = one(x[1])
    @inbounds for i ∈ 1:N
        p = p * (x[i] + y[i]) + p_x * y[i]
        p_x = p_x * x[i]
    end
    return p
end

#= bound on ‖f(a + h) - f(a)‖ for ‖h‖ ≤ ε, in the norm of weight ∏ νᵢ^|kᵢ|, which is a Banach algebra. With M
   the largest norm of f(a + z) over |z| = ρ, the Taylor coefficient of order n of f at a is of norm at most
   M / ρⁿ: to the first order,

       ‖f(a + h) - f(a)‖ ≤ ‖f′(a)‖ ε + M ε² / (ρ (ρ - ε))

   f′(a) is, over r, the Fourier coefficient of index 1 of z ↦ f(a + z) on the circle of radius r = ρ / 16. It
   is computed with m = 8 points, which fold onto it the Taylor coefficients of order 1 + jm: an alias of norm
   at most (M / ρ) (r / ρ)^jm, summed over j ≥ 1.

   s is the space on whose grid f ∘ a is resolved, and μ the radii of the Cauchy estimates of f ∘ a: f′ is
   analytic where f is =#
function _perturbation_bound(f, a::Sequence, s::SequenceSpace, ν, ε, ρ, μ::AbstractVector)
    m = 8
    q = one(ρ) / exact(16)
    M = _perturbation_constant(f, a, ρ, ν, μ)
    alias = M / ρ * q ^ exact(m) / (exact(1) - q ^ exact(m))
    derivative = min(_norm_bound(_circle_derivative(f, ρ * q, m), a, s, ν, μ) + alias, M / ρ) # M / ρ is Cauchy's estimate
    return derivative * ε + M * ε ^ exact(2) / (ρ * (ρ - ε))
end

# w ↦ Σⱼ f(w + r ζʲ) ζ⁻ʲ / (m r), with ζ the m-th root of unity: f′(w) and its alias
function _circle_derivative(f, r, m)
    ζ = map(j -> cispi(one(r) * exact(2j) / exact(m)), 0:m-1)
    return w -> sum(ζⱼ -> f(w + r * ζⱼ) * conj(ζⱼ), ζ) / (exact(m) * r)
end

# bound on the norm of g ∘ a, of weight ∏ νᵢ^|kᵢ|: the coefficients computed by the grid of the space s are all
# counted as discarded, and the others are bounded by Cauchy's estimate
function _norm_bound(g, a::Sequence, s::SequenceSpace, ν, μ)
    d = _grid_coefficients(g, _grid_space(s, space(a)), _image_eltype(g, eltype(a)), a; grid = s)
    envelope = _cauchy_envelope(g, a, μ)
    return _computed_error(d, envelope, _coef_fft_size(s, space(a)), ν, map(_ -> -1, ν))[2] + _tail(space(d), envelope, ν)
end

# the smallest constant met between ν and the first radii of μ, on which f stays analytic: the contour grows with
# the radius, and what carries it to the norm at ν grows as the radius nears ν
function _perturbation_constant(f, a::Sequence, ρ, ν, μ::AbstractVector)
    ν_mag, μ_mag = _mag.(ν), _mag.(first(μ))
    constant(t) = _perturbation_constant(f, a, ρ, ν, _maybe_interval.(eltype(a), _interpolate(ν_mag, μ_mag, t)))
    M(t) = (M_t = _mag(constant(t)); isfinite(M_t) ? M_t : Inf)
    return constant(_golden_section(M, 0.0, 1.0, 1.0, M(1.0), 0.03))
end

# contour constant of f within ρ of the image of a, carried from ν̄ to the norm at ν
function _perturbation_constant(f, a::Sequence, ρ, ν, ν̄::Tuple, circle_points = 2^5)
    sz = _oversampled_fft_size(space(a))
    contour(z, refined) = maximum(μ -> refined ? _contour(f, a + z, μ) : _contour_mean(f, a + z, μ, sz), _polyannulus_corners(space(a), ν̄))
    return _circle_maximum(contour, eltype(a), ρ, circle_points) * prod((ν̄ .+ ν) ./ (ν̄ .- ν))
end

_circle_maximum(g, ::Type, ρ, n) = maximum(map(j -> g(_mag(ρ) * cispi(2j / n), true), 0:n-1)) # `map`: a `maximum` nested in another is not inferred

# intervals: one box around the circle is too wide near a singularity
function _circle_maximum(g, ::Type{<:RealOrComplexI}, ρ, n)
    arcs = [interval(IntervalArithmetic.numtype(ρ), -1, 1)]
    vals = [g(ρ * cispi(arcs[1]), false)]
    settled = [false]
    while length(arcs) < n
        i = argmax(i -> (_upper(vals[i]), diam(arcs[i])), eachindex(arcs)) # the widest of the largest
        settled[i] && break
        θ₁, θ₂ = bisect(arcs[i])
        v₁, v₂ = g(ρ * cispi(θ₁), false), g(ρ * cispi(θ₂), false)
        s = 2 * max(_upper(v₁), _upper(v₂)) > _upper(vals[i]) # halving no longer halves the value
        arcs[i], vals[i], settled[i] = θ₁, v₁, s
        push!(arcs, θ₂); push!(vals, v₂); push!(settled, s)
    end
    # the largest values, with the arcs of a halved
    refined = fill(false, length(arcs))
    while true
        i = argmax(map(_upper, vals))
        refined[i] && return vals[i]
        vals[i], refined[i] = g(ρ * cispi(arcs[i]), true), true
    end
end

_upper(x) = (u = sup(x); isnan(u) ? oftype(u, Inf) : u)

_polyannulus_corners(s::BaseSpace, ν::Tuple{Any}) = Iterators.product(_contour_radii(s, ν[1]))
_polyannulus_corners(s::TensorSpace{<:NTuple{N,BaseSpace}}, ν::NTuple{N,Any}) where {N} =
    Iterators.product(map(_contour_radii, spaces(s), ν)...)

_contour_radii(::Taylor, ν) = (ν,)
_contour_radii(::Fourier, ν) = (ν, inv(ν))
_contour_radii(::Chebyshev, ν) = (ν,)

# mean of |f ∘ a| over the polycircle of radii μ
_contour(f, a, μ::Tuple) = _contour_mean(f, a, μ, _oversampled_fft_size(space(a)))

# with interval radii, every grid encloses the mean. The grid of the input need not resolve f ∘ a, least of
# all near a singularity of f: the arcs are halved, in the direction where a varies the most along them,
# while this halves the enclosure
function _contour(f, a, μ::Tuple{Vararg{Interval}})
    sz = _oversampled_fft_size(space(a))
    C = _contour_mean(f, a, μ, sz)
    drift = _angular_drift(a, μ)
    while 2 * prod(sz) ≤ _MAX_REFINED_GRID
        i = argmax(drift ./ sz)
        sz = Base.setindex(sz, 2 * sz[i], i)
        C_new = _contour_mean(f, a, μ, sz)
        2 * sup(C_new) > sup(C) && return min(C, C_new)
        C = C_new
    end
    return C
end

function _contour_mean(f, a, μ::Tuple, sz)
    A = _radius_grid(a, μ, sz)
    return sum(abs ∘ f, A) / exact(length(A))
end

# values of a on the grid of the polycircle of radii μ; an interval radius encloses a on the arc around
# each node
_radius_grid(a::Sequence, μ::Tuple, N_fft) =
    _to_grid!(zeros(complex(float(promote_type(eltype(a), typeof.(μ)...))), N_fft), a, μ)

_apply_boxes!(C::AbstractArray{T,N₁}, ν::NTuple{N₂}) where {T,N₁,N₂} =
    @inbounds _boxes!(_apply_boxes!(C, Base.tail(ν)), ν[1], Val(N₁-N₂+1))
_apply_boxes!(C::AbstractArray{T,N}, ν::NTuple{1}) where {T,N} =
    @inbounds _boxes!(C, ν[1], Val(N))

# the mode k of direction D is scaled by μᵏ, and by the arc of angles k [-1/N_fft, 1/N_fft] for an interval μ
function _boxes!(C, μ::Interval, ::Val{D}) where {D}
    len = size(C, D)
    val = sup(inv(interval(IntervalArithmetic.numtype(μ), len)))
    δ = interval(-val, val)
    @inbounds for k ∈ 1:len÷2-1
        arc = cispi(exact(k) * δ)
        selectdim(C, D, k+1)     .*= μ ^ exact( k) * arc
        selectdim(C, D, len+1-k) .*= μ ^ exact(-k) * arc
    end
    return C
end

function _boxes!(C, ν, ::Val{D}) where {D}
    len = size(C, D)
    @inbounds for k ∈ 1:len÷2-1
        selectdim(C, D, k+1)     .= _scaled.(selectdim(C, D, k+1),     ν ^ exact( k))
        selectdim(C, D, len+1-k) .= _scaled.(selectdim(C, D, len+1-k), ν ^ exact(-k))
    end
    return C
end
_scaled(x, s) = iszero(x) ? x : x * s # 0 * Inf
