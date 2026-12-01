# checking branch cuts and poles

# `image_radius` is how far around the image of `a` the exclusion sets must be
function _check_branch_cut_poles(nl::Nonlinearity, a::Sequence, ν::Tuple, image_radius)
    _isentire(nl) && return true
    s = space(a)
    _validate_rate(s, ν)
    return _sweep(nl, a, _radii_sweeps(s, ν), image_radius, _sweep_fft_size(s, ν), _sweep_depth(s, ν))
end

# the box of the radii is checked as a whole, and bisected only where the check fails
function _sweep(nl::Nonlinearity, a::Sequence, r::Tuple, image_radius, sz, depth)
    _sweep_segment(nl, a, r, image_radius, sz) && return true
    halves = map(_halves, r)
    (depth == 0 || all(h -> length(h) == 1, halves)) && return false
    return all(h -> _sweep(nl, a, h, image_radius, sz, depth - 1), Iterators.product(halves...))
end

# the outer half first: this is where the check is the most likely to fail
_halves(r::Interval) = filter(!isempty_interval, reverse(bisect(r)))
function _halves((r₁, r₂)::Tuple)
    r₁ == r₂ && return ((r₁, r₂),)
    m = (r₁ + r₂) / 2
    return ((m, r₂), (r₁, m))
end

_sweep_segment(nl::Nonlinearity, a::Sequence, r::Tuple{Interval,Vararg{Interval}}, image_radius, sz) =
    __check_branch_cut_poles(nl, a, r, image_radius, sz)

function _sweep_segment(nl::Nonlinearity, a::Sequence, r::Tuple{Tuple,Vararg{Tuple}}, image_radius, sz)
    # in floating point only r₂ is evaluated: the image radius grows by the drift of the image over [r₁, r₂]
    r₁ = map(first, r)
    r₂ = map(last, r)
    return __check_branch_cut_poles(nl, a, r₂, image_radius + _segment_margin(a, r₁, r₂), sz)
end

function _segment_margin(a::Sequence, r₁::Tuple, r₂::Tuple)
    # |a(ρ, θ) − a(ρ′, θ)| ≤ Σₖ |aₖ| (max − min of ∏ᵢ ρᵢ^kᵢ over [r₁, r₂])
    radial = zero(real(float(eltype(a))))
    for k ∈ indices(space(a))
        c = abs(a[k])
        iszero(c) && continue
        p₁ = r₁ .^ k
        p₂ = r₂ .^ k
        radial += c * (prod(max.(p₁, p₂)) - prod(min.(p₁, p₂)))
    end
    return radial
end

function __check_branch_cut_poles(nl::Nonlinearity, a::Sequence, r::Tuple, image_radius, sz)
    return all(_radius_grid(a, r, sz)) do x
        _isfinite_grid_value(x) || return false
        y = interval(x, image_radius; format = :midpoint)
        return isdisjoint_interval(y, nl.branch_cut) & all(p -> isdisjoint_interval(y, p), nl.poles)
    end
end
_isfinite_grid_value(::Union{Interval,Complex{<:Interval}}) = true
_isfinite_grid_value(x) = isfinite(x)

#-

_isentire(nl::Nonlinearity) = isempty_interval(nl.branch_cut) & isempty(nl.poles)

# ν = 1 is admissible: the input need not be analytic. The Cauchy estimate is applied on contours of
# radii ν̄ > ν to f ∘ ā, where ā has finitely many coefficients, and the input error is propagated in
# the Banach algebra ℓ¹_ν, which only uses |h| ≤ ‖h‖ on the contour of radius ν
_validate_rate(::Taylor,    ν::Real) = inf(ν) ≥ 1 || throw(ArgumentError("Taylor analyticity check requires ν ≥ 1; got ν = $ν"))
_validate_rate(::Fourier,   ν::Real) = inf(ν) ≥ 1 || throw(ArgumentError("Fourier analyticity check requires ν ≥ 1; got ν = $ν"))
_validate_rate(::Chebyshev, ν::Real) = inf(ν) ≥ 1 || throw(ArgumentError("Chebyshev analyticity check requires ν ≥ 1; got ν = $ν"))
_validate_rate(s::BaseSpace, ν::Tuple{Any}) = _validate_rate(s, ν[1])
_validate_rate(s::TensorSpace, ν::Tuple) = foreach(_validate_rate, spaces(s), ν)

#-

# number of bisections: at most max(maximum(fft_size(s)), 64) segments per direction with intervals, and
# at most 64 segments in floating point
_sweep_depth(s::SequenceSpace, ::Tuple{Vararg{Interval}}) =
    ceil(Int, log2(max(maximum(fft_size(s)), 64)))
_sweep_depth(::SequenceSpace, ::NTuple{N,Any}) where {N} =
    fld(6, N)

_sweep_fft_size(s::SequenceSpace, ::Tuple{Vararg{Interval}}) =
    _oversampled_fft_size(s)
_sweep_fft_size(s::SequenceSpace, ::NTuple{N,Any}) where {N} =
    2^cld(3, N) .* _oversampled_fft_size(s)


_radii_sweeps(s::BaseSpace, ν::Tuple{Any}) = (_direction_sweep(s, ν[1]),)
_radii_sweeps(s::TensorSpace{<:NTuple{N,BaseSpace}}, ν::NTuple{N,Any}) where {N} =
    map(_direction_sweep, spaces(s), ν)

_direction_sweep(::Taylor,    ν::Interval) = interval(0, sup(ν))
_direction_sweep(::Fourier,   ν::Interval) = hull(inv(ν), ν)
_direction_sweep(::Chebyshev, ν::Interval) = interval(1, sup(ν))

_direction_sweep(::Taylor,    ν) = (zero(float(ν)), float(ν))
_direction_sweep(::Fourier,   ν) = (inv(float(ν)), float(ν))
_direction_sweep(::Chebyshev, ν) = (one(float(ν)), float(ν))
