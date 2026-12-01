# checking branch cuts and poles

# `image_radius` is how far around the image of `a` the exclusion sets must be
function _check_branch_cut_poles(nl::Nonlinearity, a::Sequence, ν::Tuple, image_radius)
    _isentire(nl) && return true
    s = space(a)
    # the smallest box is at most 1 / max(maximum(fft_size(s)), 64) of the range in each direction
    depth = ceil(Int, log2(max(maximum(fft_size(s)), 64)))
    return _sweep(nl, a, _radii_box(s, ν), image_radius, _oversampled_fft_size(s), depth)
end

# the box of the radii is checked as a whole, and bisected only where the check fails
function _sweep(nl::Nonlinearity, a::Sequence, r::Tuple, image_radius, sz, depth)
    _check_box(nl, a, r, image_radius, sz) && return true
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

# the image of the radii `r`, within `image_radius`, is clear of the branch cut and of the poles; interval
# radii enclose the image over the box
function _check_box(nl::Nonlinearity, a::Sequence, r::Tuple, image_radius, sz)
    return all(_radius_grid(a, r, sz)) do x
        x isa Complex{<:Interval} || isfinite(x) || return false # a floating-point value that overflowed
        y = interval(x, image_radius; format = :midpoint)
        return isdisjoint_interval(y, nl.branch_cut) & all(p -> isdisjoint_interval(y, p), nl.poles)
    end
end

function _check_box(nl::Nonlinearity, a::Sequence, r::Tuple{Tuple,Vararg{Tuple}}, image_radius, sz)
    # in floating point only r₂ is evaluated: the image radius grows by the drift of the image over the box [r₁, r₂]
    r₁ = map(first, r)
    r₂ = map(last, r)
    return _check_box(nl, a, r₂, image_radius + _box_margin(a, r₁, r₂), sz)
end

function _box_margin(a::Sequence, r₁::Tuple, r₂::Tuple)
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

#-

_isentire(nl::Nonlinearity) = isempty_interval(nl.branch_cut) & isempty(nl.poles)

#-

_radii_box(s::BaseSpace, ν::Tuple{Any}) = (_direction_range(s, ν[1]),)
_radii_box(s::TensorSpace{<:NTuple{N,BaseSpace}}, ν::NTuple{N,Any}) where {N} =
    map(_direction_range, spaces(s), ν)

_direction_range(::Taylor,    ν::Interval) = interval(0, sup(ν))
_direction_range(::Fourier,   ν::Interval) = hull(inv(ν), ν)
_direction_range(::Chebyshev, ν::Interval) = interval(1, sup(ν))

_direction_range(::Taylor,    ν) = (zero(float(ν)), float(ν))
_direction_range(::Fourier,   ν) = (inv(float(ν)), float(ν))
_direction_range(::Chebyshev, ν) = (one(float(ν)), float(ν))
