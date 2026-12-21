# what is known of the coefficients of a sequence, and what becomes of a computed coefficient knowing it: every
# function reads `_verb(c, knowledge)`. A `NoiseLevel` says where the computed coefficients stop being known, and proves nothing;
# an `Envelope` is a bound on each true coefficient





# noise level

# 64 ulps of the largest coefficient: the error on every coefficient computed by an FFT. Coefficients computed
# otherwise may be known far below it
_rounding_floor(A::AbstractVector) = 64 * eps(_magnitude(A))

_magnitude(A::AbstractVector) = maximum(x -> abs(mid(x)), A; init = zero(real(float(eltype(mid.(A))))))

# in each direction, the last index before the noise, for coefficients known down to `level`. The level is
# given: it is not read on the coefficients
struct NoiseLevel{N,T<:AbstractFloat}
    index :: NTuple{N,Int}
    level :: T
end

function NoiseLevel(c::Sequence, level::AbstractFloat)
    A = coefficients(c)
    tol = _relative_level(A, level)
    return NoiseLevel(map(yᵢ -> _before_plateau(exp.(yᵢ), tol) - 1, _log_marginals(space(c), A)), level)
end

# the level relative to the largest coefficient
function _relative_level(A::AbstractVector, level::AbstractFloat)
    scale = _magnitude(A)
    return iszero(scale) ? 1.0 : Float64(level / scale)
end

# number of leading values of b ≥ 0 before the noise, for a level `tol` relative to the largest one. The values
# are replaced by their envelope, the largest value from each index on, which does not increase. Whatever
# lies under the level is noise, and so is a plateau of the envelope above it
function _before_plateau(b::Vector{Float64}, tol::Float64)
    envelope = reverse!(accumulate(max, Iterators.reverse(b)))
    (iszero(envelope[1]) | (tol ≥ 1)) && return 1
    envelope ./= envelope[1]
    return min(max(count(>(tol), envelope), 1), _standard_chop(envelope, tol))
end

#= Plateau of an envelope starting at 1: J. L. Aurentz and
   L. N. Trefethen, Chopping a Chebyshev series, ACM Trans. Math. Software 43 (2017). A plateau starts at the
   first index j where the envelope drops by less than the factor r between j and j₂ ≈ 1.25 j + 5; r goes from
   0 for an envelope at tol, where no flatness is asked, to 1 for one at tol^(2/3), where the plateau must be
   flat, and none is found above. The cut is then placed where the envelope, tilted to favor the left, is the
   smallest.=#
function _standard_chop(envelope::Vector{Float64}, tol::Float64)
    n = length(envelope)
    n < 17 && return n
    plateau, j₂ = 0, 0
    for j ∈ 2:n
        j₂ = round(Int, 1.25j + 5)
        j₂ > n && return n
        r = 3 * (1 - log(envelope[j]) / log(tol))
        if iszero(envelope[j]) || envelope[j₂] / envelope[j] > r
            plateau = j - 1
            break
        end
    end
    iszero(plateau) && return n
    iszero(envelope[plateau]) && return plateau
    j₃ = count(≥(tol^(7 / 6)), envelope)
    last_value = envelope[j₂]
    if j₃ < j₂
        j₂ = j₃ + 1
        last_value = tol^(7 / 6)
    end
    best, cut = Inf, 1
    for j ∈ 1:j₂
        tilted = log10(j == j₂ ? last_value : envelope[j]) - (j - 1) / (j₂ - 1) * log10(tol) / 3
        tilted < best && ((best, cut) = (tilted, j))
    end
    return max(cut - 1, 1)
end

# the coefficients before the noise
function _trim(c::Sequence, noise::NoiseLevel)
    s = space(c)
    N = _invariant_order(s, noise.index)
    return N == Tuple(order(s)) ? c : project(c, oforder(s, N))
end





# envelopes

# bound μₖ on the true coefficient at each index k, given by `_envelope(e, s, k)`
abstract type Envelope end

# Cauchy's estimate |cₖ| ≤ C / ∏ μᵢ^|kᵢ|
struct CauchyEnvelope{T,M<:Tuple} <: Envelope
    C :: T
    μ :: M
end

_envelope(e::CauchyEnvelope, ::SequenceSpace, k) = e.C / prod(e.μ .^ exact.(abs.(k)))

# several envelopes of the same coefficients: the smallest at each index
struct JointEnvelope{E<:Envelope} <: Envelope
    envelopes :: Vector{E}
end

_envelope(e::JointEnvelope, s::SequenceSpace, k) = minimum(eₘ -> _envelope(eₘ, s, k), e.envelopes)

# |cₖ| ≤ bound / wₖ, for a norm at most `bound` in X
struct NormEnvelope{T,S<:BanachSpace} <: Envelope
    bound :: T
    X     :: S
end

_envelope(e::NormEnvelope, s::SequenceSpace, k) = _coefficient_bound(e.X, e.bound, _getindex(weight(e.X), s, k))

# cₖ = 0 outside the indices lo ≤ k ≤ hi of each direction, and nothing is known within
struct SupportEnvelope{N} <: Envelope
    lo :: NTuple{N,Int}
    hi :: NTuple{N,Int}
end

_envelope(e::SupportEnvelope, ::SequenceSpace, k) = ifelse(all(e.lo .≤ Tuple(k) .≤ e.hi), Inf, 0.0)





# a computed coefficient, knowing the envelope of the true one

# a coefficient exceeding the envelope of the true one is noise
_isnoise(x, μ) = _mag(x) > _mag(μ)

# the computed coefficient need not enclose the true one: noise is replaced by the envelope
function _enclose!(c::Sequence, e::Envelope)
    s = space(c)
    @inbounds for k ∈ indices(s)
        μₖ = _envelope(e, s, k)
        _isnoise(c[k], μₖ) && (c[k] = _envelope_box(eltype(c), μₖ))
    end
    return c
end

# the computed coefficient encloses the true one: noise is replaced by its intersection with the envelope. In
# floating point, so is a coefficient which the arithmetic does not resolve
function _intersect!(c::Sequence, e::Envelope)
    s = space(c)
    resolution = _resolution(eltype(c), e)
    @inbounds for k ∈ indices(s)
        μₖ = _envelope(e, s, k)
        (_isnoise(c[k], μₖ) || _mag(μₖ) ≤ resolution) && (c[k] = _intersect(c[k], μₖ))
    end
    return c
end

# one ulp of the envelope of the largest coefficient: a floating point coefficient whose envelope is below is
# not resolved. An interval is its own account of what is resolved
_resolution(::Type{<:RealOrComplexI}, ::Envelope) = -Inf
_resolution(::Type, e::Envelope) = (scale = float(_mag(_scale(e))); isfinite(scale) ? eps(scale) : -Inf)

_scale(e::CauchyEnvelope) = e.C
_scale(e::JointEnvelope) = minimum(_scale, e.envelopes)
_scale(e::NormEnvelope) = e.bound
_scale(::SupportEnvelope) = Inf

# the support, by whole slices
function _intersect!(c::Sequence, e::SupportEnvelope)
    C = _no_alloc_reshape(c)
    for (D, sᵢ) ∈ enumerate(_directions(space(c)))
        _zero_outside!(C, sᵢ, e.lo[D], e.hi[D], Val(D))
    end
    return c
end
function _intersect!(c::Sequence{<:SymmetricSpace}, e::SupportEnvelope)
    for k ∈ indices(space(c))
        all(e.lo .≤ Tuple(k) .≤ e.hi) || (c[k] = zero(eltype(c)))
    end
    return c
end

function _intersect(x::Interval, μ)
    box = _envelope_box(typeof(x), μ)
    y = intersect_interval(bareinterval(x), bareinterval(box))
    isempty_interval(y) && return box # x is no enclosure, as without directed rounding: the envelope alone
    return IntervalArithmetic._unsafe_interval(y, min(decoration(x), decoration(box)), isguaranteed(x) & isguaranteed(box))
end
_intersect(x::Complex{<:Interval}, μ) = complex(_intersect(real(x), μ), _intersect(imag(x), μ))
# in floating point
_intersect(x, μ) = zero(x)





# polishing

"""
    polish!(a::Sequence, level::AbstractFloat = 64 ulps of the largest coefficient)

Zero every coefficient of `a` in its noise, for coefficients known down to `level`: in each direction, those
under the level, and those of a plateau above it. The default level is the one of coefficients computed by
an FFT.

This is a numerical hygiene tool and nothing rigorous is known about the discarded modes.
"""
polish!(a::Sequence) = polish!(a, _rounding_floor(coefficients(a)))

polish!(a::Sequence{ScalarSpace}, ::AbstractFloat) = a

function polish!(a::Sequence{<:Union{BaseSpace,TensorSpace}}, level::AbstractFloat)
    noise = NoiseLevel(a, level)
    return _intersect!(a, SupportEnvelope(.-noise.index, noise.index))
end

function polish!(a::Sequence{<:CartesianSpace}, level::AbstractFloat)
    for i ∈ 1:nspaces(space(a))
        polish!(component(a, i), level)
    end
    return a
end
