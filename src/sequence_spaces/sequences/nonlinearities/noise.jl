# a computed coefficient is noise below a floor, the rounding level, or above a ceiling, a bound on the
# true coefficient

abstract type NoiseBound end
abstract type NoiseCeiling <: NoiseBound end

# 64 ulps of the largest coefficient
struct NoiseFloor <: NoiseBound end

# Cauchy's estimate |cₖ| ≤ C / ∏ μᵢ^|kᵢ|
struct CauchyCeiling{T,M<:Tuple} <: NoiseCeiling
    C :: T
    μ :: M
end

# |cₖ| ≤ bound / wₖ, for a norm at most `bound` in X
struct BanachCeiling{T,S<:BanachSpace} <: NoiseCeiling
    bound :: T
    X     :: S
end

# ‖a b‖ ≤ ‖a‖ ‖b‖ in the space fitted to the factors
function BanachCeiling(a::Sequence, b::Sequence)
    X = _fitted_banachspace(a, b, weight(a), weight(b))
    return BanachCeiling(norm(a, X) * norm(b, X), X)
end
_fitted_banachspace(::Sequence, ::Sequence, w_a::T, w_b::T) where {T} = Ell1(w_a) ∪ Ell1(w_b)
# the factors are not fitted in the same class of weights, both in the algebraic one of the slower decay
_fitted_banachspace(a::Sequence, b::Sequence, _, _) = Ell1(algebraicweight(a)) ∪ Ell1(algebraicweight(b))

function BanachCeiling(a::Sequence, n::Integer)
    X = Ell1(weight(a))
    return BanachCeiling(norm(a, X) ^ n, X)
end

_magnitude(c::Sequence) = maximum(x -> abs(mid(x)), coefficients(c))
_noise_floor(c::Sequence) = 64 * eps(_magnitude(c))

# ceiling of the constant coefficient
_scale(e::CauchyCeiling) = e.C
_scale(e::BanachCeiling) = e.bound

_ceiling(e::CauchyCeiling, ::SequenceSpace, k) = e.C / prod(e.μ .^ abs.(k))
_ceiling(e::BanachCeiling, s::SequenceSpace, k) = _coefficient_bound(e.X, e.bound, _getindex(weight(e.X), s, k))

# noise above a ceiling is clamped to it in a `Sequence`; in an `InfiniteSequence` it is replaced by the box
# of its ceiling, the weighted ceiling having the decay ρ
struct ClampCoefficients end
struct EncloseNoise{R<:Tuple}
    ρ :: R
end

# the smallest order keeping every coefficient above the floor
function _noise_trim(c::Sequence, ::NoiseFloor)
    floor = _noise_floor(c)
    N = Tuple(order(space(c)))
    M = ntuple(i -> maximum(k -> ifelse(abs(mid(c[k])) > floor, abs(Tuple(k)[i]), 0), indices(space(c))), length(N))
    return M == N ? c : project(c, oforder(space(c), M))
end

# Banach rounding: a coefficient whose ceiling is below one ulp of the scale becomes [-ceiling, ceiling]
function _noise_trim!(c::Sequence, e::NoiseCeiling, ::ClampCoefficients)
    s = space(c)
    scale = float(sup(_scale(e)))
    isfinite(scale) || return c
    level = eps(typeof(scale)) * scale
    @inbounds for k ∈ indices(s)
        μₖ = _ceiling(e, s, k)
        if sup(μₖ) ≤ level
            c[k] = _envelope_box(eltype(c), μₖ)
        end
    end
    return c
end

# the order of the smallest box |kᵢ| ≤ Nᵢ keeping every coefficient below its ceiling, and the sum over the
# noise of this box of wₖ ∏ ρᵢ^|kᵢ|, with wₖ the weight of the index k without decay. The box is not chosen
# to leave out the noise: past one dimension, the noise is not the complement of a box
function _noise_trim(c::Sequence, e::NoiseCeiling, enclose::EncloseNoise)
    s = space(c)
    D = length(enclose.ρ)
    N = ntuple(_ -> -1, Val(D))
    noise = NTuple{D,Int}[]
    for k ∈ indices(s)
        if _isnoise(c[k], _ceiling(e, s, k))
            push!(noise, Tuple(k))
        else
            N = max.(N, abs.(Tuple(k)))
        end
    end
    charge = zero(_index_weight(s, N) * prod(enclose.ρ))
    for k ∈ noise
        all(abs.(k) .≤ N) && (charge += _index_weight(s, k) * prod(enclose.ρ .^ exact.(abs.(k))))
    end
    return N, charge
end

_isnoise(x, ceiling) = _mag(x) > _mag(ceiling)

# the true coefficient lies within its ceiling
function _enclose_noise!(c::Sequence, e::NoiseCeiling)
    s = space(c)
    @inbounds for k ∈ indices(s)
        μₖ = _ceiling(e, s, k)
        _isnoise(c[k], μₖ) && (c[k] = _envelope_box(eltype(c), μₖ))
    end
    return c
end

# weight of the index k in the ℓ¹ norm without decay
_index_weight(s::BaseSpace, k::Tuple{Int}) = _getindex(IdentityWeight(), s, k[1])
_index_weight(s::TensorSpace{<:NTuple{N,BaseSpace}}, k::NTuple{N,Int}) where {N} = mapreduce((sᵢ, kᵢ) -> _getindex(IdentityWeight(), sᵢ, kᵢ), *, spaces(s), k)
