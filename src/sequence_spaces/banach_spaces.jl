"""
    Weight

Abstract type for all weights.
"""
abstract type Weight end

Base.broadcastable(a::Weight) = Ref(a)

Base.:(==)(w₁::Weight, w₂::Weight) = false
Base.min(w₁::NTuple{N,Weight}, w₂::NTuple{N,Weight}) where {N} = map(min, w₁, w₂)
Base.max(w₁::NTuple{N,Weight}, w₂::NTuple{N,Weight}) where {N} = map(max, w₁, w₂)

# whether the space of the weight `w₁` is included in the space of the weight `w₂`
_issubspace(::Weight, ::Weight) = false
_issubspace(w₁::NTuple{N,Weight}, w₂::NTuple{N,Weight}) where {N} = mapreduce(_issubspace, &, w₁, w₂)

Base.getindex(weight::Weight, (s, i)) = _getindex(weight, s, i)

_getindex(weight::NTuple{N,Weight}, s::TensorSpace{<:NTuple{N,BaseSpace}}, α::NTuple{N,Int}) where {N} =
    @inbounds _getindex(weight[1], s[1], α[1]) * _getindex(Base.tail(weight), Base.tail(s), Base.tail(α))
_getindex(weight::Tuple{Weight}, s::TensorSpace{<:Tuple{BaseSpace}}, α::Tuple{Int}) =
    @inbounds _getindex(weight[1], s[1], α[1])

# the coefficients of an orbit share their modulus, so a representative carries the sum of the weight over
# its orbit, i.e. the sum over the group divided by |Stab(k)| (see `_weights` for the norms)
_getindex(weight::Union{Weight,Tuple{Vararg{Weight}}}, s::SymmetricSpace, k) =
    sum(g -> _getindex(weight, desymmetrize(s), g.lattice_aut(k)), elements(symmetry(s))) / exact(_stabilizer_length(symmetry(s), k))

"""
    IdentityWeight <: Weight

Identity weight.
"""
struct IdentityWeight <: Weight end

Base.:(==)(::IdentityWeight, ::IdentityWeight) = true
Base.min(::IdentityWeight, ::IdentityWeight) = IdentityWeight()
Base.min(::IdentityWeight, ::Weight) = IdentityWeight()
Base.min(::Weight, ::IdentityWeight) = IdentityWeight()
Base.max(::IdentityWeight, ::IdentityWeight) = IdentityWeight()
Base.max(::IdentityWeight, w::Weight) = w
Base.max(w::Weight, ::IdentityWeight) = w
_issubspace(::IdentityWeight, ::IdentityWeight) = true
_issubspace(::Weight, ::IdentityWeight) = true
_issubspace(::IdentityWeight, w::Weight) = _is_identity_weight(w)

_getindex(::IdentityWeight, ::BaseSpace, k) = exact(true)
_getindex(::IdentityWeight, ::Chebyshev, k::Int) = exact(ifelse(k == 0, 1, 2))
_getindex(weight::IdentityWeight, s::TensorSpace{<:NTuple{N,BaseSpace}}, α::NTuple{N,Int}) where {N} =
    _getindex(ntuple(_ -> weight, Val(N)), s, α)

IntervalArithmetic.interval(::Type{T}, ::IdentityWeight) where {T<:IntervalArithmetic.NumTypes} = IdentityWeight()
IntervalArithmetic.interval(::IdentityWeight) = IdentityWeight()
# IntervalArithmetic._infer_numtype(::IdentityWeight) = Bool
# IntervalArithmetic._interval_infsup(::Type{T}, ::IdentityWeight, ::IdentityWeight, d::IntervalArithmetic.Decoration) where {T<:IntervalArithmetic.NumTypes} =
#     IdentityWeight()

"""
    GeometricWeight{T<:Real} <: Weight

Geometric weight associated with a given `rate` satisfying `isfinite(rate) & (rate ≥ 1)`.

Field:
- `rate :: T`

See also: [`geometricweight`](@ref), [`IdentityWeight`](@ref),
[`AlgebraicWeight`](@ref), [`algebraicweight`](@ref) and [`BesselWeight`](@ref).

# Examples

```jldoctest
julia> w = GeometricWeight(1.0)
GeometricWeight(1.0)

julia> rate(w)
1.0
```
"""
struct GeometricWeight{T<:Real} <: Weight
    rate :: T
    function GeometricWeight{T}(rate::T) where {T<:Real}
        isfinite(inf(rate)) & (inf(rate) ≥ 1) || return throw(DomainError(rate, "rate must be finite and greater or equal to one"))
        return new{T}(rate)
    end
end

GeometricWeight(rate::T) where {T<:Real} = GeometricWeight{T}(rate)

rate(weight::GeometricWeight) = weight.rate

Base.:(==)(w₁::GeometricWeight, w₂::GeometricWeight) = _safe_isequal(rate(w₁), rate(w₂))
Base.min(w₁::GeometricWeight, w₂::GeometricWeight) = GeometricWeight(min(rate(w₁), rate(w₂)))
Base.max(w₁::GeometricWeight, w₂::GeometricWeight) = GeometricWeight(max(rate(w₁), rate(w₂)))
_issubspace(w₁::GeometricWeight, w₂::GeometricWeight) = rate(w₁) ≥ rate(w₂)

_getindex(weight::GeometricWeight, ::Taylor, i::Int) = rate(weight) ^ exact(i)
_getindex(weight::GeometricWeight, ::Fourier, i::Int) = rate(weight) ^ exact(abs(i))
_getindex(weight::GeometricWeight, ::Chebyshev, i::Int) = exact(ifelse(i == 0, 1, 2)) * rate(weight) ^ exact(i)

IntervalArithmetic.interval(::Type{T}, weight::GeometricWeight) where {T<:IntervalArithmetic.NumTypes} =
    GeometricWeight(interval(T, rate(weight)))
IntervalArithmetic.interval(weight::GeometricWeight) = GeometricWeight(interval(rate(weight)))
# IntervalArithmetic._infer_numtype(weight::GeometricWeight) = numtype(typeof(rate(weight)))
# IntervalArithmetic._interval_infsup(::Type{T}, w1::GeometricWeight, w2::GeometricWeight, d::IntervalArithmetic.Decoration) where {T<:IntervalArithmetic.NumTypes} =
#     GeometricWeight(IntervalArithmetic._interval_infsup(T, rate(w1), rate(w2), d))

IntervalArithmetic._interval_infsup(::Type{T}, ::IdentityWeight, w::GeometricWeight, d::IntervalArithmetic.Decoration) where {T<:IntervalArithmetic.NumTypes} =
    GeometricWeight(IntervalArithmetic._interval_infsup(T, true, rate(w), d))
IntervalArithmetic._interval_infsup(::Type{T}, w::GeometricWeight, ::IdentityWeight, d::IntervalArithmetic.Decoration) where {T<:IntervalArithmetic.NumTypes} =
    GeometricWeight(IntervalArithmetic._interval_infsup(T, rate(w), true, d))

"""
    AlgebraicWeight{T<:Real} <: Weight

Algebraic weight associated with a given `rate` satisfying `isfinite(rate) & (rate ≥ 0)`.

Field:
- `rate :: T`

See also: [`algebraicweight`](@ref), [`IdentityWeight`](@ref),
[`GeometricWeight`](@ref), [`geometricweight`](@ref) and [`BesselWeight`](@ref).

# Examples

```jldoctest
julia> w = AlgebraicWeight(1.0)
AlgebraicWeight(1.0)

julia> rate(w)
1.0
```
"""
struct AlgebraicWeight{T<:Real} <: Weight
    rate :: T
    function AlgebraicWeight{T}(rate::T) where {T<:Real}
        isfinite(inf(rate)) & (inf(rate) ≥ 0) || return throw(DomainError(rate, "rate must be finite and positive"))
        return new{T}(rate)
    end
end

AlgebraicWeight(rate::T) where {T<:Real} = AlgebraicWeight{T}(rate)

rate(weight::AlgebraicWeight) = weight.rate

Base.:(==)(w₁::AlgebraicWeight, w₂::AlgebraicWeight) = _safe_isequal(rate(w₁), rate(w₂))
Base.min(w₁::AlgebraicWeight, w₂::AlgebraicWeight) = AlgebraicWeight(min(rate(w₁), rate(w₂)))
Base.max(w₁::AlgebraicWeight, w₂::AlgebraicWeight) = AlgebraicWeight(max(rate(w₁), rate(w₂)))
_issubspace(w₁::AlgebraicWeight, w₂::AlgebraicWeight) = rate(w₁) ≥ rate(w₂)

_getindex(weight::AlgebraicWeight, ::Taylor, i::Int) = exact(1 + i) ^ rate(weight)
_getindex(weight::AlgebraicWeight, ::Fourier, i::Int) = exact(1 + abs(i)) ^ rate(weight)
_getindex(weight::AlgebraicWeight, ::Chebyshev, i::Int) = exact(ifelse(i == 0, 1, 2)) * exact(1 + i) ^ rate(weight)

IntervalArithmetic.interval(::Type{T}, weight::AlgebraicWeight) where {T<:IntervalArithmetic.NumTypes} =
    AlgebraicWeight(interval(T, rate(weight)))
IntervalArithmetic.interval(weight::AlgebraicWeight) = AlgebraicWeight(interval(rate(weight)))
# IntervalArithmetic._infer_numtype(weight::AlgebraicWeight) = numtype(typeof(rate(weight)))
# IntervalArithmetic._interval_infsup(::Type{T}, w1::AlgebraicWeight, w2::AlgebraicWeight, d::IntervalArithmetic.Decoration) where {T<:IntervalArithmetic.NumTypes} =
#     AlgebraicWeight(IntervalArithmetic._interval_infsup(T, rate(w1), rate(w2), d))

IntervalArithmetic._interval_infsup(::Type{T}, ::IdentityWeight, w::AlgebraicWeight, d::IntervalArithmetic.Decoration) where {T<:IntervalArithmetic.NumTypes} =
    AlgebraicWeight(IntervalArithmetic._interval_infsup(T, false, rate(w), d))
IntervalArithmetic._interval_infsup(::Type{T}, w::AlgebraicWeight, ::IdentityWeight, d::IntervalArithmetic.Decoration) where {T<:IntervalArithmetic.NumTypes} =
    AlgebraicWeight(IntervalArithmetic._interval_infsup(T, rate(w), false, d))

"""
    BesselWeight{T<:Real} <: Weight

Bessel weight associated with a given `rate` satisfying `isfinite(rate) & (rate ≥ 0)`.

Field:
- `rate :: T`

See also: [`IdentityWeight`](@ref), [`GeometricWeight`](@ref), [`geometricweight`](@ref),
[`AlgebraicWeight`](@ref) and [`algebraicweight`](@ref).

# Examples

```jldoctest
julia> w = BesselWeight(1.0)
BesselWeight(1.0)

julia> rate(w)
1.0
```
"""
struct BesselWeight{T<:Real} <: Weight
    rate :: T
    function BesselWeight{T}(rate::T) where {T<:Real}
        isfinite(inf(rate)) & (inf(rate) ≥ 0) || return throw(DomainError(rate, "rate must be finite and positive"))
        return new{T}(rate)
    end
end

BesselWeight(rate::T) where {T<:Real} = BesselWeight{T}(rate)

rate(weight::BesselWeight) = weight.rate

Base.:(==)(w₁::BesselWeight, w₂::BesselWeight) = _safe_isequal(rate(w₁), rate(w₂))
Base.min(w₁::BesselWeight, w₂::BesselWeight) = BesselWeight(min(rate(w₁), rate(w₂)))
Base.max(w₁::BesselWeight, w₂::BesselWeight) = BesselWeight(max(rate(w₁), rate(w₂)))
_issubspace(w₁::BesselWeight, w₂::BesselWeight) = rate(w₁) ≥ rate(w₂)

_getindex(weight::BesselWeight, ::TensorSpace{<:NTuple{N,Fourier}}, α::NTuple{N,Int}) where {N} =
    (one(rate(weight)) + mapreduce(abs2, +, α)) ^ rate(weight)
_getindex(weight::BesselWeight{<:Interval}, ::TensorSpace{<:NTuple{N,Fourier}}, α::NTuple{N,Int}) where {N} =
    (one(rate(weight)) + interval(mapreduce(abs2, +, α))) ^ rate(weight)

_getindex(weight::BesselWeight, ::Fourier, i::Int) = (one(rate(weight)) + exact(i*i)) ^ rate(weight)

IntervalArithmetic.interval(::Type{T}, weight::BesselWeight) where {T<:IntervalArithmetic.NumTypes} =
    BesselWeight(interval(T, rate(weight)))
IntervalArithmetic.interval(weight::BesselWeight) = BesselWeight(interval(rate(weight)))
# IntervalArithmetic._infer_numtype(weight::BesselWeight) = numtype(typeof(rate(weight)))
# IntervalArithmetic._interval_infsup(::Type{T}, w1::BesselWeight, w2::BesselWeight, d::IntervalArithmetic.Decoration) where {T<:IntervalArithmetic.NumTypes} =
#     BesselWeight(IntervalArithmetic._interval_infsup(T, rate(w1), rate(w2), d))

#


# show

Base.show(io::IO, ::MIME"text/plain", weight::Weight) = print(io, _prettystring(weight))

_prettystring(weight::Weight) = string(weight)
_prettystring(weight::GeometricWeight) = "GeometricWeight(" * string(rate(weight)) * ")"
_prettystring(weight::AlgebraicWeight) = "AlgebraicWeight(" * string(rate(weight)) * ")"
_prettystring(weight::BesselWeight) = "BesselWeight(" * string(rate(weight)) * ")"

#

"""
    BanachSpace

Abstract type for all Banach spaces.
"""
abstract type BanachSpace end

Base.broadcastable(a::BanachSpace) = Ref(a)

Base.:(==)(::BanachSpace, ::BanachSpace) = false
# as sets: the intersection has the larger weight, the union (the smallest space containing both) the smaller one
Base.intersect(s₁::BanachSpace, s₂::BanachSpace) = throw(MethodError(intersect, (s₁, s₂)))
Base.union(s₁::BanachSpace, s₂::BanachSpace) = throw(MethodError(union, (s₁, s₂)))
_issubspace(::BanachSpace, ::BanachSpace) = false

"""
    Ell1{T<:Union{Weight,Tuple{Vararg{Weight}}}} <: BanachSpace

Weighted ``\\ell^1`` space.

Field:
- `weight :: T`

Constructors:
- `Ell1(::Weight)`
- `Ell1(::Tuple{Vararg{Weight}})`
- `Ell1()`: equivalent to `Ell1(IdentityWeight())`
- `Ell1(weight::Weight...)`: equivalent to `Ell1(weight)`

Unicode alias [`ℓ¹`](@ref) can be typed by `\\ell<tab>\\^1<tab>` in the Julia
REPL and in many editors.

See also: [`Ell2`](@ref) and [`EllInf`](@ref).

# Examples

```jldoctest
julia> Ell1()
ℓ¹()

julia> Ell1(GeometricWeight(1.0))
ℓ¹(GeometricWeight(1.0))

julia> Ell1(GeometricWeight(1.0), AlgebraicWeight(2.0))
ℓ¹(GeometricWeight(1.0), AlgebraicWeight(2.0))
```
"""
struct Ell1{T<:Union{Weight,Tuple{Vararg{Weight}}}} <: BanachSpace
    weight :: T
    Ell1{T}(weight::T) where {T<:Union{Weight,Tuple{Vararg{Weight}}}} = new{T}(weight)
    Ell1{Tuple{}}(::Tuple{}) = throw(ArgumentError("Ell1 is only defined for at least one Weight"))
end

Ell1(weight::T) where {T<:Weight} = Ell1{T}(weight)
Ell1(weight::T) where {T<:Tuple{Vararg{Weight}}} = Ell1{T}(weight)
Ell1() = Ell1{IdentityWeight}(IdentityWeight())
Ell1(weight::Weight...) = Ell1(weight)

weight(X::Ell1) = X.weight
rate(X::Ell1{<:Weight}) = rate(weight(X))
rate(X::Ell1{<:Tuple{Vararg{Weight}}}) = rate.(weight(X))

Base.:(==)(X₁::Ell1, X₂::Ell1) = weight(X₁) == weight(X₂)
Base.intersect(X₁::Ell1, X₂::Ell1) = Ell1(max(weight(X₁), weight(X₂)))
Base.union(X₁::Ell1, X₂::Ell1) = Ell1(min(weight(X₁), weight(X₂)))
_issubspace(X₁::Ell1, X₂::Ell1) = _issubspace(weight(X₁), weight(X₂))

IntervalArithmetic.interval(::Type{T}, X::Ell1{<:Weight}) where {T<:IntervalArithmetic.NumTypes} =
    Ell1(interval(T, weight(X)))
IntervalArithmetic.interval(X::Ell1{<:Weight}) = Ell1(interval(weight(X)))
IntervalArithmetic.interval(::Type{T}, X::Ell1{<:Tuple{Vararg{Weight}}}) where {T<:IntervalArithmetic.NumTypes} =
    Ell1(map(wᵢ -> interval(T, wᵢ), weight(X)))
IntervalArithmetic.interval(X::Ell1{<:Tuple{Vararg{Weight}}}) = Ell1(map(interval, weight(X)))
# IntervalArithmetic._infer_numtype(X::Ell1{<:Weight}) = IntervalArithmetic._infer_numtype(weight(X))
# IntervalArithmetic._infer_numtype(X::Ell1{<:Tuple{Vararg{Weight}}}) = mapreduce(IntervalArithmetic._infer_numtype, promote_type, weight(X))
# IntervalArithmetic._interval_infsup(::Type{T}, X::Ell1{<:Weight}, Y::Ell1{<:Weight}, d::IntervalArithmetic.Decoration) where {T<:IntervalArithmetic.NumTypes} =
#     Ell1(IntervalArithmetic._interval_infsup(T, weight(X), weight(Y), d))
# IntervalArithmetic._interval_infsup(::Type{T}, X::Ell1{<:NTuple{N,Weight}}, Y::Ell1{<:NTuple{N,Weight}}, d::IntervalArithmetic.Decoration) where {T<:IntervalArithmetic.NumTypes,N} =
#     Ell1(map((w₁ᵢ, w₂ᵢ) -> IntervalArithmetic._interval_infsup(T, w₁ᵢ, w₂ᵢ, d), weight(X), weight(Y)))

"""
    ℓ¹(::Weight)
    ℓ¹(::Tuple{Vararg{Weight}})
    ℓ¹()
    ℓ¹(::Weight...)

Unicode alias of [`Ell1`](@ref) representing the weighted ``\\ell^1`` space.

# Examples

```jldoctest
julia> ℓ¹()
ℓ¹()

julia> ℓ¹(GeometricWeight(1.0))
ℓ¹(GeometricWeight(1.0))

julia> ℓ¹(GeometricWeight(1.0), AlgebraicWeight(2.0))
ℓ¹(GeometricWeight(1.0), AlgebraicWeight(2.0))
```
"""
const ℓ¹ = Ell1

"""
    Ell2{T<:Union{Weight,Tuple{Vararg{Weight}}}} <: BanachSpace

Weighted ``\\ell^2`` space.

Field:
- `weight :: T`

Constructors:
- `Ell2(::Weight)`
- `Ell2(::Tuple{Vararg{Weight}})`
- `Ell2()`: equivalent to `Ell2(IdentityWeight())`
- `Ell2(weight::Weight...)`: equivalent to `Ell2(weight)`

Unicode alias [`ℓ²`](@ref) can be typed by `\\ell<tab>\\^2<tab>` in the Julia
REPL and in many editors.

See also: [`Ell1`](@ref) and [`EllInf`](@ref).

# Examples

```jldoctest
julia> Ell2()
ℓ²()

julia> Ell2(BesselWeight(1.0))
ℓ²(BesselWeight(1.0))

julia> Ell2(BesselWeight(1.0), GeometricWeight(2.0))
ℓ²(BesselWeight(1.0), GeometricWeight(2.0))
```
"""
struct Ell2{T<:Union{Weight,Tuple{Vararg{Weight}}}} <: BanachSpace
    weight :: T
    Ell2{T}(weight::T) where {T<:Union{Weight,Tuple{Vararg{Weight}}}} = new{T}(weight)
    Ell2{Tuple{}}(::Tuple{}) = throw(ArgumentError("Ell2 is only defined for at least one Weight"))
end

Ell2(weight::T) where {T<:Weight} = Ell2{T}(weight)
Ell2(weight::T) where {T<:Tuple{Vararg{Weight}}} = Ell2{T}(weight)
Ell2() = Ell2{IdentityWeight}(IdentityWeight())
Ell2(weight::Weight...) = Ell2(weight)

weight(X::Ell2) = X.weight
rate(X::Ell2{<:Weight}) = rate(weight(X))
rate(X::Ell2{<:Tuple{Vararg{Weight}}}) = rate.(weight(X))

Base.:(==)(X₁::Ell2, X₂::Ell2) = weight(X₁) == weight(X₂)
Base.intersect(X₁::Ell2, X₂::Ell2) = Ell2(max(weight(X₁), weight(X₂)))
Base.union(X₁::Ell2, X₂::Ell2) = Ell2(min(weight(X₁), weight(X₂)))
_issubspace(X₁::Ell2, X₂::Ell2) = _issubspace(weight(X₁), weight(X₂))

IntervalArithmetic.interval(::Type{T}, X::Ell2{<:Weight}) where {T<:IntervalArithmetic.NumTypes} =
    Ell2(interval(T, weight(X)))
IntervalArithmetic.interval(X::Ell2{<:Weight}) = Ell2(interval(weight(X)))
IntervalArithmetic.interval(::Type{T}, X::Ell2{<:Tuple{Vararg{Weight}}}) where {T<:IntervalArithmetic.NumTypes} =
    Ell2(map(wᵢ -> interval(T, wᵢ), weight(X)))
IntervalArithmetic.interval(X::Ell2{<:Tuple{Vararg{Weight}}}) = Ell2(map(interval, weight(X)))
# IntervalArithmetic._infer_numtype(X::Ell2{<:Weight}) = IntervalArithmetic._infer_numtype(weight(X))
# IntervalArithmetic._infer_numtype(X::Ell2{<:Tuple{Vararg{Weight}}}) = mapreduce(IntervalArithmetic._infer_numtype, promote_type, weight(X))
# IntervalArithmetic._interval_infsup(::Type{T}, X::Ell2{<:Weight}, Y::Ell2{<:Weight}, d::IntervalArithmetic.Decoration) where {T<:IntervalArithmetic.NumTypes} =
#     Ell2(IntervalArithmetic._interval_infsup(T, weight(X), weight(Y), d))
# IntervalArithmetic._interval_infsup(::Type{T}, X::Ell2{<:NTuple{N,Weight}}, Y::Ell2{<:NTuple{N,Weight}}, d::IntervalArithmetic.Decoration) where {T<:IntervalArithmetic.NumTypes,N} =
#     Ell2(map((w₁ᵢ, w₂ᵢ) -> IntervalArithmetic._interval_infsup(T, w₁ᵢ, w₂ᵢ, d), weight(X), weight(Y)))

"""
    ℓ²(::Weight)
    ℓ²(::Tuple{Vararg{Weight}})
    ℓ²()
    ℓ²(::Weight...)

Unicode alias of [`Ell2`](@ref) representing the weighted ``\\ell^2`` space.

# Examples

```jldoctest
julia> ℓ²()
ℓ²()

julia> ℓ²(BesselWeight(1.0))
ℓ²(BesselWeight(1.0))

julia> ℓ²(BesselWeight(1.0), GeometricWeight(2.0))
ℓ²(BesselWeight(1.0), GeometricWeight(2.0))
```
"""
const ℓ² = Ell2

"""
    EllInf{T<:Union{Weight,Tuple{Vararg{Weight}}}} <: BanachSpace

Weighted ``\\ell^\\infty`` space.

Field:
- `weight :: T`

Constructors:
- `EllInf(::Weight)`
- `EllInf(::Tuple{Vararg{Weight}})`
- `EllInf()`: equivalent to `EllInf(IdentityWeight())`
- `EllInf(weight::Weight...)`: equivalent to `EllInf(weight)`

Unicode alias [`ℓ∞`](@ref) can be typed by `\\ell<tab>\\infty<tab>` in the Julia
REPL and in many editors.

See also: [`Ell1`](@ref) and [`Ell2`](@ref).

# Examples

```jldoctest
julia> EllInf()
ℓ∞()

julia> EllInf(GeometricWeight(1.0))
ℓ∞(GeometricWeight(1.0))

julia> EllInf(GeometricWeight(1.0), AlgebraicWeight(2.0))
ℓ∞(GeometricWeight(1.0), AlgebraicWeight(2.0))
```
"""
struct EllInf{T<:Union{Weight,Tuple{Vararg{Weight}}}} <: BanachSpace
    weight :: T
    EllInf{T}(weight::T) where {T<:Union{Weight,Tuple{Vararg{Weight}}}} = new{T}(weight)
    EllInf{Tuple{}}(::Tuple{}) = throw(ArgumentError("EllInf is only defined for at least one Weight"))
end

EllInf(weight::T) where {T<:Weight} = EllInf{T}(weight)
EllInf(weight::T) where {T<:Tuple{Vararg{Weight}}} = EllInf{T}(weight)
EllInf() = EllInf{IdentityWeight}(IdentityWeight())
EllInf(weight::Weight...) = EllInf(weight)

weight(X::EllInf) = X.weight
rate(X::EllInf{<:Weight}) = rate(weight(X))
rate(X::EllInf{<:Tuple{Vararg{Weight}}}) = rate.(weight(X))

Base.:(==)(X₁::EllInf, X₂::EllInf) = weight(X₁) == weight(X₂)
Base.intersect(X₁::EllInf, X₂::EllInf) = EllInf(max(weight(X₁), weight(X₂)))
Base.union(X₁::EllInf, X₂::EllInf) = EllInf(min(weight(X₁), weight(X₂)))
_issubspace(X₁::EllInf, X₂::EllInf) = _issubspace(weight(X₁), weight(X₂))

IntervalArithmetic.interval(::Type{T}, X::EllInf{<:Weight}) where {T<:IntervalArithmetic.NumTypes} =
    EllInf(interval(T, weight(X)))
IntervalArithmetic.interval(X::EllInf{<:Weight}) = EllInf(interval(weight(X)))
IntervalArithmetic.interval(::Type{T}, X::EllInf{<:Tuple{Vararg{Weight}}}) where {T<:IntervalArithmetic.NumTypes} =
    EllInf(map(wᵢ -> interval(T, wᵢ), weight(X)))
IntervalArithmetic.interval(X::EllInf{<:Tuple{Vararg{Weight}}}) = EllInf(map(interval, weight(X)))
# IntervalArithmetic._infer_numtype(X::EllInf{<:Weight}) = IntervalArithmetic._infer_numtype(weight(X))
# IntervalArithmetic._infer_numtype(X::EllInf{<:Tuple{Vararg{Weight}}}) = mapreduce(IntervalArithmetic._infer_numtype, promote_type, weight(X))
# IntervalArithmetic._interval_infsup(::Type{T}, X::EllInf{<:Weight}, Y::EllInf{<:Weight}, d::IntervalArithmetic.Decoration) where {T<:IntervalArithmetic.NumTypes} =
#     EllInf(IntervalArithmetic._interval_infsup(T, weight(X), weight(Y), d))
# IntervalArithmetic._interval_infsup(::Type{T}, X::EllInf{<:NTuple{N,Weight}}, Y::EllInf{<:NTuple{N,Weight}}, d::IntervalArithmetic.Decoration) where {T<:IntervalArithmetic.NumTypes,N} =
#     EllInf(map((w₁ᵢ, w₂ᵢ) -> IntervalArithmetic._interval_infsup(T, w₁ᵢ, w₂ᵢ, d), weight(X), weight(Y)))

"""
    ℓ∞(::Weight)
    ℓ∞(::Tuple{Vararg{Weight}})
    ℓ∞()
    ℓ∞(::Weight...)

Unicode alias of [`EllInf`](@ref) representing the weighted ``\\ell^\\infty`` space.

# Examples

```jldoctest
julia> ℓ∞()
ℓ∞()

julia> ℓ∞(GeometricWeight(1.0))
ℓ∞(GeometricWeight(1.0))

julia> ℓ∞(GeometricWeight(1.0), AlgebraicWeight(2.0))
ℓ∞(GeometricWeight(1.0), AlgebraicWeight(2.0))
```
"""
const ℓ∞ = EllInf

# weights of the indices

# the weight of every index of `s` in the norm of `X`
_weights(X::Union{Ell1,Ell2,EllInf}, s::NoSymSpace) = (_getindex(weight(X), s, k) for k ∈ indices(s))
_weights(::Union{Ell1,Ell2,EllInf}, ::ScalarSpace) = (exact(1),)

# the coefficients of an orbit share their modulus, so a representative carries the sum (ℓ¹ and ℓ²) or the
# maximum (ℓ∞) of the weight over its orbit, which is the orbit length times the weight (ℓ¹ and ℓ²) or the
# weight (ℓ∞) of the representative if the weight is constant on the orbits
function _weights(X::Union{Ell1,Ell2}, s::SymmetricSpace)
    _isinvariant(weight(X), s) && return map(k -> exact(_orbit_length(symmetry(s), k)) * _getindex(weight(X), desymmetrize(s), k), indices(s))
    return map(k -> _getindex(weight(X), s, k), indices(s))
end
function _weights(X::EllInf, s::SymmetricSpace)
    _isinvariant(weight(X), s) && return map(k -> _getindex(weight(X), desymmetrize(s), k), indices(s))
    return map(k -> mapreduce(g -> _getindex(weight(X), desymmetrize(s), g.lattice_aut(k)), _max, elements(symmetry(s))), indices(s))
end

_max(x, y) = max(x, y)
_max(x::IntervalArithmetic.ExactReal, y::IntervalArithmetic.ExactReal) =
    exact(max(x.value, y.value)) # `ExactReal` cannot be compared

# sufficient condition for `weight` to be constant on the orbits of `s`, checked once for all the indices
_isinvariant(::Union{IdentityWeight,GeometricWeight,AlgebraicWeight,BesselWeight}, ::SymmetricSpace{<:BaseSpace}) = true # `β_g = ±1`, and `β_g = 1` for `Taylor` and `Chebyshev`
_isinvariant(::IdentityWeight, ::SymmetricSpace{<:TensorSpace}) = true # constant
_isinvariant(::BesselWeight, s::SymmetricSpace{<:TensorSpace}) = # depends on the Euclidean norm of the index only
    all(g -> _issignedperm(g.lattice_aut.matrix), elements(symmetry(s)))
function _isinvariant(weight::NTuple{N,Weight}, s::SymmetricSpace{<:TensorSpace{<:NTuple{N,BaseSpace}}}) where {N}
    V = desymmetrize(s)
    return all(elements(symmetry(s))) do g
        A = g.lattice_aut.matrix
        # `A[i,j] ≠ 0` if and only if `β_g` carries the j-th index onto the i-th one, up to a sign
        return _issignedperm(A) &&
            all(((i, j),) -> iszero(A[i,j]) || _isequal_weight(weight[i], V[i], weight[j], V[j]), Iterators.product(1:N, 1:N))
    end
end
_isinvariant(::Union{Weight,Tuple{Vararg{Weight}}}, ::SymmetricSpace) = false

# a lattice automorphism is invertible, so it is a signed permutation if every column has a single nonzero entry ±1
_issignedperm(A) = all(col -> (count(!iszero, col) == 1) & all(x -> abs(x) ≤ 1, col), eachcol(A))

# `w₁` on `s₁` and `w₂` on `s₂` agree on every index, up to a sign
_isequal_weight(::Weight, ::BaseSpace, ::Weight, ::BaseSpace) = false
_isequal_weight(w₁::Union{IdentityWeight,GeometricWeight,AlgebraicWeight,BesselWeight}, s₁::BaseSpace, w₂::Union{IdentityWeight,GeometricWeight,AlgebraicWeight,BesselWeight}, s₂::BaseSpace) =
    _iscompatible(s₁, s₂) & ((w₁ == w₂) | (_is_identity_weight(w₁) & _is_identity_weight(w₂)))

# weights equal to `IdentityWeight()`
_is_identity_weight(::Weight) = false
_is_identity_weight(::IdentityWeight) = true
_is_identity_weight(weight::GeometricWeight) = _safe_isone(rate(weight))
_is_identity_weight(weight::AlgebraicWeight) = _safe_iszero(rate(weight))
_is_identity_weight(weight::BesselWeight) = _safe_iszero(rate(weight))

# geometric rate in the type T
_geometric_rate(::Type{T}, ::IdentityWeight) where {T} = one(T)
_geometric_rate(::Type, w::GeometricWeight) = rate(w)
_geometric_rate(::Type{T}, X::Ell1{<:Weight}) where {T} = _geometric_rate(T, weight(X))

# normed cartesian space

"""
    NormedCartesianSpace{T<:Union{BanachSpace,Tuple{Vararg{BanachSpace}}},S<:BanachSpace} <: BanachSpace

Cartesian Banach space.

Fields:
- `inner :: T`
- `outer :: S`

See also: [`Ell1`](@ref), [`Ell2`](@ref) and [`EllInf`](@ref).

# Examples

```jldoctest
julia> NormedCartesianSpace(Ell1(), EllInf())
NormedCartesianSpace(ℓ¹(), ℓ∞())

julia> NormedCartesianSpace((Ell1(), Ell2()), EllInf())
NormedCartesianSpace((ℓ¹(), ℓ²()), ℓ∞())
```
"""
struct NormedCartesianSpace{T<:Union{BanachSpace,Tuple{Vararg{BanachSpace}}},S<:BanachSpace} <: BanachSpace
    inner :: T
    outer :: S
end

Base.:(==)(X₁::NormedCartesianSpace, X₂::NormedCartesianSpace) = (X₁.inner == X₂.inner) & (X₁.outer == X₂.outer)
# the inner spaces are included block by block, under the same outer norm
_issubspace(X₁::NormedCartesianSpace, X₂::NormedCartesianSpace) = _issubspace_inner(X₁.inner, X₂.inner) & (X₁.outer == X₂.outer)
_issubspace_inner(X₁::BanachSpace, X₂::BanachSpace) = _issubspace(X₁, X₂)
_issubspace_inner(X₁::NTuple{N,BanachSpace}, X₂::NTuple{N,BanachSpace}) where {N} = mapreduce(_issubspace, &, X₁, X₂)
_issubspace_inner(_, _) = false

# show

Base.show(io::IO, ::MIME"text/plain", X::BanachSpace) = print(io, _prettystring(X))

_prettystring(X::BanachSpace) = string(X)

_prettystring(::Ell1{IdentityWeight}) = "ℓ¹()"
_prettystring(X::Ell1{<:Weight}) = "ℓ¹(" * _prettystring(weight(X)) * ")"
_prettystring(X::Ell1{<:Tuple{Vararg{Weight}}}) = "ℓ¹(" * mapreduce(_prettystring, (x, y) -> x * ", " * y, weight(X)) * ")"

_prettystring(::Ell2{IdentityWeight}) = "ℓ²()"
_prettystring(X::Ell2{<:Weight}) = "ℓ²(" * _prettystring(weight(X)) * ")"
_prettystring(X::Ell2{<:Tuple{Vararg{Weight}}}) = "ℓ²(" * mapreduce(_prettystring, (x, y) -> x * ", " * y, weight(X)) * ")"

_prettystring(::EllInf{IdentityWeight}) = "ℓ∞()"
_prettystring(X::EllInf{<:Weight}) = "ℓ∞(" * _prettystring(weight(X)) * ")"
_prettystring(X::EllInf{<:Tuple{Vararg{Weight}}}) = "ℓ∞(" * mapreduce(_prettystring, (x, y) -> x * ", " * y, weight(X)) * ")"

_prettystring(X::NormedCartesianSpace{<:BanachSpace}) =
    "NormedCartesianSpace(" * _prettystring(X.inner) * ", " *  _prettystring(X.outer) * ")"

_prettystring(X::NormedCartesianSpace{<:Tuple{Vararg{BanachSpace}}}) =
    "NormedCartesianSpace((" * mapreduce(_prettystring, (x, y) -> x * ", " * y, X.inner) * "), " *  _prettystring(X.outer) * ")"
