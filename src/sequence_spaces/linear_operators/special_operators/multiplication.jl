"""
    Multiplication{T<:Union{Sequence{<:SequenceSpace},InfiniteSequence}} <: AbstractLinearOperator

Multiplication operator associated with a given [`Sequence`](@ref) or
[`InfiniteSequence`](@ref).

Field:
- `sequence :: T`

Constructors:
- `Multiplication(::Sequence{<:SequenceSpace})`
- `Multiplication(::InfiniteSequence)`
"""
struct Multiplication{T<:Union{Sequence{<:SequenceSpace},InfiniteSequence}} <: AbstractLinearOperator
    sequence :: T
end

sequence(ℳ::Multiplication) = ℳ.sequence

Base.eltype(ℳ::Multiplication) = eltype(sequence(ℳ))
Base.eltype(::Type{Multiplication{T}}) where {T<:Union{Sequence{<:SequenceSpace},InfiniteSequence}} = eltype(T)

IntervalArithmetic.interval(::Type{T}, ℳ::Multiplication) where {T<:IntervalArithmetic.NumTypes} = Multiplication(IntervalArithmetic.interval(T, sequence(ℳ)))
IntervalArithmetic.interval(ℳ::Multiplication) = Multiplication(interval(sequence(ℳ)))
# IntervalArithmetic._infer_numtype(ℳ::Multiplication) = IntervalArithmetic._infer_numtype(sequence(ℳ))
# IntervalArithmetic._interval_infsup(::Type{T}, ℳ₁::Multiplication, ℳ₂::Multiplication, d::IntervalArithmetic.Decoration) where {T<:IntervalArithmetic.NumTypes} =
#     Multiplication(IntervalArithmetic._interval_infsup(T, sequence(ℳ₁), sequence(ℳ₂), d))

Base.:+(ℳ::Multiplication) = Multiplication(+(sequence(ℳ)))
Base.:-(ℳ::Multiplication) = Multiplication(-(sequence(ℳ)))
Base.:^(ℳ::Multiplication, n::Integer) = Multiplication(sequence(ℳ) ^ n)

for f ∈ (:+, :-, :*)
    @eval begin
        Base.$f(a::Number, ℳ::Multiplication) = Multiplication($f(a, sequence(ℳ)))
        Base.$f(ℳ::Multiplication, a::Number) = Multiplication($f(sequence(ℳ), a))
    end
end

Base.:+(ℳ₁::Multiplication, ℳ₂::Multiplication) = Multiplication(sequence(ℳ₁) + sequence(ℳ₂))
Base.:-(ℳ₁::Multiplication, ℳ₂::Multiplication) = Multiplication(sequence(ℳ₁) - sequence(ℳ₂))
Base.:∘(ℳ₁::Multiplication, ℳ₂::Multiplication) = Multiplication(sequence(ℳ₁) * sequence(ℳ₂))

Base.:/(ℳ::Multiplication, a::Number) = Multiplication(/(sequence(ℳ), a))
Base.:\(a::Number, ℳ::Multiplication) = Multiplication(\(a, sequence(ℳ)))

#

domain(M::Multiplication, s::SequenceSpace) = _domain(*, space(sequence(M)), s)
_domain(::typeof(*), s::TensorSpace{<:NTuple{N,BaseSpace}}, s_prod::TensorSpace{<:NTuple{N,BaseSpace}}) where {N} =
    TensorSpace(map((sᵢ, s_prodᵢ) -> _domain(*, sᵢ, s_prodᵢ), spaces(s), spaces(s_prod)))
_domain(::typeof(*), ::Taylor, s_prod::Taylor) = s_prod
_domain(::typeof(*), s::Fourier, s_prod::Fourier) = codomain(*, s, s_prod)
_domain(::typeof(*), s::Chebyshev, s_prod::Chebyshev) = codomain(*, s, s_prod)
_domain(::typeof(*), s::NoSymSpace, s_prod::SymmetricSpace) = _domain(*, s, desymmetrize(s_prod))
_domain(::typeof(*), s::SymmetricSpace, s_prod::NoSymSpace) = _domain(*, desymmetrize(s), s_prod)
function _domain(::typeof(*), s::SymmetricSpace, s_prod::SymmetricSpace)
    V = _domain(*, desymmetrize(s), desymmetrize(s_prod))
    G = _preimage_symmetry(*, V, symmetry(s_prod), symmetry(s))
    return SymmetricSpace(V, G)
end
codomain(ℳ::Multiplication, s::SequenceSpace) = codomain(*, space(sequence(ℳ)), s)

# a tail leaves no finite codomain, and a finite domain only for Taylor
_hastail(a::InfiniteSequence) = !_safe_iszero(tail_error(a))
_istaylor(::Taylor) = true
_istaylor(::BaseSpace) = false
_istaylor(s::TensorSpace) = all(_istaylor, spaces(s))
_istaylor(s::SymmetricSpace) = _istaylor(desymmetrize(s))

function codomain(ℳ::Multiplication{<:InfiniteSequence}, s::SequenceSpace)
    a = sequence(ℳ)
    return _hastail(a) ? UndefSpace() : codomain(*, space(a), s)
end
function domain(ℳ::Multiplication{<:InfiniteSequence}, s::SequenceSpace)
    a = sequence(ℳ)
    return _hastail(a) & !_istaylor(s) ? UndefSpace() : _domain(*, space(a), s)
end

_coeftype(ℳ::Multiplication, ::SequenceSpace, ::Type{T}) where {T} =
    promote_type(eltype(sequence(ℳ)), T)
_coeftype(ℳ::Multiplication, s::SymmetricSpace, ::Type{T}) where {T} =
    _symtype(symmetry(s), _coeftype(ℳ, desymmetrize(s), T))
_coeftype(ℳ::Multiplication{<:Union{Sequence{<:SymmetricSpace},InfiniteSequence{<:SymmetricSpace}}}, ::SequenceSpace, ::Type{T}) where {T} =
    _symtype(symmetry(space(sequence(ℳ))), promote_type(eltype(sequence(ℳ)), T))
_coeftype(ℳ::Multiplication{<:Union{Sequence{<:SymmetricSpace},InfiniteSequence{<:SymmetricSpace}}}, s::SymmetricSpace, ::Type{T}) where {T} = # needed to resolve method ambiguity
    _symtype(symmetry(s), _coeftype(ℳ, desymmetrize(s), T))

#

function _project!(C::LinearOperator{<:SequenceSpace,<:SequenceSpace}, ℳ::Multiplication)
    dom = domain(C)
    codom = codomain(C)
    # the rows are read at the representatives of `codom`, which is the projection onto the sequences carrying
    # its symmetry only when the product does: otherwise the product is materialized on the full lattice first
    issubset(symmetry(codom), symmetry(codomain(ℳ, dom))) ||
        return _project!(C, project(ℳ, dom, desymmetrize(codom), eltype(C)))
    space_ℳ = space(sequence(ℳ))
    ds = desymmetrize(space_ℳ)
    for β ∈ _mult_domain_indices(desymmetrize(dom))
        β_valid = _extract_valid_index(desymmetrize(dom), β)
        # `x_β = factor * x_rep`: the contribution of `β` goes to the column `q` of its representative
        # weighted by the cocycle factor, so that (a*x)_α = Σ_rep x_rep Σ_{β ∈ Orb(rep)} factor(β) a_{α-β}
        q, θ = _unsafe_rep_pos_cocycle(dom, β_valid)
        if q != 0
            one_factor = iszero(θ) # skip the product by 1
            factor = _cispi(eltype(C), θ)
            for (i, α) ∈ enumerate(indices(codom))
                l = _extract_valid_index(ds, α, β)
                if _checkbounds_indices(l, ds)
                    v = getcoefficient(sequence(ℳ), (ds, l), eltype(C))
                    @inbounds coefficients(C)[i,q] += one_factor ? v : factor * v
                end
            end
        end
    end
    return C
end

# the projection reads `a` up to the sum of the orders
function _project!(C::LinearOperator{<:SequenceSpace,<:SequenceSpace}, ℳ::Multiplication{<:InfiniteSequence})
    a = sequence(ℳ)
    n = order(desymmetrize(domain(C))) .+ order(desymmetrize(codomain(C)))
    return _project!(C, Multiplication(project(a, oforder(space(a), n), _coeftype(ℳ, domain(C), eltype(C)))))
end

# Tensor space

_mult_domain_indices(s::TensorSpace) = TensorIndices(map(_mult_domain_indices, spaces(s)))

_isvalid(dom::TensorSpace{<:NTuple{N,BaseSpace}}, s::TensorSpace{<:NTuple{N,BaseSpace}}, α::NTuple{N,Int}, β::NTuple{N,Int}) where {N} =
    @inbounds _isvalid(dom[1], s[1], α[1], β[1]) & _isvalid(Base.tail(dom), Base.tail(s), Base.tail(α), Base.tail(β))
_isvalid(dom::TensorSpace{<:Tuple{BaseSpace}}, s::TensorSpace{<:Tuple{BaseSpace}}, α::Tuple{Int}, β::Tuple{Int}) =
    @inbounds _isvalid(dom[1], s[1], α[1], β[1])

_extract_valid_index(s::TensorSpace{<:NTuple{N,BaseSpace}}, α::NTuple{N,Int}, β::NTuple{N,Int}) where {N} =
    @inbounds (_extract_valid_index(s[1], α[1], β[1]), _extract_valid_index(Base.tail(s), Base.tail(α), Base.tail(β))...)
_extract_valid_index(s::TensorSpace{<:Tuple{BaseSpace}}, α::Tuple{Int}, β::Tuple{Int}) =
    @inbounds (_extract_valid_index(s[1], α[1], β[1]),)
_extract_valid_index(s::TensorSpace{<:NTuple{N,BaseSpace}}, α::NTuple{N,Int}) where {N} =
    @inbounds (_extract_valid_index(s[1], α[1]), _extract_valid_index(Base.tail(s), Base.tail(α))...)
_extract_valid_index(s::TensorSpace{<:Tuple{BaseSpace}}, α::Tuple{Int}) =
    @inbounds (_extract_valid_index(s[1], α[1]),)

# Taylor

_mult_domain_indices(s::Taylor) = indices(s)
_isvalid(::Taylor, s::Taylor, i::Int, j::Int) = _checkbounds_indices(i-j, s)

_extract_valid_index(::Taylor, i::Int, j::Int) = i-j
_extract_valid_index(::Taylor, i::Int) = i

# Fourier

_mult_domain_indices(s::Fourier) = indices(s)
_isvalid(::Fourier, s::Fourier, i::Int, j::Int) = _checkbounds_indices(abs(i-j), s)

_extract_valid_index(::Fourier, i::Int, j::Int) = i-j
_extract_valid_index(::Fourier, i::Int) = i

# Chebyshev

_mult_domain_indices(s::Chebyshev) = -order(s):order(s)
_isvalid(::Chebyshev, s::Chebyshev, i::Int, j::Int) = _checkbounds_indices(abs(i-j), s)

_extract_valid_index(::Chebyshev, i::Int, j::Int) = abs(i-j)
_extract_valid_index(::Chebyshev, i::Int) = abs(i)



#

Base.:*(ℳ::Multiplication, a::Sequence) = *(sequence(ℳ), a)
Base.:*(ℳ::Multiplication, a::InfiniteSequence) = *(sequence(ℳ), a)
