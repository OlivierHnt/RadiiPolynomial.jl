"""
    Projection{T<:VectorSpace,S<:Number} <: AbstractLinearOperator

Projection operator onto `space::T`. This is used to resize a sequence, a
linear operator, or materialize a finite projection of an abstract operator. The
type of the output entries is determined by promoting against `S`.

On a [`SymmetricSpace`](@ref), this is the orthogonal projection onto the
sequences carrying its symmetry (orbit averages), so that
`Projection(codomain) * A * Projection(domain)` is the restriction of `A` when
`A` is equivariant.

Field:
- `space :: T`
"""
struct Projection{T<:VectorSpace,S<:Number} <: AbstractLinearOperator
    space :: T
end

Projection(space::VectorSpace, ::Type{T}=ExactReal{Bool}) where {T<:Number} = Projection{typeof(space),T}(space)

domain(P::Projection) = P.space # needed for general methods
function domain(P::Projection, s::UndefSpace) # needed to resolve methods ambiguity
    dom = P.space
    _iscompatible(dom, s) || return throw(ArgumentError("spaces must be compatible: projection space is $dom, codomain space is $s"))
    return dom
end
function domain(P::Projection, s::VectorSpace)
    dom = P.space
    pdom, ps = _promote_space(dom, s)
    _iscompatible(pdom, ps) || return throw(ArgumentError("spaces must be compatible: projection space is $dom, codomain space is $s"))
    return dom
end

codomain(P::Projection) = P.space # needed for general methods
function codomain(P::Projection, s::UndefSpace) # needed to resolve methods ambiguity
    codom = P.space
    _iscompatible(codom, s) || return throw(ArgumentError("spaces must be compatible: projection space is $codom, domain space is $s"))
    return codom
end
function codomain(P::Projection, s::VectorSpace)
    codom = P.space
    pcodom, ps = _promote_space(codom, s)
    _iscompatible(pcodom, ps) || return throw(ArgumentError("spaces must be compatible: projection space is $codom, domain space is $s"))
    return codom
end

coefficients(P::Projection) = project(UniformScalingOperator(one(eltype(P))), P.space, P.space) # needed for general methods

Base.eltype(::Projection{<:VectorSpace,S}) where {S<:Number} = S
Base.eltype(::Type{<:Projection{<:VectorSpace,S}}) where {S<:Number} = S
_coeftype(A::Projection, s::VectorSpace) = _coeftype(A, s, eltype(A))
_coeftype(A::Projection, ::VectorSpace, ::Type{T}) where {T} = promote_type(eltype(A), T)
_coeftype(A::Projection{<:SequenceSpace}, s::SequenceSpace, ::Type{T}) where {T} =
    symmetry(s) == symmetry(A.space) ? promote_type(eltype(A), T) : _symtype(symmetry(A.space), _symtype(symmetry(s), promote_type(eltype(A), T)))
_coeftype(A::Projection{<:NoSymSpace}, ::NoSymSpace, ::Type{T}) where {T} = promote_type(eltype(A), T)

IntervalArithmetic.interval(::Type{T}, P::Projection) where {T<:IntervalArithmetic.NumTypes} = Projection(IntervalArithmetic.interval(T, P.space), Interval{T})
IntervalArithmetic.interval(P::Projection) = Projection(interval(P.space), Interval{IntervalArithmetic.promote_numtype(eltype(P), eltype(P))})
# IntervalArithmetic._infer_numtype(P::Projection) = numtype(eltype(P))
# function IntervalArithmetic._interval_infsup(::Type{T}, P₁::Projection, P₂::Projection, d::IntervalArithmetic.Decoration) where {T<:IntervalArithmetic.NumTypes}
#     @assert P₁.space == P₂.space
#     return Projection(IntervalArithmetic._interval_infsup(T, P₁.space, P₂.space, d), Interval{T})
# end

# materializing methods

#- action

Base.:*(P::Projection, a::Sequence) = project(a, P.space, _coeftype(P, space(a), eltype(a)))
Base.:*(P::Projection, a::InfiniteSequence) = project(a, P.space, _coeftype(P, space(a), eltype(a)))

#- arithmetic

Base.:+(P::Projection, A::LinearOperator) = project(P, P.space, P.space, promote_type(eltype(P), eltype(A))) + A
Base.:+(A::LinearOperator, P::Projection) = A + project(P, P.space, P.space, promote_type(eltype(P), eltype(A)))
Base.:-(P::Projection, A::LinearOperator) = project(P, P.space, P.space, promote_type(eltype(P), eltype(A))) - A
Base.:-(A::LinearOperator, P::Projection) = A - project(P, P.space, P.space, promote_type(eltype(P), eltype(A)))

Base.:∘(P₁::Projection, P₂::Projection) = Projection(intersect(P₁.space, P₂.space))
Base.:*(P₁::Projection, P₂::Projection) = P₁ ∘ P₂ # needed to resolve method ambiguity

Base.:*(A::LinearOperator, P::Projection) = project(A, P.space, codomain(A), _coeftype(A, P.space, eltype(P))) # needed to resolve method ambiguity
Base.:*(P::Projection, A::LinearOperator) = project(A, domain(A), P.space, _coeftype(P, codomain(A), eltype(A))) # needed to resolve method ambiguity

_proj(A::AbstractLinearOperator, domain::VectorSpace, P::Projection) = project(A, domain, P.space, _coeftype(P, codomain(A, domain), _coeftype(A, domain, eltype(P))))
_proj(A::AbstractLinearOperator, ::UndefSpace, P::Projection) = ComposedOperator(P, A)
_proj(A::AbstractLinearOperator, P::Projection, codomain::VectorSpace) = project(A, P.space, codomain, _coeftype(A, P.space, eltype(P)))
_proj(A::AbstractLinearOperator, P::Projection, ::UndefSpace) = ComposedOperator(A, P)

#- also trigger materilization

const _ProjSummand = Union{Projection,Negate{<:Projection}}
const _ProjLike = Union{_ProjSummand,Add{<:_ProjSummand,<:_ProjSummand}}

Base.:*(P::_ProjLike, A::AbstractLinearOperator) = _ldistribute(P, A)
Base.:*(A::AbstractLinearOperator, P::_ProjLike) = _rdistribute(A, P)
Base.:*(P::_ProjLike, Q::_ProjLike) = _ldistribute(P, Q) # distribute the left operand until `_ldistribute(P::Projection, Q::_ProjLike)`
Base.:*(P::_ProjLike, A::LinearOperator) = _ldistribute(P, A)
Base.:*(A::LinearOperator, P::_ProjLike) = _rdistribute(A, P)

_ldistribute(P::Projection, Q::_ProjLike) = _rdistribute(P, Q)

_ldistribute(P::Add, A::AbstractLinearOperator) = P.A * A + P.B * A
_ldistribute(P::Negate{<:Projection}, A::AbstractLinearOperator) = -(P.A * A)
_ldistribute(P::Projection, A::AbstractLinearOperator) = _proj(A, domain(A, P.space), P)

_rdistribute(A::AbstractLinearOperator, P::Add) = A * P.A + A * P.B
_rdistribute(A::AbstractLinearOperator, P::Negate{<:Projection}) = -(A * P.A)
_rdistribute(A::AbstractLinearOperator, P::Projection) = _proj(A, P, codomain(A, P.space))



#

"""
    project(a::AbstractSequence, space_dest::VectorSpace, ::Type{T}=eltype(a))

Represent `a` as a [`Sequence`](@ref) in `space_dest`.

See also: [`project!`](@ref).
"""
project(a::AbstractSequence, space_dest::VectorSpace, ::Type{T}=_coeftype(Projection(space_dest, eltype(a)), space(a), eltype(a))) where {T} = project!(zeros(T, space_dest), a)

"""
    project!(c::Sequence, a::Sequence)

Represent `a` as a [`Sequence`](@ref) in `space(c)`. The result is stored in `c`
by overwriting it.

See also: [`project`](@ref).
"""
function project!(c::Sequence, a::Sequence)
    psc, psa = _promote_space(space(c), space(a))
    _iscompatible(psc, psa) || return throw(ArgumentError("spaces must be compatible: c has space $(space(c)), a has space $(space(a))"))
    coefficients(c) .= zero(eltype(c))
    _project!(Sequence(psc, coefficients(c)), Sequence(psa, coefficients(a)))
    return c
end

"""
    project(a::Sequence, ::ScalarSpace, codomain_dest::VectorSpace, ::Type{T}=eltype(a))

Represent `a` as a [`LinearOperator`](@ref) from `ScalarSpace` to `codomain_dest`.

See also: [`project!`](@ref).
"""
project(a::Sequence, domain_dest::ScalarSpace, codomain_dest::VectorSpace, ::Type{T}=eltype(a)) where {T} =
    project!(zeros(T, domain_dest, codomain_dest), a)

"""
    project!(C::LinearOperator{ScalarSpace,<:VectorSpace}, a::Sequence)

Represent `a` as a [`LinearOperator`](@ref) from `ScalarSpace` to `codomain(C)`.
The result is stored in `C` by overwriting it.

See also: [`project`](@ref).
"""
function project!(C::LinearOperator{ScalarSpace,<:VectorSpace}, a::Sequence)
    project!(Sequence(codomain(C), vec(coefficients(C))), a)
    return C
end

_project!(c::Sequence, a::Sequence) = _radd!(c, a)

#

"""
    project(A::AbstractLinearOperator, domain_dest::VectorSpace, codomain_dest::VectorSpace, ::Type{T}=eltype(A))

Represent `A` as a [`LinearOperator`](@ref) from `domain_dest` to `codomain_dest`.

See also: [`project!`](@ref).
"""
project(A::AbstractLinearOperator, domain_dest::VectorSpace, codomain_dest::VectorSpace, ::Type{T}=_coeftype(Projection(codomain_dest), codomain(A, domain_dest), _coeftype(A, domain_dest))) where {T} =
    project!(zeros(T, domain_dest, codomain_dest), A)

"""
    project!(C::LinearOperator, A::AbstractLinearOperator)

Represent `A` as a [`LinearOperator`](@ref) from `domain(C)` to `codomain(C)`.
The result is stored in `C` by overwriting it.

See also: [`project`](@ref).
"""
function project!(C::LinearOperator, A::AbstractLinearOperator)
    domC = domain(C)
    pcodomC = codomain(C)
    codomA = codomain(A, domC)
    if codomA isa UndefSpace
        # the compatibility of the truncations is checked through the domain of `A` instead,
        # unless it is undefined as well
        domA = domain(A, pcodomC)
        domA isa UndefSpace || _iscompatible(_promote_space(domC, domA)...) || return throw(ArgumentError("spaces must be compatible"))
    else
        pcodomC, pcodomA = _promote_space(pcodomC, codomA)
        _iscompatible(pcodomC, pcodomA) || return throw(ArgumentError("spaces must be compatible"))
    end
    coefficients(C) .= zero(eltype(C))
    _project!(LinearOperator(domC, pcodomC, coefficients(C)), A)
    return C
end
function project!(C::LinearOperator, A::LinearOperator)
    pdomC, pdomA = _promote_space(domain(C), domain(A))
    pcodomC, pcodomA = _promote_space(codomain(C), codomain(A))
    _iscompatible(pdomC, pdomA) & _iscompatible(pcodomC, pcodomA) || return throw(ArgumentError("spaces must be compatible"))
    coefficients(C) .= zero(eltype(C))
    _project!(LinearOperator(pdomC, pcodomC, coefficients(C)), LinearOperator(pdomA, pcodomA, coefficients(A)))
    return C
end

project!(C::LinearOperator, J::UniformScaling) = project!(C, UniformScalingOperator(J))

# isomorphism concept between `ScalarSpace` and `SequenceSpace`
# the logic is a promotion system

_promote_space(s₁::VectorSpace, s₂::VectorSpace) = (s₁, s₂)
_promote_space(s::SequenceSpace, ::ScalarSpace) = (s, _zero_space(s))
_promote_space(::ScalarSpace, s::SequenceSpace) = (_zero_space(s), s)
function _promote_space(s₁::CartesianPower, s₂::CartesianPower)
    nspaces(s₁) == nspaces(s₂) || return (s₁, s₂)
    u, v = _promote_space(space(s₁), space(s₂))
    return CartesianPower(u, nspaces(s₁)), CartesianPower(v, nspaces(s₂))
end
function _promote_space(s₁::CartesianProduct{<:NTuple{N,VectorSpace}}, s₂::CartesianProduct{<:NTuple{N,VectorSpace}}) where {N}
    u, v = __promote_space((), (), spaces(s₁), spaces(s₂))
    return CartesianProduct(u), CartesianProduct(v)
end
function _promote_space(s₁::CartesianProduct{<:NTuple{N,VectorSpace}}, s₂::CartesianPower) where {N}
    N == nspaces(s₂) || return (s₁, s₂)
    u, v = __promote_space((), (), spaces(s₁), space(s₂))
    return CartesianProduct(u), CartesianProduct(v)
end
function _promote_space(s₁::CartesianPower, s₂::CartesianProduct{<:NTuple{N,VectorSpace}}) where {N}
    nspaces(s₁) == N || return (s₁, s₂)
    u, v = __promote_space((), (), space(s₁), spaces(s₂))
    return CartesianProduct(u), CartesianProduct(v)
end

function __promote_space(t1::Tuple, t2::Tuple, s1::NTuple{N,VectorSpace}, s2::NTuple{N,VectorSpace}) where {N}
    u, v = _promote_space(first(s1), first(s2))
    return __promote_space((t1..., u), (t2..., v), Base.tail(s1), Base.tail(s2))
end
function __promote_space(t1::Tuple, t2::Tuple, s1::Tuple{VectorSpace}, s2::Tuple{VectorSpace})
    u, v = _promote_space(first(s1), first(s2))
    return (t1..., u), (t2..., v)
end
function __promote_space(t1::Tuple, t2::Tuple, s1::NTuple{N,VectorSpace}, s2::VectorSpace) where {N}
    u, v = _promote_space(first(s1), s2)
    return __promote_space((t1..., u), (t2..., v), Base.tail(s1), s2)
end
function __promote_space(t1::Tuple, t2::Tuple, s1::Tuple{VectorSpace}, s2::VectorSpace)
    u, v = _promote_space(first(s1), s2)
    return (t1..., u), (t2..., v)
end
function __promote_space(t1::Tuple, t2::Tuple, s1::VectorSpace, s2::NTuple{N,VectorSpace}) where {N}
    u, v = _promote_space(s1, first(s2))
    return __promote_space((t1..., u), (t2..., v), s1, Base.tail(s2))
end
function __promote_space(t1::Tuple, t2::Tuple, s1::VectorSpace, s2::Tuple{VectorSpace})
    u, v = _promote_space(s1, first(s2))
    return (t1..., u), (t2..., v)
end

_zero_space(s::TensorSpace) = TensorSpace(map(_zero_space, spaces(s)))
_zero_space(::Taylor) = Taylor(0)
_zero_space(s::Fourier) = Fourier(0, frequency(s))
_zero_space(::Chebyshev) = Chebyshev(0)
_zero_space(s::SymmetricSpace) = SymmetricSpace(_zero_space(desymmetrize(s)), _image_symmetry(+, desymmetrize(s), symmetry(s)))

"""
    project(A::LinearOperator{ScalarSpace,<:VectorSpace}, space_dest::VectorSpace, ::Type{T}=eltype(A))

Represent `A` as a [`Sequence`](@ref) in `space_dest`.

See also: [`project!`](@ref).
"""
project(A::LinearOperator{ScalarSpace,<:VectorSpace}, space_dest::VectorSpace, ::Type{T}=eltype(A)) where {T} =
    project!(zeros(T, space_dest), A)

"""
    project!(c::Sequence, A::LinearOperator{ScalarSpace,<:VectorSpace})

Represent `A` as a [`Sequence`](@ref) in `space(c)`. The result is stored in `c`
by overwriting it.

See also: [`project`](@ref).
"""
function project!(c::Sequence, A::LinearOperator{ScalarSpace,<:VectorSpace})
    project!(LinearOperator(domain(A), space(c), reshape(coefficients(c), :, 1)), A)
    return c
end



#

function _project!(C::LinearOperator, A::AbstractLinearOperator)
    for j ∈ indices(domain(C)), i ∈ indices(codomain(C))
        C[i,j] = getcoefficient(A, (codomain(C), i), (domain(C), j), eltype(C))
    end
    return C
end
function _project!(C::LinearOperator, A::AbstractDiagonalOperator)
    dom, codom = domain(C), codomain(C)
    _has_symmetry(dom, codom) || return throw(ArgumentError("a diagonal operator is only projected between spaces carrying the same symmetry"))
    for i ∈ indices(dom ∩ codom)
        C[i,i] = getcoefficient(A, (codom, i), (dom, i), eltype(C))
    end
    return C
end

_project!(C::LinearOperator, A::LinearOperator) = _radd!(C, A)

_project!(A::LinearOperator, P::Projection) = radd!(A, project(UniformScalingOperator(one(eltype(P))), P.space, P.space, eltype(A)))

_project!(A::LinearOperator, J::UniformScalingOperator) = radd!(A, J)
_project!(A::LinearOperator, J::UniformScaling) = _project!(A, UniformScalingOperator(J))

_project!(A::LinearOperator, B::Add) = add!(A, B.A, B.B)
_project!(A::LinearOperator, B::Negate) = rsub!(A, B.A)
_project!(A::LinearOperator, B::ComposedOperator) = mul!(A, B.outer, B.inner, exact(true), exact(false))



#

function Base.:*(P::Projection{<:CartesianSpace}, v::Vector)
    nspaces(P.space) == length(v) || return throw(DimensionMismatch("projection space has $(nspaces(P.space)) spaces, vector has $(length(v)) blocks"))
    u = [Projection(P.space[i], eltype(P)) * vᵢ for (i, vᵢ) ∈ enumerate(v)]
    return Sequence(P.space, vec(mapreduce(coefficients, vcat, u)))
end

Base.:*(P::Projection{<:CartesianSpace}, v::LinearAlgebra.Diagonal) = P * Matrix(v)
Base.:*(v::LinearAlgebra.Diagonal, P::Projection{<:CartesianSpace}) = Matrix(v) * P

function Base.:*(P::Projection{<:CartesianSpace}, v::Matrix)
    nspaces(P.space) == size(v, 1) || return throw(DimensionMismatch("projection space has $(nspaces(P.space)) spaces, matrix has $(size(v, 1)) rows"))
    doms = [_lazy_domain(v[i,j], P.space[i]) for i ∈ axes(v, 1), j ∈ axes(v, 2)]
    any(sᵢ -> sᵢ isa UndefSpace, doms) &&
        return [Projection(P.space[i], eltype(P)) * v[i,j] for i ∈ axes(v, 1), j ∈ axes(v, 2)]
    dom = CartesianProduct([reduce(_union, view(doms, :, j)) for j ∈ axes(v, 2)]...)
    CoefType = reduce(promote_type, [_lazy_coeftype(v[i,j], doms[i,j], eltype(P)) for i ∈ axes(v, 1), j ∈ axes(v, 2)])
    C = zeros(CoefType, dom, P.space)
    @inbounds for j ∈ axes(v, 2), i ∈ axes(v, 1)
        _project_block!(component(C, i, j), v[i,j])
    end
    return C
end
_lazy_domain(A, s::VectorSpace) = domain(A, s)
_lazy_domain(x::Union{Number,UniformScaling}, s::VectorSpace) = domain(UniformScalingOperator(x), s)
_lazy_domain(::AbstractMatrix, ::VectorSpace) = UndefSpace()

function Base.:*(v::Matrix, P::Projection{<:CartesianSpace})
    nspaces(P.space) == size(v, 2) || return throw(DimensionMismatch("projection space has $(nspaces(P.space)) spaces, matrix has $(size(v, 2)) columns"))
    codoms = [_lazy_codomain(v[i,j], P.space[j]) for i ∈ axes(v, 1), j ∈ axes(v, 2)]
    any(sᵢ -> sᵢ isa UndefSpace, codoms) &&
        return [v[i,j] * Projection(P.space[j], eltype(P)) for i ∈ axes(v, 1), j ∈ axes(v, 2)]
    codom = CartesianProduct([reduce(union, view(codoms, i, :)) for i ∈ axes(v, 1)]...)
    CoefType = reduce(promote_type, [_lazy_coeftype(v[i,j], P.space[j], eltype(P)) for i ∈ axes(v, 1), j ∈ axes(v, 2)])
    C = zeros(CoefType, P.space, codom)
    @inbounds for j ∈ axes(v, 2), i ∈ axes(v, 1)
        _project_block!(component(C, i, j), v[i,j])
    end
    return C
end
_lazy_codomain(A, s::VectorSpace) = codomain(A, s)
_lazy_codomain(x::Union{Number,UniformScaling}, s::VectorSpace) = codomain(UniformScalingOperator(x), s)
function _lazy_codomain(v::AbstractMatrix, s::CartesianSpace)
    codoms = [_lazy_codomain(v[i,j], s[j]) for i ∈ axes(v, 1), j ∈ axes(v, 2)]
    any(sᵢ -> sᵢ isa UndefSpace, codoms) && return UndefSpace()
    return CartesianProduct([reduce(union, view(codoms, i, :)) for i ∈ axes(v, 1)]...)
end

_lazy_coeftype(A, s::VectorSpace, ::Type{T}) where {T} = _coeftype(A, s, T)
_lazy_coeftype(x::Union{Number,UniformScaling}, s::VectorSpace, ::Type{T}) where {T} = _coeftype(UniformScalingOperator(x), s, T)
_lazy_coeftype(v::AbstractMatrix, s::CartesianSpace, ::Type{T}) where {T} =
    reduce(promote_type, [_lazy_coeftype(v[i,j], s[j], T) for i ∈ axes(v, 1), j ∈ axes(v, 2)])

_project_block!(C::LinearOperator, A) = project!(C, A)
_project_block!(C::LinearOperator, x::Union{Number,UniformScaling}) = project!(C, UniformScalingOperator(x))
function _project_block!(C::LinearOperator, v::AbstractMatrix)
    @inbounds for j ∈ axes(v, 2), i ∈ axes(v, 1)
        _project_block!(component(C, i, j), v[i,j])
    end
    return C
end





#

function project!(c::Sequence, a::InfiniteSequence)
    project!(c, sequence(a))
    X = banachspace(a)
    ord_a = order(a)
    space_c = space(c)
    CoefType = eltype(c)
    fe = finite_error(a)
    te = tail_error(a)
    tote = total_error(a)
    in_finite_bound = min(fe, tote)
    in_tail_bound   = min(te, tote)
    @inbounds for (k, w_k) ∈ zip(indices(space_c), _weights(X, space_c))
        if any(abs.(k) .> ord_a)
            c[k] = _envelope_box(CoefType, _coefficient_bound(X, in_tail_bound, w_k))
        elseif !_safe_iszero(in_finite_bound)
            c[k] += _envelope_box(CoefType, _coefficient_bound(X, in_finite_bound, w_k))
        end
    end
    return c
end

#

function recenter(a::InfiniteSequence, space_dest::SequenceSpace)
    seq = sequence(a)
    X = banachspace(a)
    space_a = space(a)
    _iscompatible(space_a, space_dest) || return throw(ArgumentError("spaces must be compatible: a has space $space_a, the destination is $space_dest"))
    # the order of `space_dest` with the symmetry of `a` (coefficients beyond it are in the tail)
    space_b = oforder(space_a, order(space_dest))
    b = project(seq, space_b)
    dspace_a, dspace_b = desymmetrize(space_a), desymmetrize(space_b)
    lost_tail = project(seq, dspace_a)
    coefficients(view(lost_tail, dspace_a ∩ dspace_b)) .= zero(eltype(lost_tail))
    fe, te, tote = finite_error(a), tail_error(a), total_error(a)
    both = min(fe + te, tote)
    new_finite = ifelse(issubset(dspace_b, dspace_a), fe, both)
    new_tail   = ifelse(issubset(dspace_a, dspace_b), te, both) + norm(lost_tail, X)
    new_total  = tote + norm(lost_tail, X)
    c = project(b, space_dest)
    # when `space_dest` has the symmetry of `a`, or a weaker one, the coefficients are copied
    _has_weaker_symmetry(space_dest, space_b) && return _infinite_sequence(c, new_finite, new_tail, new_total, X)
    # otherwise, the part of `b` without the symmetry of `space_dest` must be accounted for
    dspace_dest = desymmetrize(space_dest)
    lost_finite = norm(project(b, dspace_dest) - project(c, dspace_dest), X)
    return _infinite_sequence(c, new_finite + lost_finite, new_tail, new_total + lost_finite, X)
end

recenter(a::Sequence, space_dest::SequenceSpace) = project(a, space_dest)





# # tail

# tail(a::Sequence, order) = tail!(copy(a), order)

# _tail_order_getindex(order::Number, i) = order

# _tail_order_getindex(order, i) = order[i]

# function tail!(a::Sequence{<:CartesianSpace}, order)
#     for i ∈ 1:nspaces(space(a))
#         tail!(component(a, i), _tail_order_getindex(order, i))
#     end
#     return a
# end

# function tail!(a::Sequence{ScalarSpace}, order)
#     if order ≥ 0
#         a[1] = zero(eltype(a))
#     end
#     return a
# end

# function tail!(a::Sequence{<:TensorSpace}, order)
#     for α ∈ indices(space(a))
#         if all(abs.(α) .≤ order)
#             a[α] = zero(eltype(a))
#         end
#     end
#     return a
# end

# function tail!(a::Sequence{<:BaseSpace}, order)
#     for α ∈ indices(space(a))
#         if abs(α) ≤ order
#             a[α] = zero(eltype(a))
#         end
#     end
#     return a
# end
