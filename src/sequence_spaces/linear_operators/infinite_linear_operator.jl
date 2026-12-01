"""
    InfiniteLinearOperator{T<:AbstractLinearOperator,R<:Real,U<:BanachSpace,V<:BanachSpace} <: AbstractLinearOperator

Linear operator between two Banach spaces, known up to an error.

The Banach space of a [`ScalarSpace`](@ref) is `Ell1()`.

Fields:
- `operator :: T`
- `total_error :: R`
- `domain_banachspace :: U`
- `codomain_banachspace :: V`

Constructors:
- `InfiniteLinearOperator(operator, domain_banachspace, codomain_banachspace; total_error)`
- `InfiniteLinearOperator(operator, banachspace; total_error)`: same Banach space for the domain and the codomain.

Without `total_error`, the error is zero.

See also: [`InfiniteSequence`](@ref).

# Example

```jldoctest
julia> a = Sequence(Taylor(1), [1.0, 0.5]);

julia> InfiniteLinearOperator(Multiplication(a), Ell1(); total_error = 0.25)
Multiplication{Sequence{Taylor, Vector{Float64}}}(Sequence(Taylor(1), [1.0, 0.5]))
Error: 0.25
Banach spaces: ℓ¹() → ℓ¹()
```
"""
struct InfiniteLinearOperator{T<:AbstractLinearOperator,R<:Real,U<:BanachSpace,V<:BanachSpace} <: AbstractLinearOperator
    operator :: T
    total_error :: R
    domain_banachspace :: U
    codomain_banachspace :: V
    global _unsafe_infinite_linear_operator(operator::T, total_error::R, domain_banachspace::U, codomain_banachspace::V) where {T<:AbstractLinearOperator,R<:Real,U<:BanachSpace,V<:BanachSpace} =
        new{T,R,U,V}(operator, total_error, domain_banachspace, codomain_banachspace)
end

function _infinite_linear_operator(operator::AbstractLinearOperator, total_error::Real, domain_banachspace::BanachSpace, codomain_banachspace::BanachSpace)
    inf(total_error) ≥ 0 || return throw(ArgumentError("error must be non-negative"))
    return _unsafe_infinite_linear_operator(operator, total_error, domain_banachspace, codomain_banachspace)
end
# as `InfiniteSequence`: the spaces of a `LinearOperator` are known, and checked against the Banach spaces
function _infinite_linear_operator(operator::LinearOperator, total_error::Real, domain_banachspace::BanachSpace, codomain_banachspace::BanachSpace)
    _iscompatbanachspace(domain(operator), domain_banachspace) & _iscompatbanachspace(codomain(operator), codomain_banachspace) ||
        return throw(ArgumentError("invalid norms for the operator"))
    inf(total_error) ≥ 0 || return throw(ArgumentError("error must be non-negative"))
    return _unsafe_infinite_linear_operator(operator, total_error, domain_banachspace, codomain_banachspace)
end

function InfiniteLinearOperator(operator::AbstractLinearOperator, domain_banachspace::BanachSpace, codomain_banachspace::BanachSpace; total_error::Union{Real,Nothing} = nothing)
    total_error !== nothing && return _infinite_linear_operator(operator, total_error, domain_banachspace, codomain_banachspace)
    return _infinite_linear_operator(operator, zero(real(eltype(operator))), domain_banachspace, codomain_banachspace)
end

InfiniteLinearOperator(operator::AbstractLinearOperator, banachspace::BanachSpace; total_error::Union{Real,Nothing} = nothing) =
    InfiniteLinearOperator(operator, banachspace, banachspace; total_error = total_error)

operator(A::InfiniteLinearOperator) = A.operator
total_error(A::InfiniteLinearOperator) = A.total_error
domain_banachspace(A::InfiniteLinearOperator) = A.domain_banachspace
codomain_banachspace(A::InfiniteLinearOperator) = A.codomain_banachspace

domain(A::InfiniteLinearOperator) = domain(operator(A))
domain(A::InfiniteLinearOperator, s::VectorSpace) = domain(operator(A), s)
domain(A::InfiniteLinearOperator, s::UndefSpace) = domain(operator(A), s) # needed to resolve method ambiguity
codomain(A::InfiniteLinearOperator) = codomain(operator(A))
codomain(A::InfiniteLinearOperator, s::VectorSpace) = codomain(operator(A), s)
codomain(A::InfiniteLinearOperator, s::UndefSpace) = codomain(operator(A), s) # needed to resolve method ambiguity

_coeftype(A::InfiniteLinearOperator, s::VectorSpace, ::Type{T}) where {T} = _coeftype(operator(A), s, T)

# utilities

IntervalArithmetic.interval(::Type{T}, A::InfiniteLinearOperator) where {T<:IntervalArithmetic.NumTypes} =
    _infinite_linear_operator(interval(T, operator(A)), interval(T, total_error(A)), interval(T, domain_banachspace(A)), interval(T, codomain_banachspace(A)))
IntervalArithmetic.interval(A::InfiniteLinearOperator) =
    _infinite_linear_operator(interval(operator(A)), interval(total_error(A)), interval(domain_banachspace(A)), interval(codomain_banachspace(A)))

# norm

"""
    opnorm(A::InfiniteLinearOperator)

Compute an upper bound of the operator norm of `A`, from `domain_banachspace(A)`
to `codomain_banachspace(A)`: the operator norm of `operator(A)` plus
`total_error(A)`.
"""
opnorm(A::InfiniteLinearOperator) = opnorm(operator(A), domain_banachspace(A), codomain_banachspace(A)) + total_error(A)

# as `norm(::InfiniteSequence, ::BanachSpace)`: from a smaller Banach space, into a larger one
function opnorm(A::InfiniteLinearOperator, X::BanachSpace, Y::BanachSpace)
    (X == domain_banachspace(A)) & (Y == codomain_banachspace(A)) && return opnorm(A)
    _issubspace(X, domain_banachspace(A)) & _issubspace(codomain_banachspace(A), Y) ||
        return throw(DomainError((X, Y), "X cannot be a larger Banach space, and Y a smaller Banach space, than the ones associated to A"))
    return min(opnorm(operator(A), X, Y) + total_error(A), opnorm(A))
end

# arithmetic

Base.:+(A::InfiniteLinearOperator) = A
Base.:-(A::InfiniteLinearOperator) =
    _infinite_linear_operator(-operator(A), total_error(A), domain_banachspace(A), codomain_banachspace(A))

Base.:*(a::Number, A::InfiniteLinearOperator) =
    _infinite_linear_operator(a * operator(A), abs(a) * total_error(A), domain_banachspace(A), codomain_banachspace(A))
Base.:*(A::InfiniteLinearOperator, a::Number) =
    _infinite_linear_operator(operator(A) * a, total_error(A) * abs(a), domain_banachspace(A), codomain_banachspace(A))

for f ∈ (:+, :-)
    @eval begin
        function Base.$f(A::InfiniteLinearOperator, B::InfiniteLinearOperator)
            X = domain_banachspace(A) ∩ domain_banachspace(B)
            Y = codomain_banachspace(A) ∪ codomain_banachspace(B)
            return _infinite_linear_operator($f(operator(A), operator(B)), total_error(A) + total_error(B), X, Y)
        end
        Base.$f(A::InfiniteLinearOperator, B::AbstractLinearOperator) =
            $f(A, _infinite_linear_operator(B, zero(total_error(A)), domain_banachspace(A), codomain_banachspace(A)))
        Base.$f(A::AbstractLinearOperator, B::InfiniteLinearOperator) =
            $f(_infinite_linear_operator(A, zero(total_error(B)), domain_banachspace(B), codomain_banachspace(B)), B)
    end
end

# (A + E_A)(B + E_B) = A B + A E_B + E_A B + E_A E_B
function Base.:*(A::InfiniteLinearOperator, B::InfiniteLinearOperator)
    domain_banachspace(A) == codomain_banachspace(B) ||
        return throw(ArgumentError("Banach spaces must be equal: A is from $(domain_banachspace(A)), B is to $(codomain_banachspace(B))"))
    e_A, e_B = total_error(A), total_error(B)
    n_A = opnorm(operator(A), domain_banachspace(A), codomain_banachspace(A))
    n_B = opnorm(operator(B), domain_banachspace(B), codomain_banachspace(B))
    e = n_A * e_B + e_A * n_B + e_A * e_B
    return _infinite_linear_operator(operator(A) * operator(B), e, domain_banachspace(B), codomain_banachspace(A))
end

# action

# (A + E)(b + e) = A b + A e + E (b + e), `E (b + e)` may lie on any index, `A e` has no tail
function Base.:*(A::InfiniteLinearOperator, b::InfiniteSequence)
    domain_banachspace(A) == banachspace(b) ||
        return throw(ArgumentError("Banach spaces must be equal: A is from $(domain_banachspace(A)), b is in $(banachspace(b))"))
    e = opnorm(operator(A), domain_banachspace(A), codomain_banachspace(A)) * total_error(b) + total_error(A) * norm(b)
    return _enclose(operator(A) * sequence(b), e, e, e, codomain_banachspace(A))
end
function Base.:*(A::InfiniteLinearOperator{<:LinearOperator}, b::InfiniteSequence)
    domain_banachspace(A) == banachspace(b) ||
        return throw(ArgumentError("Banach spaces must be equal: A is from $(domain_banachspace(A)), b is in $(banachspace(b))"))
    e_A = opnorm(operator(A), domain_banachspace(A), codomain_banachspace(A)) * total_error(b)
    e_E = total_error(A) * norm(b)
    return _enclose(operator(A) * sequence(b), e_A + e_E, e_E, e_A + e_E, codomain_banachspace(A))
end

function Base.:*(A::InfiniteLinearOperator, b::Sequence)
    e_E = total_error(A) * norm(b, domain_banachspace(A))
    return _enclose(operator(A) * b, e_E, e_E, e_E, codomain_banachspace(A))
end


# projection

function project!(C::LinearOperator, A::InfiniteLinearOperator)
    project!(C, operator(A))
    e = total_error(A)
    _safe_iszero(e) && return C
    Y = codomain_banachspace(A)
    CoefType = eltype(C)
    C_ = coefficients(C)
    w_codomain = collect(_weights(Y, codomain(C)))
    @inbounds for (j, w_j) ∈ enumerate(_weights(domain_banachspace(A), domain(C)))
        column_bound = e * w_j
        for (i, w_i) ∈ enumerate(w_codomain)
            C_[i,j] += _envelope_box(CoefType, _coefficient_bound(Y, column_bound, w_i))
        end
    end
    return C
end

Base.:*(P::_ProjLike, A::InfiniteLinearOperator) = ComposedOperator(P, A)
Base.:*(A::InfiniteLinearOperator, P::_ProjLike) = ComposedOperator(A, P)
Base.:*(K::LinearOperator, A::InfiniteLinearOperator) = ComposedOperator(K, A)
Base.:*(A::InfiniteLinearOperator, K::LinearOperator) = ComposedOperator(A, K)

# show

function Base.show(io::IO, ::MIME"text/plain", A::InfiniteLinearOperator)
    show(io, MIME"text/plain"(), operator(A))
    println(io, "\nError: ", total_error(A))
    return print(io, "Banach spaces: ", _prettystring(domain_banachspace(A)), " → ", _prettystring(codomain_banachspace(A)))
end

Base.show(io::IO, A::InfiniteLinearOperator) =
    print(io, "InfiniteLinearOperator(", operator(A), ", ", domain_banachspace(A), ", ", codomain_banachspace(A), "; total_error = ", total_error(A), ")")
