(S::AbstractLinearOperator)(b::AbstractSequence) = *(S, b)
function Base.:*(A::AbstractLinearOperator, b::Sequence)
    space_b = space(b)
    codomain(A, space_b) isa UndefSpace && return throw(ArgumentError("the codomain of the operator over $space_b is undefined: the result cannot be represented as a sequence, truncate it with a projection first, e.g. `Projection(codomain) * A * b`"))
    return (A * Projection(space_b, eltype(b))) * b
end
# Base.:*(S::AbstractLinearOperator, b::Sequence) = (S * Projection(space(b))) * b # each operator should provide their own method
Base.:*(J::UniformScalingOperator, b::Sequence) = J.λ * b
Base.:*(J::UniformScalingOperator, b::InfiniteSequence) = J.λ * b
Base.:*(J::UniformScaling, b::AbstractSequence) = UniformScalingOperator(J) * b
Base.:*(A::Add, b::Sequence) = A.A * b + A.B * b
Base.:*(A::Add, b::InfiniteSequence) = A.A * b + A.B * b
Base.:*(A::Negate, b::Sequence) = -(A.A * b)
Base.:*(A::Negate, b::InfiniteSequence) = -(A.A * b)
Base.:*(A::ComposedOperator, b::Sequence) = A.outer * (A.inner * b)
Base.:*(A::ComposedOperator, b::InfiniteSequence) = A.outer * (A.inner * b)





function mul!(c::Sequence, S::AbstractLinearOperator, a::Sequence, α::Number, β::Number)
    b = S * a
    coefficients(b) .*= α
    coefficients(c) .*= β
    radd!(c, b)
    return c
end

function mul!(c::Sequence, A::LinearOperator, b::Sequence, α::Number, β::Number)
    pdomA, psb  = _promote_space(domain(A), space(b))
    psc, pcodomA = _promote_space(space(c), codomain(A))
    _iscompatible(psc, pcodomA) & _iscompatible(psb, pdomA) || return throw(ArgumentError("spaces must be compatible"))
    _has_symmetry(pdomA, psb) || return mul!(c, A, project(b, pdomA), α, β)
    _has_symmetry(pcodomA, psc) || return mul!(c, project(A, pdomA, psc), b, α, β)
    _mul!(Sequence(psc, coefficients(c)), LinearOperator(pdomA, pcodomA, coefficients(A)), Sequence(psb, coefficients(b)), α, β)
    return c
end





# methods for `LinearOperator`

function Base.:*(A::LinearOperator, b::Sequence)
    pdomA, psb = _promote_space(domain(A), space(b))
    _iscompatible(pdomA, psb) || return throw(ArgumentError("spaces must be compatible: A has domain $(domain(A)), b has space $(space(b))"))
    _has_symmetry(pdomA, psb) || return A * project(b, pdomA)
    c = zeros(promote_type(eltype(A), eltype(b)), codomain(A))
    _mul!(c, LinearOperator(pdomA, codomain(A), coefficients(A)), Sequence(psb, coefficients(b)), exact(true), exact(false))
    return c
end

function Base.:*(A::LinearOperator, b::InfiniteSequence)
    X = banachspace(b)
    e = opnorm(A, X) * total_error(b)
    return _enclose(A * sequence(b), e, zero(e), e, X)
end

_enclose(c::Sequence{<:SequenceSpace}, finite_error::Real, tail_error::Real, total_error::Real, X::BanachSpace) =
    _infinite_sequence(c, finite_error, tail_error, total_error, X)
_enclose(c::Sequence{ScalarSpace}, ::Real, ::Real, total_error::Real, ::BanachSpace) =
    Sequence(space(c), [interval(c[1], total_error; format = :midpoint)])
_enclose(c::InfiniteSequence, finite_error::Real, tail_error::Real, total_error::Real, X::BanachSpace) =
    c + _infinite_sequence(zero(sequence(c)), finite_error, tail_error, total_error, X)

mul!(c::Sequence, A::LinearOperator, b::AbstractSequence, α::Number, β::Number) =
    mul!(c, A, project(b, domain(A)), α, β)

function _mul!(c::Sequence, A::LinearOperator, b::Sequence, α::Number, β::Number)
    domain_A, codomain_A = domain(A), codomain(A)
    space_b = space(b)
    space_c = space(c)
    if domain_A == space_b
        if codomain_A == space_c
            mul!(coefficients(c), coefficients(A), coefficients(b), α, β)
        else
            if iszero(β)
                coefficients(c) .= zero(eltype(c))
            elseif !isone(β)
                coefficients(c) .*= β
            end
            inds_space = indices(codomain_A ∩ space_c)
            @inbounds mul!(view(c, inds_space), view(A, inds_space, :), coefficients(b), α, exact(true))
        end
    else
        inds_mult = indices(domain_A ∩ space_b)
        if codomain_A == space_c
            @inbounds mul!(coefficients(c), view(A, :, inds_mult), view(b, inds_mult), α, β)
        else
            if iszero(β)
                coefficients(c) .= zero(eltype(c))
            elseif !isone(β)
                coefficients(c) .*= β
            end
            inds_space = indices(codomain_A ∩ space_c)
            @inbounds mul!(view(c, inds_space), view(A, inds_space, inds_mult), view(b, inds_mult), α, exact(true))
        end
    end
    return c
end

function Base.:\(A::LinearOperator, b::Sequence)
    pcodomA, psb = _promote_space(codomain(A), space(b))
    _iscompatible(pcodomA, psb) || return throw(ArgumentError("spaces must be compatible: A has codomain $(codomain(A)), b has space $(space(b))"))
    return Sequence(domain(A), \(coefficients(A), coefficients(b)))
end

# Cartesian spaces

function _mul!(c::Sequence{<:CartesianSpace}, A::LinearOperator{<:CartesianSpace,<:CartesianSpace}, b::Sequence{<:CartesianSpace}, α::Number, β::Number)
    domain_A, codomain_A = domain(A), codomain(A)
    space_b = space(b)
    space_c = space(c)
    if domain_A == space_b && codomain_A == space_c
        mul!(coefficients(c), coefficients(A), coefficients(b), α, β)
    else
        m = nspaces(domain_A)
        n = nspaces(codomain_A)
        if iszero(β)
            coefficients(c) .= zero(eltype(c))
        elseif !isone(β)
            coefficients(c) .*= β
        end
        @inbounds for j ∈ 1:m
            bⱼ = component(b, j)
            @inbounds for i ∈ 1:n
                _mul!(component(c, i), component(A, i, j), bⱼ, α, exact(true))
            end
        end
    end
    return c
end

function _mul!(c::Sequence{<:CartesianSpace}, A::LinearOperator{<:VectorSpace,<:CartesianSpace}, b::Sequence{<:VectorSpace}, α::Number, β::Number)
    domain_A, codomain_A = domain(A), codomain(A)
    space_b = space(b)
    space_c = space(c)
    if domain_A == space_b && codomain_A == space_c
        mul!(coefficients(c), coefficients(A), coefficients(b), α, β)
    else
        @inbounds for i ∈ 1:nspaces(codomain_A)
            _mul!(component(c, i), component(A, i), b, α, β)
        end
    end
    return c
end

function _mul!(c::Sequence{<:VectorSpace}, A::LinearOperator{<:CartesianSpace,<:VectorSpace}, b::Sequence{<:CartesianSpace}, α::Number, β::Number)
    domain_A, codomain_A = domain(A), codomain(A)
    space_b = space(b)
    space_c = space(c)
    if domain_A == space_b
        if codomain_A == space_c
            mul!(coefficients(c), coefficients(A), coefficients(b), α, β)
        else
            if iszero(β)
                coefficients(c) .= zero(eltype(c))
            elseif !isone(β)
                coefficients(c) .*= β
            end
            inds_space = indices(codomain_A ∩ space_c)
            @inbounds mul!(view(c, inds_space), view(A, inds_space, :), coefficients(b), α, exact(true))
        end
    else
        if iszero(β)
            coefficients(c) .= zero(eltype(c))
        elseif !isone(β)
            coefficients(c) .*= β
        end
        @inbounds for j ∈ 1:nspaces(domain_A)
            _mul!(c, component(A, j), component(b, j), α, exact(true))
        end
    end
    return c
end



#

Base.:*(A::LinearOperator, b::Vector) = A * (Projection(domain(A), eltype(A)) * b)

function Base.:*(A::AbstractLinearOperator, b::Vector)
    s = CartesianProduct((_space(bᵢ) for bᵢ ∈ b)...)
    return A * (Projection(s) * b)
end
_space(s::AbstractSequence) = space(s)
_space(::Number) = ScalarSpace()
_space(b::Vector) = CartesianProduct((_space(bᵢ) for bᵢ ∈ b)...) # for nested vectors

Base.:*(A::Matrix, b::Sequence) = (A * Projection(space(b))) * b

Base.:*(A::LinearAlgebra.Diagonal, b::Sequence) = Matrix(A) * b
