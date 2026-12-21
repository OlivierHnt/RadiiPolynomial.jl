include("multiplication.jl")
    export Multiplication, sequence
include("evaluation.jl")
    export Evaluation, evaluate, evaluate!, value
include("calculus/derivative.jl")
    export Derivative, differentiate, differentiate!
include("calculus/integral.jl")
    export Integral, integrate, integrate!
include("calculus/laplacian.jl")
    export Laplacian, laplacian, laplacian!
include("scale.jl")
    export Scale, scale, scale!
include("shift.jl")
    export Shift, shift, shift!

#

for S ∈ (:UniformScalingOperator, :Evaluation, :Derivative, :Integral, :Laplacian, :Scale, :Shift)
    @eval begin
        getcoefficient(A::$S, (codom, α)::Tuple{SymmetricSpace,Any}, (dom, β)::Tuple{SymmetricSpace,Any}, ::Type{T}) where {T} =
            convert(T, _sym_getcoefficient(A, dom, codom, α, β, T))
        getcoefficient(A::$S, (codom, α)::Tuple{SymmetricSpace,Any}, (dom, β)::Tuple{NoSymSpace,Any}, ::Type{T}) where {T} =
            convert(T, _sym_getcoefficient(A, dom, codom, α, β, T))
        getcoefficient(A::$S, (codom, α)::Tuple{NoSymSpace,Any}, (dom, β)::Tuple{SymmetricSpace,Any}, ::Type{T}) where {T} =
            convert(T, _sym_getcoefficient(A, dom, codom, α, β, T))
    end
end

for S ∈ (:Evaluation, :Derivative, :Integral, :Laplacian, :Scale, :Shift)
    # Symmetric space

    @eval begin
        function domain(A::$S, s::SymmetricSpace)
            V = domain(A, desymmetrize(s))
            V isa UndefSpace && return UndefSpace()
            return _symmetric_space(s, V, _preimage_symmetry(A, desymmetrize(s), symmetry(s)))
        end

        codomain(A::$S, s::SymmetricSpace) =
            _symmetric_space(s, codomain(A, desymmetrize(s)), _image_symmetry(A, desymmetrize(s), symmetry(s)))

        _coeftype(A::$S, s::SymmetricSpace, ::Type{T}) where {T} =
            _symtype(symmetry(s), _coeftype(A, desymmetrize(s), T))

        function _apply!(c::Sequence{<:SymmetricSpace}, A::$S, a::Sequence{<:SymmetricSpace})
            @inbounds for k ∈ indices(space(c))
                c[k] = zero(eltype(c))
                for l ∈ indices(space(a))
                    c[k] += _sym_getcoefficient(A, space(a), space(c), k, l, eltype(c)) * a[l]
                end
            end
            return c
        end
    end

    # Cartesian spaces

    @eval begin
        function domain(A::$S, s::CartesianPower)
            s_out = domain(A, space(s))
            s_out isa UndefSpace && return UndefSpace()
            return CartesianPower(s_out, nspaces(s))
        end

        function domain(A::$S, s::CartesianProduct)
            s_out = map(sᵢ -> domain(A, sᵢ), spaces(s))
            any(sᵢ -> sᵢ isa UndefSpace, s_out) && return UndefSpace()
            return CartesianProduct(s_out)
        end

        codomain(A::$S, s::CartesianPower) =
            CartesianPower(codomain(A, space(s)), nspaces(s))

        codomain(A::$S, s::CartesianProduct) =
            CartesianProduct(map(sᵢ -> codomain(A, sᵢ), spaces(s)))

        _coeftype(A::$S, s::CartesianPower, ::Type{T}) where {T} =
            _coeftype(A, space(s), T)

        _coeftype(A::$S, s::CartesianProduct, ::Type{T}) where {T} =
            @inbounds promote_type(_coeftype(A, s[1], T), _coeftype(A, Base.tail(s), T))
        _coeftype(A::$S, s::CartesianProduct{<:Tuple{VectorSpace}}, ::Type{T}) where {T} =
            @inbounds _coeftype(A, s[1], T)

        function _project!(C::LinearOperator{<:CartesianSpace,<:CartesianSpace}, A::$S)
            @inbounds for i ∈ 1:nspaces(domain(C))
                _project!(component(C, i, i), A)
            end
            return C
        end

        #

        function _apply!(c::Sequence{<:CartesianPower}, A::$S, a::Sequence{<:CartesianSpace})
            @inbounds for i ∈ 1:nspaces(space(c))
                _apply!(component(c, i), A, component(a, i))
            end
            return c
        end

        function _apply!(c::Sequence{CartesianProduct{T}}, A::$S, a::Sequence{<:CartesianSpace}) where {N,T<:NTuple{N,VectorSpace}}
            @inbounds _apply!(component(c, 1), A, component(a, 1))
            @inbounds _apply!(component(c, 2:N), A, component(a, 2:N))
            return c
        end
        function _apply!(c::Sequence{CartesianProduct{T}}, A::$S, a::Sequence{<:CartesianSpace}) where {T<:Tuple{VectorSpace}}
            @inbounds _apply!(component(c, 1), A, component(a, 1))
            return c
        end
    end
end

#

Base.:+(A::Multiplication, J::UniformScalingOperator) = Multiplication(A.sequence + J.λ)
Base.:+(J::UniformScalingOperator, A::Multiplication) = Multiplication(J.λ + A.sequence)
Base.:-(A::Multiplication, J::UniformScalingOperator) = Multiplication(A.sequence - J.λ)
Base.:-(J::UniformScalingOperator, A::Multiplication) = Multiplication(J.λ - A.sequence)
