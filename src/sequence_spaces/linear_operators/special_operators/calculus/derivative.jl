"""
    Derivative{T<:Union{Int,Tuple{Vararg{Int}}}} <: AbstractLinearOperator

Generic derivative operator.

Field:
- `order :: T`

Constructors:
- `Derivative(::Int)`
- `Derivative(::Tuple{Vararg{Int}})`
- `Derivative(order::Int...)`: equivalent to `Derivative(order)`

# Examples

```jldoctest
julia> Derivative(1)
Derivative{Int64}(1)

julia> Derivative(1, 2)
Derivative{Tuple{Int64, Int64}}((1, 2))
```
"""
struct Derivative{T<:Union{Int,Tuple{Vararg{Int}}}} <: AbstractLinearOperator
    order :: T
    function Derivative{T}(order::T) where {T<:Int}
        order < 0 && return throw(DomainError(order, "Derivative is only defined for positive integers"))
        return new{T}(order)
    end
    function Derivative{T}(order::T) where {T<:Tuple{Vararg{Int}}}
        any(n -> n < 0, order) && return throw(DomainError(order, "Derivative is only defined for positive integers"))
        return new{T}(order)
    end
    Derivative{Tuple{}}(::Tuple{}) = throw(ArgumentError("Derivative is only defined for at least one Int"))
end

Derivative(order::T) where {T<:Int} = Derivative{T}(order)
Derivative(order::T) where {T<:Tuple{Vararg{Int}}} = Derivative{T}(order)
Derivative(order::Int...) = Derivative(order)

order(𝒟::Derivative) = 𝒟.order

Base.:∘(𝒟₁::Derivative{Int}, 𝒟₂::Derivative{Int}) = Derivative(order(𝒟₁) + order(𝒟₂))
Base.:∘(𝒟₁::Derivative{NTuple{N,Int}}, 𝒟₂::Derivative{NTuple{N,Int}}) where {N} = Derivative(map(+, order(𝒟₁), order(𝒟₂)))

Base.:^(𝒟::Derivative{Int}, n::Integer) = Derivative(order(𝒟) * n)
Base.:^(𝒟::Derivative{<:Tuple{Vararg{Int}}}, n::Integer) = Derivative(map(αᵢ -> *(αᵢ, n), order(𝒟)))
Base.:^(𝒟::Derivative{NTuple{N,Int}}, n::NTuple{N,Integer}) where {N} = Derivative(map(*, order(𝒟), n))

# Tensor space

function domain(D::Derivative{NTuple{N,Int}}, s::TensorSpace{<:NTuple{N,BaseSpace}}) where {N}
    s_out = map((αᵢ, sᵢ) -> domain(Derivative(αᵢ), sᵢ), order(D), spaces(s))
    any(sᵢ -> sᵢ isa UndefSpace, s_out) && return UndefSpace()
    return TensorSpace(s_out)
end

codomain(ℱ::Derivative{NTuple{N,Int}}, s::TensorSpace{<:NTuple{N,BaseSpace}}) where {N} =
    TensorSpace(map((αᵢ, sᵢ) -> codomain(Derivative(αᵢ), sᵢ), order(ℱ), spaces(s)))

_coeftype(ℱ::Derivative{NTuple{N,Int}}, s::TensorSpace{<:NTuple{N,BaseSpace}}, ::Type{T}) where {N,T} =
    @inbounds promote_type(_coeftype(Derivative(order(ℱ)[1]), s[1], T), _coeftype(Derivative(Base.tail(order(ℱ))), Base.tail(s), T))
_coeftype(ℱ::Derivative{Tuple{Int}}, s::TensorSpace{<:Tuple{BaseSpace}}, ::Type{T}) where {T} =
    @inbounds _coeftype(Derivative(order(ℱ)[1]), s[1], T)

getcoefficient(ℱ::Derivative{NTuple{N,Int}}, (codom, i)::Tuple{TensorSpace{<:NTuple{N,BaseSpace}},NTuple{N,Integer}}, (dom, j)::Tuple{TensorSpace{<:NTuple{N,BaseSpace}},NTuple{N,Integer}}, ::Type{T}) where {N,T} =
    @inbounds getcoefficient(Derivative(order(ℱ)[1]), (codom[1], i[1]), (dom[1], j[1]), T) * getcoefficient(Derivative(Base.tail(order(ℱ))), (Base.tail(codom), Base.tail(i)), (Base.tail(dom), Base.tail(j)), T)
getcoefficient(ℱ::Derivative{Tuple{Int}}, (codom, i)::Tuple{TensorSpace{<:Tuple{BaseSpace}},Tuple{Integer}}, (dom, j)::Tuple{TensorSpace{<:Tuple{BaseSpace}},Tuple{Integer}}, ::Type{T}) where {T} =
    @inbounds getcoefficient(Derivative(order(ℱ)[1]), (codom[1], i[1]), (dom[1], j[1]), T)

# Taylor

domain(D::Derivative, s::Taylor) = Taylor(order(s)+order(D))

codomain(𝒟::Derivative, s::Taylor) = Taylor(max(0, order(s)-order(𝒟)))

_coeftype(::Derivative, ::Taylor, ::Type{T}) where {T} = Base.promote_op(*, Int, T)

function getcoefficient(𝒟::Derivative, (codom, i)::Tuple{Taylor,Integer}, (dom, j)::Tuple{Taylor,Integer}, ::Type{T}) where {T}
    n = order(𝒟)
    i != j-n && return zero(T)
    p = one(real(T))
    for k ∈ 1:n
        p = exact(i+k) * p
    end
    return convert(T, p)
end

# Fourier

domain(::Derivative, s::Fourier) = s

codomain(::Derivative, s::Fourier) = s

_coeftype(::Derivative, ::Fourier{T}, ::Type{S}) where {T,S} = complex(promote_type(float(T), float(S)))

function getcoefficient(𝒟::Derivative, (codom, i)::Tuple{Fourier,Integer}, (dom, j)::Tuple{Fourier,Integer}, ::Type{T}) where {T}
    i != j && return zero(T)
    n = order(𝒟)
    if n == 0
        return one(T)
    else
        ωⁿjⁿ = (one(real(T)) * frequency(dom) * exact(j)) ^ exact(n)
        r = n % 4
        if r == 0
            return convert(T, complex(ωⁿjⁿ, zero(ωⁿjⁿ)))
        elseif r == 1
            return convert(T, complex(zero(ωⁿjⁿ), ωⁿjⁿ))
        elseif r == 2
            return convert(T, complex(-ωⁿjⁿ, zero(ωⁿjⁿ)))
        else
            return convert(T, complex(zero(ωⁿjⁿ), -ωⁿjⁿ))
        end
    end
end

# Chebyshev

domain(D::Derivative, s::Chebyshev) = iszero(order(D)) ? s : UndefSpace() # flags an error

codomain(𝒟::Derivative, s::Chebyshev) = Chebyshev(max(0, order(s)-order(𝒟)))

_coeftype(::Derivative, ::Chebyshev, ::Type{T}) where {T} = Base.promote_op(*, Int, T)

function getcoefficient(𝒟::Derivative, (codom, i)::Tuple{Chebyshev,Integer}, (dom, j)::Tuple{Chebyshev,Integer}, ::Type{T}) where {T}
    n = order(𝒟)
    if n == 0
        return ifelse(i == j, one(T), zero(T))
    elseif n == 1
        return ifelse(i ∈ (0+iseven(j)):2:(j-1), convert(T, exact(2j)), zero(T))
    else # 2ⁿ j binomial(p+n-1, n-1) (i+p+1)⋯(i+p+n-1) for j = i+n+2p, p ≥ 0
        (j ≥ i+n) & iseven(j-i-n) || return zero(T)
        p = (j-i-n) ÷ 2
        x = convert(T, exact(2j * binomial(p+n-1, n-1)))
        for l ∈ 1:n-1
            x *= exact(2(i+p+l))
        end
        return x
    end
end

# Symmetric space

# (β, θ, φ) ↦ (β, θ + sgn Σⱼ nⱼκⱼ, φ); `sgn = -1` for the integral
_image(D::Derivative, s::NoSymSpace, g::GroupElement) = _calculus_image(g, s, order(D), 1)
_preimage(D::Derivative, s::NoSymSpace, g::GroupElement) = _calculus_image(g, s, order(D), -1)

function _calculus_image(g::GroupElement, s::NoSymSpace, n::Union{Int,Tuple{Vararg{Int}}}, sgn::Int)
    θ = _calculus_angle(g, _factors(s), _astuple(n))
    return isnothing(θ) ? nothing : GroupElement(g.lattice_aut, Cocycle(g.cocycle.angle + sgn * θ, g.cocycle.phase))
end

function _calculus_angle(g::GroupElement{N}, s::NTuple{N,BaseSpace}, n::NTuple{N,Int}) where {N}
    β = g.lattice_aut.matrix
    θ = 0//1
    @inbounds for j ∈ 1:N
        iszero(n[j]) && continue
        # (βk)ⱼ = ±kₘ, with the same order and basis
        m = findfirst(!iszero, β[j,:])
        all(i -> (i == m) | iszero(β[j,i]), 1:N) && (n[m] == n[j]) && _same_basis(s[j], s[m]) || return nothing
        κ = _chain_rule_angle(s[j], β[j,m], g.cocycle.phase[j])
        isnothing(κ) && return nothing
        θ += n[j] * κ
    end
    return θ
end

# κⱼ: 1 for k ↦ -k (Fourier), φ (Taylor, Chebyshev)
_chain_rule_angle(::Taylor, β::Int, φ::Rational{Int}) = β == 1 ? φ : nothing
_chain_rule_angle(::Fourier, β::Int, ::Rational{Int}) = β == 1 ? 0//1 : β == -1 ? 1//1 : nothing
_chain_rule_angle(::Chebyshev, β::Int, φ::Rational{Int}) = β == 1 ? φ : nothing

_same_basis(::BaseSpace, ::BaseSpace) = false
_same_basis(::Taylor, ::Taylor) = true
_same_basis(::Fourier, ::Fourier) = true # the frequencies may differ
_same_basis(::Chebyshev, ::Chebyshev) = true




# action

Base.:*(𝒟::Derivative, a::Sequence) = differentiate(a, order(𝒟))
Base.:*(𝒟::Derivative, a::InfiniteSequence) = differentiate(a, order(𝒟))

function differentiate(a::Sequence, α::Union{Int,Tuple{Vararg{Int}}}=1)
    𝒟 = Derivative(α)
    space_a = space(a)
    new_space = codomain(𝒟, space_a)
    CoefType = _coeftype(𝒟, space_a, eltype(a))
    c = Sequence(new_space, Vector{CoefType}(undef, dimension(new_space)))
    _apply!(c, 𝒟, a)
    return c
end

function differentiate!(c::Sequence, a::Sequence, α::Union{Int,Tuple{Vararg{Int}}}=1)
    𝒟 = Derivative(α)
    space_c = space(c)
    new_space = codomain(𝒟, space(a))
    space_c == new_space || return throw(ArgumentError("spaces must be equal: c has space $space_c, $𝒟(a) has space $new_space"))
    _apply!(c, 𝒟, a)
    return c
end

# Tensor space

function _apply!(c::Sequence{<:TensorSpace}, ℱ::Derivative, a)
    space_a = space(a)
    A = _no_alloc_reshape(coefficients(a), dimensions(space_a))
    C = _no_alloc_reshape(coefficients(c), dimensions(space(c)))
    _apply!(C, ℱ, space_a, A)
    return c
end

_apply!(C, ℱ::Derivative, space::TensorSpace, A) =
    @inbounds _apply!(C, Derivative(order(ℱ)[1]), space[1], Val(1), _apply(Derivative(Base.tail(order(ℱ))), Base.tail(space), A))
_apply!(C, ℱ::Derivative, space::TensorSpace{<:Tuple{BaseSpace}}, A) =
    @inbounds _apply!(C, Derivative(order(ℱ)[1]), space[1], Val(1), A)

_apply(ℱ::Derivative{NTuple{N₁,Int}}, space::TensorSpace{<:NTuple{N₁,BaseSpace}}, A::AbstractArray{T,N₂}) where {N₁,T,N₂} =
    @inbounds _apply(Derivative(order(ℱ)[1]), space[1], Val(N₂-N₁+1), _apply(Derivative(Base.tail(order(ℱ))), Base.tail(space), A))
_apply(ℱ::Derivative{Tuple{Int}}, space::TensorSpace{<:Tuple{BaseSpace}}, A::AbstractArray{T,N}) where {T,N} =
    @inbounds _apply(Derivative(order(ℱ)[1]), space[1], Val(N), A)

# along a direction other than the first, the result is allocated
function _apply(𝒟::Derivative, space::BaseSpace, d::Val{D}, A::AbstractArray{T,N}) where {D,T,N}
    CoefType = _coeftype(𝒟, space, T)
    iszero(order(𝒟)) && return convert(Array{CoefType,N}, A)
    C = Array{CoefType,N}(undef, ntuple(i -> ifelse(i == D, dimension(codomain(𝒟, space)), size(A, i)), Val(N)))
    return _apply!(C, 𝒟, space, d, A)
end

# Taylor

function _apply!(c::Sequence{Taylor}, 𝒟::Derivative, a)
    n = order(𝒟)
    if n == 0
        coefficients(c) .= coefficients(a)
    else
        order_a = order(a)
        if order_a < n
            @inbounds c[0] = zero(eltype(c))
        elseif n == 1
            @inbounds for i ∈ 1:order_a
                c[i-1] = exact(i) * a[i]
            end
        else
            space_a = space(a)
            CoefType = eltype(c)
            @inbounds for i ∈ n:order_a
                c[i-n] = getcoefficient(𝒟, (space_a, i-n), (space_a, i), CoefType) * a[i]
            end
        end
    end
    return c
end

function _apply!(C::AbstractArray{T}, 𝒟::Derivative, space::Taylor, ::Val{D}, A) where {T,D}
    n = order(𝒟)
    if n == 0
        C .= A
    else
        ord = order(space)
        if ord < n
            C .= zero(T)
        elseif n == 1
            @inbounds for i ∈ 1:ord
                selectdim(C, D, i) .= exact(i) .* selectdim(A, D, i+1)
            end
        else
            @inbounds for i ∈ n:ord
                selectdim(C, D, i-n+1) .= getcoefficient(𝒟, (space, i-n), (space, i), T) .* selectdim(A, D, i+1)
            end
        end
    end
    return C
end

# Fourier

function _apply!(c::Sequence{<:Fourier}, 𝒟::Derivative, a)
    n = order(𝒟)
    if n == 0
        coefficients(c) .= coefficients(a)
    else
        ω = one(real(eltype(a)))*frequency(a)
        @inbounds c[0] = zero(eltype(c))
        if n == 1
            @inbounds for j ∈ 1:order(c)
                ωj = ω * exact(j)
                aⱼ = a[j]
                a₋ⱼ = a[-j]
                c[j] = complex(-ωj * imag(aⱼ), ωj * real(aⱼ))
                c[-j] = complex(ωj * imag(a₋ⱼ), -ωj * real(a₋ⱼ))
            end
        else
            if isodd(n)
                sign_iⁿ = ifelse(n%4 == 1, 1, -1)
                @inbounds for j ∈ 1:order(c)
                    sign_iⁿ_ωⁿjⁿ = exact(sign_iⁿ) * (ω * exact(j)) ^ exact(n)
                    aⱼ = a[j]
                    a₋ⱼ = a[-j]
                    c[j] = complex(-sign_iⁿ_ωⁿjⁿ * imag(aⱼ), sign_iⁿ_ωⁿjⁿ * real(aⱼ))
                    c[-j] = complex(sign_iⁿ_ωⁿjⁿ * imag(a₋ⱼ), -sign_iⁿ_ωⁿjⁿ * real(a₋ⱼ))
                end
            else
                iⁿ_real = ifelse(n%4 == 0, 1, -1)
                @inbounds for j ∈ 1:order(c)
                    iⁿωⁿjⁿ_real = exact(iⁿ_real) * (ω * exact(j)) ^ exact(n)
                    c[j] = iⁿωⁿjⁿ_real * a[j]
                    c[-j] = iⁿωⁿjⁿ_real * a[-j]
                end
            end
        end
    end
    return c
end

function _apply!(C::AbstractArray{T}, 𝒟::Derivative, space::Fourier, ::Val{D}, A) where {T,D}
    n = order(𝒟)
    if n == 0
        C .= A
    else
        ord = order(space)
        ω = one(real(eltype(A)))*frequency(space)
        @inbounds selectdim(C, D, ord+1) .= zero(T)
        if n == 1
            @inbounds for j ∈ 1:ord
                ωj = ω * exact(j)
                Aⱼ = selectdim(A, D, ord+1+j)
                A₋ⱼ = selectdim(A, D, ord+1-j)
                selectdim(C, D, ord+1+j) .= complex.((-ωj) .* imag.(Aⱼ), ωj .* real.(Aⱼ))
                selectdim(C, D, ord+1-j) .= complex.(ωj .* imag.(A₋ⱼ), (-ωj) .* real.(A₋ⱼ))
            end
        else
            if isodd(n)
                sign_iⁿ = ifelse(n%4 == 1, 1, -1)
                @inbounds for j ∈ 1:ord
                    sign_iⁿ_ωⁿjⁿ = exact(sign_iⁿ) * (ω * exact(j)) ^ exact(n)
                    Aⱼ = selectdim(A, D, ord+1+j)
                    A₋ⱼ = selectdim(A, D, ord+1-j)
                    selectdim(C, D, ord+1+j) .= complex.((-sign_iⁿ_ωⁿjⁿ) .* imag.(Aⱼ), sign_iⁿ_ωⁿjⁿ .* real.(Aⱼ))
                    selectdim(C, D, ord+1-j) .= complex.(sign_iⁿ_ωⁿjⁿ .* imag.(A₋ⱼ), (-sign_iⁿ_ωⁿjⁿ) .* real.(A₋ⱼ))
                end
            else
                iⁿ_real = ifelse(n%4 == 0, 1, -1)
                @inbounds for j ∈ 1:ord
                    iⁿωⁿjⁿ_real = exact(iⁿ_real) * (ω * exact(j)) ^ exact(n)
                    selectdim(C, D, ord+1+j) .= iⁿωⁿjⁿ_real .* selectdim(A, D, ord+1+j)
                    selectdim(C, D, ord+1-j) .= iⁿωⁿjⁿ_real .* selectdim(A, D, ord+1-j)
                end
            end
        end
    end
    return C
end

# Chebyshev

function _apply!(c::Sequence{Chebyshev}, 𝒟::Derivative, a)
    n = order(𝒟)
    if n == 0
        coefficients(c) .= coefficients(a)
    elseif n == 1
        CoefType = eltype(c)
        order_a = order(a)
        if order_a < n
            @inbounds c[0] = zero(CoefType)
        else
            @inbounds for i ∈ 0:order_a-1
                c[i] = zero(CoefType)
                @inbounds for j ∈ i+1:2:order_a
                    c[i] += exact(j) * a[j]
                end
                c[i] *= exact(2)
            end
        end
    else
        CoefType = eltype(c)
        space_a = space(a)
        order_a = order(a)
        if order_a < n
            @inbounds c[0] = zero(CoefType)
        else
            @inbounds for i ∈ 0:order_a-n
                c[i] = zero(CoefType)
                for j ∈ i+n:2:order_a
                    c[i] += getcoefficient(𝒟, (space_a, i), (space_a, j), CoefType) * a[j]
                end
            end
        end
    end
    return c
end

function _apply!(C::AbstractArray{T}, 𝒟::Derivative, space::Chebyshev, ::Val{D}, A) where {T,D}
    n = order(𝒟)
    if n == 0
        C .= A
    elseif n == 1
        ord = order(space)
        if ord < n
            C .= zero(T)
        else
            @inbounds for i ∈ 0:ord-1
                Cᵢ = selectdim(C, D, i+1)
                Cᵢ .= zero(T)
                @inbounds for j ∈ i+1:2:ord
                    Cᵢ .+= exact(2j) .* selectdim(A, D, j+1)
                end
            end
        end
    else
        ord = order(space)
        if ord < n
            C .= zero(T)
        else
            @inbounds for i ∈ 0:ord-n
                Cᵢ = selectdim(C, D, i+1)
                Cᵢ .= zero(T)
                for j ∈ i+n:2:ord
                    Cᵢ .+= getcoefficient(𝒟, (space, i), (space, j), T) .* selectdim(A, D, j+1)
                end
            end
        end
    end
    return C
end

#

function differentiate(a::InfiniteSequence, α::Union{Int,Tuple{Vararg{Int}}}=1)
    c = differentiate(sequence(a), α)
    X = banachspace(a)
    s = space(a)
    fe = finite_error(a)
    te = tail_error(a)
    to = total_error(a)
    new_finite = (_safe_iszero(fe) ? zero(fe) : _derivative_finite_error(typeof(to), X, s, α) * fe) +
                 (_safe_iszero(te) ? zero(te) : _derivative_cross_error(typeof(to), X, s, α)  * te)
    new_tail   = _safe_iszero(te) ? te : _derivative_tail_error(typeof(to), X, s, α) * te
    new_total  = _safe_iszero(to) ? to : _derivative_total_error(typeof(to), X, s, α) * to
    # the constructor already stores min(new_finite + new_tail, new_total) as the total error
    return _infinite_sequence(c, new_finite, new_tail, new_total, Ell1())
end

#-

function _derivative_tail_error(::Type{T}, X::Ell1{<:NTuple{N,Weight}}, s::TensorSpace{<:NTuple{N,BaseSpace}}, α::NTuple{N,Int}) where {T,N}
    tails   = map((wᵢ, sᵢ, αᵢ) -> _derivative_tail_error(T, Ell1(wᵢ), sᵢ, αᵢ), weight(X), spaces(s), α)
    crosses = map((wᵢ, sᵢ, αᵢ) -> _derivative_cross_error(T, Ell1(wᵢ), sᵢ, αᵢ), weight(X), spaces(s), α)
    totals  = map((wᵢ, sᵢ, αᵢ) -> _derivative_total_error(T, Ell1(wᵢ), sᵢ, αᵢ), weight(X), spaces(s), α)
    return _box_complement_factor(tails .+ crosses, totals)
end

_box_complement_factor(tails::NTuple{N,Any}, totals::NTuple{N,Any}) where {N} =
    maximum(ntuple(i -> tails[i] * _prod_except(totals, i), Val(N)))

_prod_except(t::NTuple{N,Any}, i::Int) where {N} =
    prod(ntuple(l -> ifelse(l == i, one(t[l]), t[l]), Val(N)))

function _derivative_tail_error(::Type{T}, X::Ell1{<:Union{IdentityWeight,GeometricWeight}}, s::Taylor, α::Int) where {T}
    α == 0 && return one(_geometric_rate(T, X))
    return _geom_kfact_sup(_geometric_rate(T, X), α, order(s))
end

function _derivative_tail_error(::Type{T}, X::Ell1{<:Union{IdentityWeight,GeometricWeight}}, s::Fourier, α::Int) where {T}
    α == 0 && return one(_geometric_rate(T, X))
    ν = _geometric_rate(T, X)
    ω = abs(frequency(s)) * one(ν)
    return _geom_pow_sup(ν, ω, α, order(s) + 1)
end

# sup_{j ≥ j₀} (ωj)ᵅ ν^{-j}: from j to j+1 the term is multiplied by (1+1/j)ᵅ/ν ≤ exp(α/j)/ν, so it
# decreases past j = αν/(ν-1) and the supremum is attained before
function _geom_pow_sup(ν, ω, α::Int, j₀::Int)
    inf(ν) > 1 || return throw(DomainError(ν,
        "_geom_pow_sup requires the geometric rate to satisfy ν > 1"))
    cur = (ω * exact(j₀)) ^ exact(α) / ν ^ exact(j₀)
    jmax = max(j₀, ceil(Int, sup(α * ν / (ν - one(ν)))))
    for j ∈ j₀+1:jmax
        cur = max(cur, (ω * exact(j)) ^ exact(α) / ν ^ exact(j))
    end
    return cur
end

function _geom_kfact_sup(ν, α::Int, N::Int)
    α == 0 && return one(ν)
    inf(ν) > 1 || return throw(DomainError(ν,
        "_geom_kfact_sup requires the geometric rate to satisfy ν > 1"))
    factα = one(ν)
    for j ∈ 1:α
        factα = exact(j) * factα
    end
    term_coef = factα # α!/(α-α)! = α!
    k = α
    while k < N + 1
        k += 1
        term_coef = term_coef * exact(k) / exact(k - α)
    end
    f_k = term_coef / ν ^ exact(k)
    cur_max = f_k
    f_prev = f_k
    # f(k) = k!/(k-α)! · ν^{-k} has peak at k* = (ν*α-ν+1)/(ν-1),
    # so past an upper bound on k* the sequence strictly decreases
    # +100 is a buffer to allow for some interval widening before the decrease can be certified
    k_peak_upper = ceil(Int, sup((ν * α - ν + 1) / (ν - 1)))
    safety = max(k, k_peak_upper) + 100
    while k < safety
        k_next = k + 1
        new_term = term_coef * exact(k_next) / exact(k_next - α)
        f_next = new_term / ν ^ exact(k_next)
        sup(f_next) < inf(f_prev) && break
        if sup(f_next) > sup(cur_max)
            cur_max = f_next
        end
        k = k_next
        term_coef = new_term
        f_prev = f_next
    end
    # without an observed decrease, k is past the peak, so the largest term so far still bounds the supremum
    return cur_max
end

#= In the halved convention D is upper triangular, (D u)_i = Σ_{j > i, j-i odd} 2j u_j, so with
   w(0) = 1 and w(k) = 2νᵏ the full column norm is ‖D e_j‖_{Ell1()} / w(j) = j²/νʲ. The codomain
   Chebyshev(N') with N' = max(0, N-1) splits a tail column j > N into its head rows i ≤ N' and
   its tail rows i > N', the latter numbering ⌈(j-N'-1)/2⌉, which gives the restricted column
   norms j·b_N(j)/νʲ and j·(j-b_N(j))/νʲ. =#
_cheb_b(N::Int, j::Int) = j - 2 * cld(j - max(1, N), 2)

function _derivative_tail_error(::Type{T}, X::Ell1{<:Union{IdentityWeight,GeometricWeight}}, s::Chebyshev, α::Int) where {T}
    α == 0 && return one(_geometric_rate(T, X))
    ν = _geometric_rate(T, X)
    N = order(s)
    α == 1 || return _cheb_geom_sup(j -> _cheb_derivative_column(ν, α, j, max(0, N-α)+1:j-α),
                                    j -> _cheb_derivative_column(ν, α, j), N + 1, _cheb_env_peak(ν, α))
    return _cheb_geom_sup(j -> exact(j * (j - _cheb_b(N, j))) / ν ^ exact(j),
                          j -> exact(j * j) / ν ^ exact(j), N + 1, _cheb_env_peak(ν))
end

#= For α ≥ 2, the entry (i, j) of Dᵅ is 2ᵅ j binomial(p+α-1, α-1) (i+p+1)⋯(i+p+α-1) for j = i+α+2p,
   p ≥ 0. The entries are non-negative and the unweighted norm is the value at 1, so the full column
   norm is ‖Dᵅ e_j‖_{Ell1()} / w(j) = Tⱼ⁽ᵅ⁾(1)/νʲ with Tⱼ⁽ᵅ⁾(1) = ∏_{k=0}^{α-1} (j²-k²)/(2k+1). The
   codomain Chebyshev(N') with N' = max(0, N-α) splits a tail column j > N into its head rows
   i ≤ N' and its tail rows i > N', whose restricted column norms are summed entry by entry. =#
function _cheb_derivative_column(ν, α::Int, j::Int)
    x = one(ν)
    for k ∈ 0:α-1
        x = x * exact(j * j - k * k) / exact(2k + 1)
    end
    return x / ν ^ exact(j)
end

function _cheb_derivative_column(ν, α::Int, j::Int, rows::UnitRange{Int})
    x = zero(ν)
    for i ∈ rows
        (j ≥ i + α) & iseven(j - i - α) || continue
        p = (j - i - α) ÷ 2
        y = exact(j) * one(ν) # halves the entry, as w(j) = 2νʲ
        for l ∈ 1:α-1
            y = y * exact(2 * (i + p + l) * (p + l)) / exact(l)
        end
        x += ifelse(i == 0, y, exact(2) * y)
    end
    return x / ν ^ exact(j)
end

# Tⱼ⁽ᵅ⁾(1)ν^{-j} is multiplied by (j+α)(j+1)/(ν j (j+1-α)) ≤ ((j+α)/(j+1-α))²/ν from j to j+1, so it
# strictly decreases past j = (α + √ν (α-1))/(√ν - 1)
function _cheb_env_peak(ν, α::Int)
    inf(ν) > 1 || return throw(DomainError(ν,
        "_cheb_env_peak requires the geometric rate to satisfy ν > 1"))
    return max(α, ceil(Int, sup((exact(α) + sqrt(ν) * exact(α - 1)) / (sqrt(ν) - exact(1)))))
end

function _cheb_geom_sup(f, env, j₀::Int, peak_upper::Int)
    j = j₀
    cur = f(j)
    safety = max(j₀, peak_upper) + 100
    while j < safety
        j += 1
        fⱼ = f(j)
        if sup(fⱼ) > sup(cur)
            cur = fⱼ
        end
        if j > peak_upper && sup(env(j)) < inf(cur)
            return cur
        end
    end
    # past the peak the envelope decreases, so it bounds every remaining column
    return max(cur, env(j))
end

# j²ν^{-j} strictly decreases past j = 1/(√ν - 1); as for `_geom_kfact_sup`, an unbounded
# envelope at ν = 1 leaves no supremum to certify
function _cheb_env_peak(ν)
    inf(ν) > 1 || return throw(DomainError(ν,
        "_cheb_env_peak requires the geometric rate to satisfy ν > 1"))
    return max(1, ceil(Int, sup(inv(sqrt(ν) - exact(1)))))
end

#-

_derivative_finite_error(::Type{T}, X::Ell1{<:NTuple{N,Weight}}, s::TensorSpace{<:NTuple{N,BaseSpace}}, α::NTuple{N,Int}) where {T,N} =
    mapreduce((wᵢ, sᵢ, αᵢ) -> _derivative_finite_error(T, Ell1(wᵢ), sᵢ, αᵢ), *, weight(X), spaces(s), α)

function _derivative_finite_error(::Type{T}, X::Ell1{<:Union{IdentityWeight,GeometricWeight}}, s::Taylor, α::Int) where {T}
    α == 0 && return one(_geometric_rate(T, X))
    ν = _geometric_rate(T, X)
    factα = one(ν)
    for k ∈ 1:α
        factα = exact(k) * factα
    end
    term_coef = factα
    cur = term_coef / ν ^ exact(α)
    k = α
    while k < order(s)
        k += 1
        term_coef = term_coef * exact(k) / exact(k - α)
        candidate = term_coef / ν ^ exact(k)
        cur = max(cur, candidate)
    end
    return cur
end

function _derivative_finite_error(::Type{T}, X::Ell1{<:Union{IdentityWeight,GeometricWeight}}, s::Fourier, α::Int) where {T}
    α == 0 && return one(_geometric_rate(T, X))
    ν = _geometric_rate(T, X)
    ω = abs(frequency(s)) * one(ν)
    N = order(s)
    N == 0 && return zero(ν)
    cur = ω ^ exact(α) / ν # j = 1
    for j ∈ 2:N
        cur = max(cur, (ω * exact(j)) ^ exact(α) / ν ^ exact(j))
    end
    return cur
end

function _derivative_finite_error(::Type{T}, X::Ell1{<:Union{IdentityWeight,GeometricWeight}}, s::Chebyshev, α::Int) where {T}
    α == 0 && return one(_geometric_rate(T, X))
    ν = _geometric_rate(T, X)
    N = order(s)
    N < α && return zero(ν) # the head columns are j < α and Dᵅ e_j = 0
    cur = _cheb_derivative_column(ν, α, α) # j = α
    for j ∈ α+1:N
        cur = max(cur, _cheb_derivative_column(ν, α, j))
    end
    return cur
end

#-

#= The head rows i ≤ N' of a column j = i+α+2p satisfy i+p+l ≤ (j+N'-α+2l)/2 and p+l ≤ (j-α+2l)/2,
   and their weights sum to at most 2(N'+1), which gives the envelope
   (N'+1) j ∏_{l=1}^{α-1} (j+N'-α+2l)(j-α+2l)/(2l) / νʲ. From j to j+1 it is multiplied by at most
   ((j+3-α)/(j+2-α))^{2α-1}/ν, so it strictly decreases past j = α-2 + (2α-1)ν/(ν-1). =#
function _cheb_derivative_cross_envelope(ν, α::Int, N′::Int, j::Int)
    x = exact((N′ + 1) * j) * one(ν)
    for l ∈ 1:α-1
        x = x * exact((j + N′ - α + 2l) * (j - α + 2l)) / exact(2l)
    end
    return x / ν ^ exact(j)
end

function _cheb_cross_env_peak(ν, α::Int)
    inf(ν) > 1 || return throw(DomainError(ν,
        "_cheb_cross_env_peak requires the geometric rate to satisfy ν > 1"))
    return max(α, ceil(Int, sup(exact(α - 2) + exact(2α - 1) * ν / (ν - exact(1)))))
end

_derivative_cross_error(::Type{T}, X::Ell1{<:Union{IdentityWeight,GeometricWeight}}, ::Taylor, ::Int) where {T} = zero(_geometric_rate(T, X))
_derivative_cross_error(::Type{T}, X::Ell1{<:Union{IdentityWeight,GeometricWeight}}, ::Fourier, ::Int) where {T} = zero(_geometric_rate(T, X))

function _derivative_cross_error(::Type{T}, X::Ell1{<:Union{IdentityWeight,GeometricWeight}}, s::Chebyshev, α::Int) where {T}
    α == 0 && return zero(_geometric_rate(T, X))
    ν = _geometric_rate(T, X)
    N = order(s)
    α == 1 || return _cheb_geom_sup(j -> _cheb_derivative_column(ν, α, j, 0:max(0, N-α)),
                                    j -> _cheb_derivative_cross_envelope(ν, α, max(0, N-α), j), N + 1,
                                    _cheb_cross_env_peak(ν, α))
    # b_N(j) ≤ max(1, N), and j ν^{-j} strictly decreases past j = 1/(ν - 1) ≤ 1/(√ν - 1)
    return _cheb_geom_sup(j -> exact(j * _cheb_b(N, j)) / ν ^ exact(j),
                          j -> exact(j * max(1, N)) / ν ^ exact(j), N + 1, _cheb_env_peak(ν))
end

_derivative_cross_error(::Type{T}, X::Ell1{<:NTuple{N,Weight}}, s::TensorSpace{<:NTuple{N,BaseSpace}}, α::NTuple{N,Int}) where {T,N} =
    _box_complement_factor(map((wᵢ, sᵢ, αᵢ) -> _derivative_cross_error(T, Ell1(wᵢ), sᵢ, αᵢ), weight(X), spaces(s), α),
                           map((wᵢ, sᵢ, αᵢ) -> max(_derivative_finite_error(T, Ell1(wᵢ), sᵢ, αᵢ),
                                                   _derivative_cross_error(T, Ell1(wᵢ), sᵢ, αᵢ)), weight(X), spaces(s), α))

#-

_derivative_total_error(::Type{T}, X::Ell1{<:NTuple{N,Weight}}, s::TensorSpace{<:NTuple{N,BaseSpace}}, α::NTuple{N,Int}) where {T,N} =
    mapreduce((wᵢ, sᵢ, αᵢ) -> _derivative_total_error(T, Ell1(wᵢ), sᵢ, αᵢ), *, weight(X), spaces(s), α)

_derivative_total_error(::Type{T}, X::Ell1{<:Union{IdentityWeight,GeometricWeight}}, ::Taylor, α::Int) where {T} =
    α == 0 ? one(_geometric_rate(T, X)) : _geom_kfact_sup(_geometric_rate(T, X), α, α - 1)

function _derivative_total_error(::Type{T}, X::Ell1{<:Union{IdentityWeight,GeometricWeight}}, s::Fourier, α::Int) where {T}
    α == 0 && return one(_geometric_rate(T, X))
    ν = _geometric_rate(T, X)
    ω = abs(frequency(s)) * one(ν)
    return _geom_pow_sup(ν, ω, α, 1)
end

function _derivative_total_error(::Type{T}, X::Ell1{<:Union{IdentityWeight,GeometricWeight}}, s::Chebyshev, α::Int) where {T}
    α == 0 && return one(_geometric_rate(T, X))
    ν = _geometric_rate(T, X)
    return _cheb_geom_sup(j -> _cheb_derivative_column(ν, α, j),
                          j -> _cheb_derivative_column(ν, α, j), α, _cheb_env_peak(ν, α))
end

#-

# a single identity weight stands for every direction of a tensor space
for f ∈ (:_derivative_finite_error, :_derivative_cross_error, :_derivative_tail_error, :_derivative_total_error)
    @eval $f(::Type{T}, ::Ell1{IdentityWeight}, s::TensorSpace{<:NTuple{N,BaseSpace}}, α::NTuple{N,Int}) where {T,N} =
        $f(T, Ell1(ntuple(_ -> IdentityWeight(), Val(N))), s, α)
end
