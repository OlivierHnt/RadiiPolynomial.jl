"""
    Nonlinearity(f, poles, branch_cut)

A function `f`, together with the set where it fails to be analytic: the `poles`
and the `branch_cut`. Applied to a `Sequence` it evaluates `f` on a grid and
transforms back; applied to an `InfiniteSequence` it also bounds the error of
doing so, which is only possible while the contours it reads `f` off stay clear
of `poles` and of `branch_cut`.

The order of the result is resolved adaptively: `f ∘ a` is computed on spaces of
doubling order until its coefficients reach the rounding level. The keyword
`codomain` fixes the space of the result instead.

On a `Sequence` in a [`SymmetricSpace`](@ref), the result keeps the elements of
the group with a zero angle, and all of them, with their angle mapped, when `f`
is `inv` or a known odd or even function. The keyword `symmetry` gives the group
of the result instead.
"""
struct Nonlinearity{U<:Function,T<:RealOrComplexI,S<:RealOrComplexI}
    f          :: U
    poles      :: Vector{T}
    branch_cut :: S
end

    export Nonlinearity


function Base.:^(a::Union{Sequence{<:SequenceSpace}, InfiniteSequence}, p::Real)
    isinteger(p) && return a ^ Integer(p)
    q = inv(p)
    isinteger(q) && 1 < q ≤ 16 && p == 1 // Int(q) && return _nthroot(a, Int(q))
    return Nonlinearity(x -> x ^ p, Complex{Interval{Float64}}[], interval(-Inf, 0))(a)
end


for f ∈ (:exp, :cos, :sin, :cosh, :sinh)
    @eval begin
        Nonlinearity(::typeof($f)) = Nonlinearity($f, Complex{Interval{Float64}}[], emptyinterval(Float64)) # entire

        Base.$f(a::Sequence{<:SequenceSpace}) = Nonlinearity($f)(a)

        Base.$f(a::InfiniteSequence) = Nonlinearity($f)(a)
    end
end

(nl::Nonlinearity)(a::Sequence{<:SequenceSpace}; codomain = nothing, symmetry = nothing) = _apply(nl.f, a, codomain, symmetry)

function (nl::Nonlinearity)(a::InfiniteSequence; codomain::Union{Nothing,SequenceSpace} = nothing)
    _isexactconstant(a) && return _at_value(nl.f, a, codomain)
    seq_a = _maybe_desym(sequence(a)) # the bound is computed on the full lattice
    ε = total_error(a)

    ν = _analyticity_rate(real(eltype(a)), banachspace(a), space(seq_a))

    ρ = _input_error_radius(nl, seq_a, ν, ε)

    (ρ !== nothing && _check_branch_cut_poles(nl, seq_a, ν, ρ)) ||
        return throw(AnalyticityError(_safe_iszero(ε) ?
            "the image of the ν = $(ν) contour intersects a branch cut or contains at least one pole: analyticity violated" :
            "the input error cannot be propagated: the Cauchy estimate needs f analytic on a disc of radius r⋆ > total_error(a) = $(ε) around the image of the ν = $(ν) contour, and no r⋆ = total_error(a) + 2⁻ʲ keeps that disc clear of the branch cut and of the poles"))

    T = _image_eltype(nl.f, eltype(a))
    # d holds all the coefficients computed by the grid of a space, and c the ones of this space
    evaluate(s) = _grid_coefficients(nl.f, _grid_space(s, space(seq_a)), T, seq_a; grid = s)
    if codomain === nothing
        c, d = _resolve(evaluate, space(seq_a))
    else
        full = desymmetrize(codomain)
        d = evaluate(full)
        c = project(d, full)
    end

    ν̄ = map(μ -> _maybe_interval.(eltype(a), μ), _optimize_decay(nl, c, d, seq_a, ν, ρ))

    finite_err, tail_err, N_v, envelope, _ = _grid_error(nl.f, seq_a, c, d, ν, ν̄)
    pert = _safe_iszero(ε) ? zero(tail_err) : _perturbation_bound(nl.f, seq_a, space(c), ν, ε, ρ, ν̄)
    total_err = finite_err + tail_err + pert

    if any(N_v .< 0) # nothing is kept: every index is in the tail
        c = zeros(eltype(c), oforder(space(c), max.(N_v, 0)))
        finite_err = tail_err
    else
        N_v == Tuple(order(c)) || (c = project(c, oforder(space(c), N_v)))
        _enclose!(c, envelope) # the noise is enclosed by its envelope
    end

    b = InfiniteSequence(c, banachspace(a);
        finite_error = finite_err + pert,
        tail_error   = tail_err + pert,
        total_error  = total_err)
    codomain === nothing || return recenter(b, codomain)
    s = _output_space(nl.f, space(a), nothing)
    return s isa SymmetricSpace ? recenter(b, oforder(s, _invariant_order(s, Tuple(order(space(c)))))) : b
end

# radius ρ > ε of the disc on which the input error is bounded. The first ε + 2⁻ʲ within which f is analytic
# around the image of a is searched in floating point, and halved once more: the bound blows up as the disc
# nears a singularity. The caller verifies ρ. `nothing` if no j is found before 2⁻ʲ < ε
function _input_error_radius(nl::Nonlinearity, a::Sequence, ν::Tuple, ε)
    _safe_iszero(ε) && return ε
    a_mid, ν_mag, ε_mag = mid.(a), _mag.(ν), _mag(ε)
    j = 0
    while ldexp(1.0, -j) ≥ ε_mag
        _check_branch_cut_poles(nl, a_mid, ν_mag, ε_mag + ldexp(1.0, -j)) && return ε + exact(ldexp(1.0, -j - 1))
        j += 1
    end
    return nothing
end

# one rate per direction
_analyticity_rate(::Type{T}, X::BanachSpace, ::SequenceSpace) where {T} = Tuple(_analyticity_rate(T, weight(X)))
# a single identity weight stands for every direction of a tensor space
_analyticity_rate(::Type{T}, ::Ell1{IdentityWeight}, ::TensorSpace{<:NTuple{N,BaseSpace}}) where {T,N} = ntuple(_ -> one(T), Val(N))
_analyticity_rate(::Type{T}, w::Tuple{Vararg{Weight}}) where {T} = map(wᵢ -> _analyticity_rate(T, wᵢ), w)
_analyticity_rate(::Type{T}, w::Union{IdentityWeight,GeometricWeight}) where {T} = convert(T, _geometric_rate(T, w))
_analyticity_rate(::Type, w::Weight) = throw(ArgumentError("analyticity check requires a geometric weight, i.e. ω_k = ν^{|k|}; got $(_prettystring(w))"))
