# enclosure [-μ, μ] for interval coefficients, midpoint 0 for floating point ones; `μ` is
# passed as is — the constructor encloses an interval radius by itself, and reading `sup(μ)`
# first would launder an NG envelope into a guaranteed-looking box
_envelope_box(::Type{T}, μ) where {T<:RealOrComplexI} =
    interval(zero(T), μ; format = :midpoint)
_envelope_box(::Type{T}, μ) where {T} = zero(T)

# envelope μ on |aₖ| given ‖a‖_X ≤ err and the weight wₖ at the index k
_coefficient_bound(::Union{Ell1,EllInf}, err, w) = err / w
_coefficient_bound(::Ell2, err, w) = sqrt(err^exact(2) / w) # ‖a‖² = √(∑ |aₖ|² wₖ)





# support enforcement

function _zero_outside!(C, sc::BaseSpace, cmin, cmax, ::Val{D}) where {D}
    z = zero(eltype(C))
    n = size(C, D)
    offset = first(indices(sc)) - 1
    head_end = clamp(cmin - offset - 1, 0, n)
    tail_start = clamp(cmax - offset + 1, 1, n + 1)
    @inbounds selectdim(C, D, 1:head_end) .= z
    @inbounds selectdim(C, D, tail_start:n) .= z
    return C
end
