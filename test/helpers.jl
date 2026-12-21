# all entry points agree; the `Inf` fill catches an unwritten coefficient
function test_action(𝒪, a, expected; inplace! = nothing, cmp = ==)
    codom, T = space(expected), eltype(expected)
    @testset let 𝒪 = 𝒪, dom = space(a)
        @test cmp(𝒪(a), expected)
        @test cmp(mul!(fill(T(Inf), codom), 𝒪, a), expected)
        @test cmp(project(𝒪, dom, codom, T)(a), expected)
        isnothing(inplace!) || @test cmp(inplace!(fill(T(Inf), codom), a), expected)
    end
    return nothing
end

function test_valued_operator(𝒪)
    @test 𝒪(2.0) isa 𝒪{Float64}
    @test value(𝒪(2.0)) == 2.0
    @test 𝒪(2.0, 3.0) == 𝒪((2.0, 3.0))
    @test value(𝒪(2.0, 3.0)) == (2.0, 3.0)
    @test_throws ArgumentError 𝒪(())
    @test_throws ArgumentError 𝒪()
    return nothing
end

function _calculus_test_algebra(𝒪)
    @test order(𝒪(1)) == 1
    @test order(𝒪(1, 2)) == (1, 2) == order(𝒪((1, 2)))
    @test 𝒪(1, 2) == 𝒪((1, 2))
    @test 𝒪(1) * 𝒪(1) == 𝒪(1)^2 == 𝒪(2)
    @test 𝒪(2) * 𝒪(3) == 𝒪(5)
    @test 𝒪((1, 2)) * 𝒪((3, 1)) == 𝒪((4, 3))
    @test 𝒪(2)^3 == 𝒪(6)
    @test 𝒪(1)^0 == 𝒪(0)
    @test 𝒪((1, 2))^3 == 𝒪((3, 6))
    @test 𝒪((1, 2))^(2, 3) == 𝒪((2, 6))
    @test_throws DomainError 𝒪(-1)
    @test_throws DomainError 𝒪((1, -1))
    @test_throws ArgumentError 𝒪(())
    @test_throws ArgumentError 𝒪()
end

# per column j: (head, remainder, total) norms of op(e_j), relative to |e_j|
function _calculus_chebyshev_columns(op, head, X_dom, X_codom; J = 80)
    return map(0:J-2) do j
        e = zeros(Chebyshev(J))
        e[j] = 1.0
        img = op(e)
        h, t, w = norm(project(img, head), X_codom), norm(img, X_codom), norm(e, X_dom)
        (h / w, (t - h) / w, t / w)
    end
end

# head columns j ≤ N: finite; tail columns: cross (head rows), tail (other rows)
function _calculus_test_chebyshev_factors((finite, cross, tail, total), X, N, cols, α = 1)
    s = Chebyshev(N)
    @test finite(X, s, α) ≈ maximum(c[1] for c ∈ cols[1:N+1])   rtol=1e-12
    @test cross(X, s, α)  ≈ maximum(c[1] for c ∈ cols[N+2:end]) rtol=1e-12
    @test tail(X, s, α)   ≈ maximum(c[2] for c ∈ cols[N+2:end]) rtol=1e-12
    @test total(X, s, α)  ≈ maximum(c[3] for c ∈ cols)          rtol=1e-12
end

# input errors (finite, tail, total) = (0.5, 0.25, 0.75)
function _calculus_test_triangular(r, (finite, cross, tail, total), X, s, α = 1)
    κf, κc, κt, κo = finite(X, s, α), cross(X, s, α), tail(X, s, α), total(X, s, α)
    @test finite_error(r) == κf * 0.5 + κc * 0.25
    @test tail_error(r) == κt * 0.25
    @test total_error(r) == min(κo * 0.75, κf * 0.5 + κc * 0.25 + κt * 0.25)
end

desym(a) = Projection(desymmetrize(space(a))) * a

# generic sequence of a symmetric space
symseq(s) = Projection(s) * Sequence(desymmetrize(s), [complex(sin(i), cos(2i)) for i ∈ 1:dimension(desymmetrize(s))])

# g·a on a full space
act(g::GroupElement, a) = Sequence(space(a), [cispi(float(RadiiPolynomial._angle(g.cocycle, k))) * a[g.lattice_aut(k)] for k ∈ indices(space(a))])

# no angle makes g a symmetry of a: g·a is not parallel to a
function isdropped(g::GroupElement, a)
    b, c = coefficients(act(g, a)), coefficients(a)
    return !isapprox(abs(sum(conj.(b) .* c)), sqrt(sum(abs2, b) * sum(abs2, c)); rtol = 1e-8)
end

# the image of a symmetric sequence agrees with the one computed on the full space
function test_image_symmetry(A, a; dropped = ())
    codom = codomain(A, space(a))
    full = A * desym(a)
    @testset let A = A, dom = space(a)
        @test space(A * a) == codom
        @test isapprox(Projection(codom) * full, A * a; atol = 1e-10)
        @test isapprox(desym(A * a), full; atol = 1e-10)
        @test all(g -> isdropped(g, full), dropped)
    end
    return nothing
end

_isguaranteed(a::InfiniteSequence) = all(isguaranteed, sequence(a)) & isguaranteed(sequence_norm(a)) & isguaranteed(finite_error(a)) &
    isguaranteed(tail_error(a)) & isguaranteed(total_error(a))
