# compares with the product of the desymmetrized sequences
function _check_projected_multiplication(a, x, ::Type{T}) where {T}
    ax = a * x
    M = project(Multiplication(a), space(x), space(ax), T)
    @test M * x ≈ ax
    full = (Projection(desymmetrize(space(a))) * a) * (Projection(desymmetrize(space(x))) * x)
    @test all(k -> isapprox(RadiiPolynomial.getcoefficient(M * x, (space(full), k)), full[k]; atol = 1e-12), indices(space(full)))
    return M
end

@testset "Multiplication" begin
    @testset "arithmetic acts on the underlying sequence" begin
        a = Sequence(Taylor(2), [1.0, -1.0, 1.0])
        ℳ = Multiplication(a)
        for (𝒪, expected) ∈ ((ℳ*ℳ, a*a), (ℳ∘ℳ, a*a), (ℳ-(-ℳ), a+a), (1-ℳ, 1-a), (ℳ^2, a*a), (2\ℳ, 2\a))
            @test sequence(𝒪) == expected
        end
    end

    @testset "action == convolution" begin
        s = Taylor(1) ⊗ Taylor(1)
        cos_ℱ = Sequence(Fourier(1, 1.0), [0.5, 0.0, 0.5])
        a_𝒞 = Sequence(Chebyshev(2), [1.0, 0.5, 0.5])
        cos_e = Sequence(evensym(Fourier(1, 1.0)), [0.0, 0.5])
        for (a, b, expected) ∈ (
                # (1 - x + x²)(2 + 3x) = 2 + x - x² + 3x³
                (Sequence(Taylor(2), [1.0, -1.0, 1.0]), Sequence(Taylor(1), [2.0, 3.0]), Sequence(Taylor(3), [2.0, 1.0, -1.0, 3.0])),
                # cos²(t) = 1/2 + 1/2 cos(2t)
                (cos_ℱ, cos_ℱ, Sequence(Fourier(2, 1.0), [0.25, 0.0, 0.5, 0.0, 0.25])),
                (cos_e, cos_e, Sequence(evensym(Fourier(2, 1.0)), [0.5, 0.0, 0.25])),
                # cₖ = Σⱼ a_{|k-j|} a_{|j|}
                (a_𝒞, a_𝒞, Sequence(Chebyshev(4), [2.0, 1.5, 1.25, 0.5, 0.25])),
                # (1 + 2x + 3y + 4xy)(1 + xy) = 1 + 2x + 3y + 5xy + 2x²y + 3xy² + 4x²y²
                (Sequence(s, [1.0, 2.0, 3.0, 4.0]), Sequence(s, [1.0, 0.0, 0.0, 1.0]),
                    Sequence(Taylor(2) ⊗ Taylor(2), [1.0, 2.0, 0.0, 3.0, 5.0, 2.0, 0.0, 3.0, 4.0])),
                # ((1+i) + 2x)(1 + ix) = (1+i) + (1+i)x + 2ix²
                (Sequence(Taylor(1), ComplexF64[1.0+1.0im, 2.0]), Sequence(Taylor(1), ComplexF64[1.0, 1.0im]),
                    Sequence(Taylor(2), ComplexF64[1.0+1.0im, 1.0+1.0im, 2.0im])))
            @test b * a == a * b == expected
            test_action(Multiplication(a), b, expected)
        end

        # (1 + 2x)(3 + 4x) = 3 + 10x + 8x²
        ai, bi = Sequence(Taylor(1), interval.([1.0, 2.0])), Sequence(Taylor(1), interval.([3.0, 4.0]))
        @test Multiplication(ai)(bi) == bi * ai == Sequence(Taylor(2), interval.([3.0, 10.0, 8.0]))
        ci = Sequence(Fourier(1, 1.0), Complex{Interval{Float64}}.([0.5, 0.0, 0.5]))
        @test Multiplication(ci)(ci) == ci * ci == Sequence(Fourier(2, 1.0), Complex{Interval{Float64}}.([0.25, 0.0, 0.5, 0.0, 0.25]))

        # column j = the sequence shifted by j
        @test coefficients(project(Multiplication(Sequence(Taylor(1), [2.0, 3.0])), Taylor(1), Taylor(2), Float64)) == [2.0 0.0 ; 3.0 2.0 ; 0.0 3.0]
    end

    @testset "symmetric domain with a non-trivial cocycle" begin
        # x₋₁ = -x₁, so (a*x)₁ = (a₀ - a₂) x₁
        a = Sequence(evensym(Fourier(2, 1.0)), [1.0, 0.0, 1.0])
        x = Sequence(oddsym(Fourier(1, 1.0)), [1.0im])
        M = _check_projected_multiplication(a, x, ComplexF64)
        @test coefficients(M) == [0.0; 0.0; 1.0;;]
        # a_k = iᵏ a₋ₖ
        Gp = Group(GroupElement(LatticeAut([-1;;]), Cocycle(0//1, Rational{Int}[1//2])))
        sp = SymmetricSpace(Fourier(1, 1.0), Gp)
        ap = Sequence(sp, ComplexF64[1.0, 1.0])
        xp = Sequence(sp, ComplexF64[0.0, 1.0])
        _check_projected_multiplication(ap, xp, ComplexF64)
        @test ap * xp == Sequence(SymmetricSpace(Fourier(2, 1.0), Gp), ComplexF64[-2.0im, 1.0, 1.0])
        sI1 = interval(evensym(Fourier(1, 1.0)))
        sI2 = interval(evensym(Fourier(2, 1.0)))
        aI = Sequence(sI1, interval.([0.0, 0.5]))
        PI = project(Multiplication(aI), sI1, sI2, Interval{Float64})
        @test all(isguaranteed, coefficients(PI))
        @test all(in_interval.([0.5, 0.0, 0.25], coefficients(PI * aI)))
    end

    @testset "mixed symmetric and plain factors" begin
        ℱ = Fourier(2, 1.0)
        es = evensym(ℱ)
        c = Sequence(ℱ, [0.0, 0.3, 1.0, 0.3, 0.0]) # even
        ce = project(c, es)
        x = Sequence(es, [1.0, 0.5, 0.2])
        xf = project(x, ℱ)
        @test space(c * x) == space(ce * xf) == Fourier(4, 1.0)
        @test c * x == ce * xf == c * xf
        @test x * c ≈ c * xf
        @test Multiplication(c) * x == c * x
        @test coefficients(project(Multiplication(ce), ℱ, ℱ)) == coefficients(project(Multiplication(c), ℱ, ℱ))
        @test Multiplication(ce) * Projection(ℱ) == Multiplication(c) * Projection(ℱ)
        cn = Sequence(ℱ, [0.1, -0.2, 1.0, 0.4, 0.3])
        M = Projection(es) * Multiplication(cn)
        @test domain(M) == Fourier(4, 1.0) && codomain(M) == es
        @test coefficients(M) ≈ coefficients(Projection(es) * project(Multiplication(cn), Fourier(4, 1.0), ℱ))
        @test coefficients(Multiplication(cn) * Projection(es)) ≈ coefficients(project(Multiplication(cn), ℱ, Fourier(4, 1.0)) * Projection(es))
        @test project(Multiplication(cn), es, es) * x ≈ project(cn * xf, es)
        ℱi, esi = interval(ℱ), interval(es)
        cei = Sequence(esi, interval.(coefficients(ce)))
        Pi = project(Multiplication(cei), esi, ℱi)
        @test all(isguaranteed, coefficients(Pi))
        @test all(in_interval.(coefficients(project(Multiplication(ce), es, ℱ)), coefficients(Pi)))
        @test all(isguaranteed, coefficients(cei * Sequence(ℱi, interval.(coefficients(xf)))))
    end

    @testset "cartesian space: unsupported" begin
        @test_throws DomainError domain(Multiplication(Sequence(Taylor(2), [1.0, -1.0, 1.0])), Taylor(2)^2)
    end

    @testset "domain symmetry keeps the multiplier's phase" begin
        # the domain carries the phase φ, not -φ; they differ when 2φ ≢ 0
        P = RadiiPolynomial.StaticArrays.SMatrix{3,3,Int}([0 0 1; 1 0 0; 0 1 0])
        φ = RadiiPolynomial.StaticArrays.SVector{3,Rational{Int}}(2//3, 2//3, 2//3)
        G = Group(GroupElement(LatticeAut(P), Cocycle(0//1, φ)))
        @test length(elements(G)) == 3

        V = Fourier(2, 1.0) ⊗ Fourier(2, 1.0) ⊗ Fourier(2, 1.0)
        G_dom = RadiiPolynomial._preimage_symmetry(*, V, G, G)
        @test RadiiPolynomial._image_symmetry(*, V, G, G_dom) == G
        @test G_dom == G

        sG = SymmetricSpace(V, G)
        @test RadiiPolynomial.symmetry(RadiiPolynomial._domain(*, sG, sG)) == G

        # c_k = α_g(k) c_{β_g(k)}
        coeffs(s) = ComplexF64[(1 + 0.3im) / (1 + sum(abs, k))^2 for k ∈ indices(s)]
        a = Projection(V) * Sequence(sG, coeffs(sG))
        b = Projection(V) * Sequence(SymmetricSpace(V, G_dom), coeffs(SymmetricSpace(V, G_dom)))
        c = a * b
        worst = maximum(elements(G)) do g
            maximum(indices(space(c))) do k
                βk = g.lattice_aut(k)
                all(abs.(βk) .≤ order(space(c))) || return 0.0
                abs(c[k] - cispi(RadiiPolynomial._angle(g.cocycle, k)) * c[βk])
            end
        end
        @test worst < 1e-12
    end

    @testset "complex cocycle factors" begin
        # a₋ₖ = e^{iπk/3} aₖ: complex off the representatives
        ℱ = Fourier(2, 1.0)
        c = SymmetricSpace(ℱ, Group(GroupElement(LatticeAut([-1;;]), Cocycle(0//1, Rational{Int}[1//3]))))
        a = Sequence(c, [1.0, 2.0, 3.0])
        @test eltype(project(Multiplication(a), ℱ, Fourier(4, 1.0))) == ComplexF64
        @test eltype(project(Multiplication(a), c, Fourier(4, 1.0))) == ComplexF64
        @test eltype(project(Multiplication(Sequence(ℱ, [1, 2, 3, 4, 5])), ℱ, Fourier(4, 1.0), Int)) == Int
    end

    @testset "InfiniteSequence" begin
        ν, e = interval(2.0), interval(1e-3)
        X = Ell1(GeometricWeight(ν))
        ā = Sequence(Taylor(2), interval.([1.0, 0.5, 0.25]))
        a = InfiniteSequence(ā, X; total_error = e)
        ℳ = Multiplication(a)

        @test sequence(ℳ) === a
        @test eltype(ℳ) == eltype(typeof(ℳ)) == Interval{Float64}
        @test sequence(ℳ * ℳ + 2ℳ - ℳ^2 + I) isa InfiniteSequence
        @test isequal_interval(total_error(ℳ * ā), total_error(a * ā))

        @test isequal_interval(opnorm(ℳ, X), norm(a))
        @test isequal_interval(opnorm(InfiniteLinearOperator(ℳ, X)), norm(a))
        @test_throws DomainError opnorm(ℳ, Ell1(GeometricWeight(interval(3.0))))

        C = project(ℳ, Taylor(4), Taylor(4))
        @test all(isthinzero, C[i,j] for i ∈ 0:4, j ∈ 0:4 if j > i)
        @test all(isequal_interval(C[i,j], ā[i-j] + interval(-e, e) / ν^(i-j)) for i ∈ 0:4, j ∈ 0:4 if 0 ≤ i-j ≤ 2)
        @test all(isequal_interval(C[i,j], interval(-e, e) / ν^(i-j)) for i ∈ 0:4, j ∈ 0:4 if i-j > 2)

        # tail error only: the stored coefficients are exact
        C = project(Multiplication(InfiniteSequence(ā, X; tail_error = e)), Taylor(4), Taylor(4))
        @test C[0:2,0:2] == coefficients(project(Multiplication(ā), Taylor(2), Taylor(2)))
        @test isequal_interval(C[4,0], interval(-e, e) / ν^4)

        # each perturbation δ = ± e/w_k e_k, of norm e, is enclosed
        Gp = Group(GroupElement(LatticeAut([-1;;]), Cocycle(0//1, Rational{Int}[1//2])))
        sym(s) = SymmetricSpace(s, Gp)
        spaces = [(Taylor(1), Taylor(3), Taylor(4)), (Chebyshev(1), Chebyshev(2), Chebyshev(3)),
            (Fourier(1, 1.0), Fourier(2, 1.0), Fourier(3, 1.0)), (sym(Fourier(1, 1.0)), sym(Fourier(2, 1.0)), sym(Fourier(3, 1.0))),
            (sym(Fourier(1, 1.0)), sym(Fourier(2, 1.0)), Fourier(3, 1.0)), (sym(Fourier(1, 1.0)), Fourier(2, 1.0), sym(Fourier(3, 1.0))),
            (Taylor(1) ⊗ Chebyshev(1), Taylor(2) ⊗ Chebyshev(1), Taylor(2) ⊗ Chebyshev(2))]
        @testset "$s" for (s, dom, codom) ∈ spaces
            Y = s isa TensorSpace ? Ell1() : X
            b̄ = Sequence(s, interval.(ComplexF64[1 / (1 + k) for k ∈ 1:dimension(s)]))
            C = project(Multiplication(InfiniteSequence(b̄, Y; total_error = e)), dom, codom)
            big = RadiiPolynomial.oforder(s, order(dom) .+ order(codom))
            for k ∈ indices(big), σ ∈ (1, -1, im)
                δ = zeros(eltype(b̄), big)
                δ[k] = σ
                δ = δ * (e / norm(δ, Y))
                D = project(Multiplication(b̄ + δ), dom, codom)
                @test all(issubset_interval.(coefficients(D), coefficients(C)))
            end
        end

        # with a tail, the codomain is undefined, and so is the domain except for Taylor
        𝒯, Π = Taylor(3), Projection(Taylor(3))
        @test codomain(ℳ, 𝒯) == UndefSpace()
        @test domain(ℳ, 𝒯) == 𝒯
        @test ℳ * Π isa ComposedOperator
        # up to the rounding of the product with the projection
        same(A, B) = (domain(A) == domain(B)) & (codomain(A) == codomain(B)) & all(issubset_interval.(coefficients(B), coefficients(A))) &
            (inf.(coefficients(A)) ≈ inf.(coefficients(B))) & (sup.(coefficients(A)) ≈ sup.(coefficients(B)))
        @test all(A -> same(A, project(ℳ, 𝒯, 𝒯)), (Π * ℳ, Π * (ℳ * Π), Π * ℳ * Π, Π * InfiniteLinearOperator(ℳ, X) * Π))
        @test sup(total_error(InfiniteLinearOperator(ℳ, X) * a)) ≈ sup(total_error(a * a))
        ℱ = Fourier(2, 1.0)
        Πℱ = Projection(ℱ)
        𝒩 = Multiplication(InfiniteSequence(Sequence(Fourier(1, 1.0), interval.([0.5, 1.0, 0.5])), X; total_error = e))
        @test codomain(𝒩, ℱ) == domain(𝒩, ℱ) == UndefSpace()
        @test domain(Multiplication(InfiniteSequence(Sequence(Taylor(1) ⊗ Fourier(1, 1.0), interval.(ones(6))), Ell1(); total_error = e)), Taylor(1) ⊗ ℱ) == UndefSpace()
        @test 𝒩 * Πℱ isa ComposedOperator
        @test Πℱ * 𝒩 isa ComposedOperator
        @test all(A -> same(A, project(𝒩, ℱ, ℱ)), (Πℱ * 𝒩 * Πℱ, Πℱ * (𝒩 * Πℱ)))
        @test 𝒩 ∘ 𝒩 isa Multiplication
        @test same(project(𝒩 ∘ 𝒩, ℱ, ℱ), project(𝒩 * 𝒩, ℱ, ℱ))
        # without a tail, as for a `Sequence`
        𝒩₀ = Multiplication(InfiniteSequence(sequence(sequence(𝒩)), X; finite_error = e))
        @test codomain(𝒩₀, ℱ) == domain(𝒩₀, ℱ) == Fourier(3, 1.0)
        @test same(𝒩₀ * Πℱ, project(𝒩₀, ℱ, Fourier(3, 1.0)))

        # without intervals, the error is dropped
        b = InfiniteSequence(Sequence(Taylor(1), [1.0, 0.5]), Ell1(); total_error = 0.1)
        @test project(Multiplication(b), Taylor(2), Taylor(2)) == project(Multiplication(sequence(b)), Taylor(2), Taylor(2))
    end
end
