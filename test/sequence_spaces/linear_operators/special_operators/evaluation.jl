function test_evaluation(a, x, v; cmp = ==)
    s₀ = codomain(Evaluation(x), space(a))
    P = project(Evaluation(x), space(a), s₀, typeof(v))
    c = Sequence(s₀, [v])
    @testset let x = x, dom = space(a)
        @test cmp(P(a), c)
        @test cmp(evaluate!(fill(typeof(v)(Inf), s₀), a, x), c)
        @test cmp(mul!(fill(typeof(v)(Inf), s₀), P, a), c)
        @test cmp(a(x), v)
        @test cmp(evaluate(a, x), v)
        @test cmp(Evaluation(x) * a, v)
    end
    return nothing
end

# compares with the evaluation of the desymmetrized sequence
function test_symmetric_evaluation(a, x)
    full = Projection(desymmetrize(space(a))) * a
    c = evaluate(a, x)
    cfull = evaluate(full, x)
    @test desymmetrize(space(c)) == space(cfull)
    @test all(k -> isapprox(c[k], cfull[k]; atol = 1e-12), indices(space(c)))
    @test all(k -> isapprox(RadiiPolynomial.getcoefficient(c, (space(cfull), k)), cfull[k]; atol = 1e-12), indices(space(cfull)))
    return c
end

@testset "Evaluation" begin

    @testset "Constructors and value" begin
        @test Evaluation(1.0) isa Evaluation{Float64}
        @test value(Evaluation(1.0)) == 1.0
        @test Evaluation(nothing) isa Evaluation{Nothing}
        @test value(Evaluation(nothing)) === nothing
        @test Evaluation(1.0, nothing, 2.0) == Evaluation((1.0, nothing, 2.0))
        @test value(Evaluation(1.0, nothing, 2.0)) == (1.0, nothing, 2.0)
        @test_throws ArgumentError Evaluation()

        # the inner value wins
        @test Evaluation(0.5) * Evaluation(0.25) == Evaluation(0.25)
        @test Evaluation(0.5) * Evaluation(nothing) == Evaluation(nothing) * Evaluation(0.5) == Evaluation(0.5)
        @test Evaluation(0.5)^2 == Evaluation(0.5)^3 == Evaluation(0.5)
        @test Evaluation(0.5, nothing) * Evaluation(nothing, 0.25) == Evaluation(0.5, 0.25)
        @test Evaluation(0.5, 1.0) * Evaluation(nothing, 0.25) == Evaluation(0.5, 0.25)
        a = Sequence(Taylor(2), [1.0, 1.0, 1.0])
        @test (Evaluation(0.5)^2) * a == Evaluation(0.5) * a == 1.75
        b = Sequence(Taylor(1) ⊗ Chebyshev(1), [1.0, 2.0, 3.0, 4.0])
        # all at once: a value; one by one: a constant sequence
        @test (Evaluation(0.5, nothing) * Evaluation(nothing, 0.25)) * b == (Evaluation(0.5, nothing) * (Evaluation(nothing, 0.25) * b))[(0, 0)]
    end

    @testset "domain, codomain and identity on $s" for (s, s₀, x) ∈ (
            (Taylor(2), Taylor(0), 2.0), (Fourier(1, 1.0), Fourier(0, 1.0), 0.0), (Chebyshev(2), Chebyshev(0), 0.4))
        @test domain(Evaluation(nothing), s) == codomain(Evaluation(nothing), s) == s
        @test domain(Evaluation(x), s) == UndefSpace()
        @test codomain(Evaluation(x), s) == s₀
        for T ∈ (Float64, ComplexF64)
            a = Sequence(s, T[1.0, 2.0, 3.0])
            @test evaluate(a, nothing) == a
            @test mul!(fill(T(Inf), s), Evaluation(nothing), a) == a
        end
    end

    @testset "Taylor" begin
        𝒯 = Taylor(2)
        a = Sequence(𝒯, [1.0, -2.0, 3.0])

        test_evaluation(a, 2.0, 9.0)
        @test evaluate!([Inf], a, 2.0) == [9.0]
        @test a(0.0) == 1.0
        @test coefficients(project(Evaluation(2.0), 𝒯, Taylor(0), Float64)) == [1.0 2.0 4.0]

        @test_throws ArgumentError evaluate!(Sequence(Taylor(1), [Inf, Inf]), a, 2.0)

        z = 1.0 + 2.0im
        @test a(z) ≈ 1.0 - 2.0*z + 3.0*z^2
        @test Sequence(𝒯, ComplexF64[1.0, -2.0, 3.0])(2.0) == 9.0 + 0.0im

        a_i = Sequence(𝒯, interval.([1.0, -2.0, 3.0]))
        @test in_interval(9.0, a_i(interval(2.0)))
        @test in_interval(9.0, a_i(interval(1.9, 2.1)))
    end

    @testset "Fourier" begin
        ω = 1.0
        ℱ = Fourier(1, ω)
        a = Sequence(ℱ, ComplexF64[1.0+1.0im, 2.0+0.0im, 1.0-1.0im])

        # a(0) = a₋₁ + a₀ + a₁
        test_evaluation(a, 0.0, 4.0 + 0.0im)
        @test coefficients(project(Evaluation(0.0), ℱ, Fourier(0, ω), ComplexF64)) == ComplexF64[1 1 1]

        # a(π) = a₀ - a₁ - a₋₁
        @test a(π) ≈ 0.0 atol=1e-12

        x = 0.7
        P = project(Evaluation(x), ℱ, Fourier(0, ω), ComplexF64)
        @test coefficients(P) ≈ [cis(-ω*x) cis(0.0*x) cis(ω*x)]
        @test (P * a)[0] ≈ a(x)

        T = 2π/ω
        @test a(0.37) ≈ a(0.37 + T)
        @test a(0.37) ≈ a(0.37 - 2T)

        a0 = Sequence(Fourier(0, ω), ComplexF64[3.0])
        @test a0(1.234) == a0(-5.6) == 3.0 + 0.0im

        @test Sequence(ℱ, [0.5, 1.0, 0.5])(0.3) isa ComplexF64

        @test in_interval(4.0 + 0.0im, Sequence(ℱ, interval.([1.0, 2.0, 1.0]))(interval(0.0)))
    end

    @testset "Chebyshev" begin
        # f(x) = a₀ + 2∑ₖ aₖ Tₖ(x)
        𝒞 = Chebyshev(2)
        a = Sequence(𝒞, [1.0, 2.0, 3.0])
        Tk(k, x) = cos(k*acos(x))

        test_evaluation(a, 0.4, a[0] + 2*a[1]*Tk(1, 0.4) + 2*a[2]*Tk(2, 0.4); cmp = ≈)

        for (x, v, row) ∈ ((1.0, 11.0, [1.0 2.0 2.0]), (-1.0, 3.0, [1.0 -2.0 2.0]), (0.0, -5.0, [1.0 0.0 -2.0]))
            @test a(x) == v
            @test coefficients(project(Evaluation(x), 𝒞, Chebyshev(0), Float64)) == row
        end

        a0 = Sequence(Chebyshev(0), [5.0])
        @test a0(0.3) == a0(-0.9) == 5.0
        @test Sequence(Chebyshev(1), [1.0, 2.0])(0.3) ≈ 1.0 + 2*2*0.3

        z = 0.3 + 0.2im
        @test a(z) ≈ a[0] + 2*a[1]*Tk(1, z) + 2*a[2]*Tk(2, z)

        @test in_interval(11.0, Sequence(𝒞, interval.([1.0, 2.0, 3.0]))(interval(1.0)))
    end

    @testset "TensorSpace (partial evaluation)" begin
        # the first index runs fastest
        a = Sequence(Taylor(1) ⊗ Fourier(1, 1.0), collect(1.0:6.0))
        @test a(2.0, nothing) == evaluate(a, (2.0, nothing)) == Sequence(Taylor(0) ⊗ Fourier(1, 1.0), [5.0, 11.0, 17.0])
        @test evaluate(a, (nothing, 0.0)) == Sequence(Taylor(1) ⊗ Fourier(0, 1.0), ComplexF64[9.0, 12.0])
        @test evaluate(a, (2.0, 0.0)) == 33.0 + 0.0im
        @test evaluate(a, (nothing, nothing)) == a

        d = Sequence(Fourier(1, 1.0) ⊗ Taylor(1), collect(1.0:6.0))
        @test evaluate(d, (0.0, nothing)) == Sequence(Fourier(0, 1.0) ⊗ Taylor(1), ComplexF64[6.0, 15.0])

        𝒯𝒞 = Taylor(1) ⊗ Chebyshev(0)
        e2 = Sequence(Taylor(1) ⊗ Chebyshev(2), collect(1.0:6.0))
        @test evaluate(e2, (nothing, 0.5)) == Sequence(𝒯𝒞, [-1.0, 0.0]) # T₁(0.5) = 0.5, T₂(0.5) = -0.5
        @test evaluate(e2, (nothing, 0.0)) == Sequence(𝒯𝒞, [-9.0, -10.0])
        e1 = Sequence(Taylor(1) ⊗ Chebyshev(1), collect(1.0:4.0))
        @test evaluate(e1, (nothing, -1.0)) == Sequence(𝒯𝒞, [-5.0, -6.0])
        @test evaluate(e1, (nothing, 1.0)) == Sequence(𝒯𝒞, [7.0, 10.0])
        @test evaluate(e1, (nothing, 0.3)) ≈ Sequence(𝒯𝒞, [1.0 + 2*0.3*3.0, 2.0 + 2*0.3*4.0])
        e0 = Sequence(𝒯𝒞, [1.0, 2.0])
        @test evaluate(e0, (nothing, 0.3)) == e0
    end

    @testset "CartesianSpace" begin
        a = Sequence(Taylor(1)^2 × Fourier(1, 1.0), collect(1.0:7.0))
        v = evaluate(a, 0.5)
        @test v isa Vector{ComplexF64}
        @test v[1:2] == [2.0, 5.0] # 1 + 2x and 3 + 4x
        @test v == vcat(component(a, 1)(0.5), component(a, 2)(0.5))
        @test evaluate!(fill(complex(Inf), 3), a, 0.5) == v
        @test evaluate(a, nothing) == a
    end

    @testset "SymmetricSpace" begin
        s = evensym(Taylor(4))
        @test indices(s) == 0:2:4
        a = Sequence(s, [1.0, 2.0, 3.0])
        full = Projection(desymmetrize(s)) * a
        @test full == Sequence(Taylor(4), [1.0, 0.0, 2.0, 0.0, 3.0])
        cs = codomain(Evaluation(0.3), s)
        @test desymmetrize(cs) == Taylor(0)
        @test indices(cs) == 0:0
        @test a(0.3) == full(0.3) == 1.0 + 2*0.3^2 + 3*0.3^4
        @test evaluate(a, nothing) == a

        a2 = Sequence(oddsym(Fourier(2, 1.0)), ComplexF64[1.0, 2.0])
        @test a2(0.4) ≈ (Projection(Fourier(2, 1.0)) * a2)(0.4)

        a3 = Sequence(oddsym(Chebyshev(3)), [1.0, 2.0])
        full3 = Projection(Chebyshev(3)) * a3
        @test full3 == Sequence(Chebyshev(3), [0.0, 1.0, 0.0, 2.0])
        @test a3(0.5) == full3(0.5) == -3.0

        s4 = d4sym(Fourier(1, 1.0) ⊗ Fourier(1, 1.0))
        a4 = Sequence(s4, ComplexF64[1.0, 2.0, 3.0])
        x = (0.3, 0.4)
        @test a4(x...) ≈ (Projection(desymmetrize(s4)) * a4)(x...)
        cs4 = codomain(Evaluation(x), s4)
        @test desymmetrize(cs4) == Fourier(0, 1.0) ⊗ Fourier(0, 1.0)
        @test indices(cs4) == [(0, 0)]
        @test symmetry(cs4) == symmetry(s4)

        @test domain(Evaluation((0.3, nothing)), s4) == UndefSpace()
        @test domain(Evaluation((nothing, nothing)), s4) == s4

        s5 = Chebyshev(3) ⊗ Chebyshev(2) ⊗ evensym(Fourier(2, 1.0))
        a5 = Sequence(s5, [sin(k) for k ∈ 1:dimension(s5)])
        full5 = Projection(desymmetrize(s5)) * a5
        test_symmetric_evaluation(a5, (0.3, nothing, 0.7))
        test_symmetric_evaluation(a5, (nothing, -0.4, nothing))
        @test a5(0.3, -0.4, 0.7) ≈ full5(0.3, -0.4, 0.7)
        @test evaluate(a5, (nothing, nothing, nothing)) == a5

        a6 = Sequence(Chebyshev(0) ⊗ evensym(Fourier(2, 1.0)), [1.0, 2.0, 3.0])
        @test evaluate(a6, (0.3, nothing)) == a6

        s7 = oddsym(Chebyshev(3)) ⊗ evensym(Fourier(2, 1.0))
        a7 = Sequence(s7, ComplexF64[1.0, 2.0im, 3.0, 4.0im, 5.0, 6.0im])
        test_symmetric_evaluation(a7, (0.5, nothing))
        test_symmetric_evaluation(a7, (nothing, 0.4))
        @test a7(0.5, 0.4) ≈ (Projection(desymmetrize(s7)) * a7)(0.5, 0.4)

        # symmetries acting trivially on the evaluated variables are kept
        a9 = Sequence(Chebyshev(2) ⊗ oddsym(Fourier(2, 1.0)), ComplexF64[1.0, 2.0im, 3.0, 4.0im, 5.0, 6.0im])
        @test indices(space(test_symmetric_evaluation(a9, (0.3, nothing)))) == [(0, 1), (0, 2)]

        # an element with a phase on the evaluated variable is dropped
        a10 = Sequence(oddsym(Chebyshev(3)) ⊗ oddsym(Fourier(2, 1.0)), ComplexF64[1.0, 2.0im, 3.0, 4.0im])
        @test indices(space(test_symmetric_evaluation(a10, (0.5, nothing)))) == [(0, 1), (0, 2)]
        @test indices(space(test_symmetric_evaluation(a10, (nothing, 0.4)))) == [(1, 0), (3, 0)]

        # D₄: only the axis reflection survives
        s11 = d4sym(Fourier(2, 1.0) ⊗ Fourier(2, 1.0))
        a11 = Sequence(s11, ComplexF64[(1 + 0.4im) / (1 + sum(abs, k))^2 for k ∈ indices(s11)])
        @test indices(space(test_symmetric_evaluation(a11, (0.3, nothing)))) == [(0, 0), (0, 1), (0, 2)]
        @test indices(space(test_symmetric_evaluation(a11, (nothing, 0.3)))) == [(0, 0), (1, 0), (2, 0)]

        @testset "slice mapped to itself" begin
            F, T, C = Fourier(2, 1.0), Taylor(3), Chebyshev(3)
            F₀ = Fourier(0, 1.0)
            elem(β, θ, φ) = GroupElement(LatticeAut(β), Cocycle(θ, Rational{Int}[φ...]))

            # a(-x₁, -x₂) = a(x₁, x₂)
            sg = SymmetricSpace(F ⊗ F, Group(elem([-1 0 ; 0 -1], 0//1, (0, 0))))
            @test codomain(Evaluation(0.0, nothing), sg) == codomain(Evaluation(π, nothing), sg) == SymmetricSpace(F₀ ⊗ F, symmetry(sg))
            @test codomain(Evaluation(nothing, 0.0), sg) == SymmetricSpace(F ⊗ F₀, symmetry(sg))
            # not known to be 0 or half a period
            @test codomain(Evaluation(interval(-0.1, 0.1), nothing), sg) == SymmetricSpace(F₀ ⊗ F)
            @test symmetry(codomain(Evaluation(π, nothing), SymmetricSpace(Fourier(2, 2.0) ⊗ F, symmetry(sg)))) == RadiiPolynomial._trivial_symmetry(Val(2))
            test_image_symmetry(Evaluation(0.0, nothing), symseq(sg))
            test_image_symmetry(Evaluation(π, nothing), symseq(sg))
            test_image_symmetry(Evaluation(0.3, nothing), symseq(sg); dropped = (elem([1 0 ; 0 -1], 0//1, (0, 0)),))

            # a(x₁ + π, x₂ + π) = a(x₁, x₂)
            sh = SymmetricSpace(F ⊗ F, Group(elem([1 0 ; 0 1], 0//1, (1, 1))))
            @test codomain(Evaluation(0.0, nothing), sh) == SymmetricSpace(F₀ ⊗ F)
            test_image_symmetry(Evaluation(0.0, nothing), symseq(sh); dropped = (elem([1 0 ; 0 1], 0//1, (0, 1)),))

            # a(-x₁ - π, x₂) = a(x₁, x₂) fixes x₁ = π/2 only
            sr = SymmetricSpace(F ⊗ F, Group(elem([-1 0 ; 0 1], 0//1, (1, 0))))
            @test codomain(Evaluation(0.0, nothing), sr) == codomain(Evaluation(π, nothing), sr) == SymmetricSpace(F₀ ⊗ F)

            # an odd function vanishes at 0: the elements with θ = 0 remain
            for s ∈ (oddsym(F) ⊗ T, oddsym(T) ⊗ F, oddsym(C) ⊗ F)
                @test codomain(Evaluation(0.0, nothing), s) == SymmetricSpace(codomain(Evaluation(0.0, nothing), desymmetrize(s)))
                @test iszero(Evaluation(0.0, nothing) * symseq(s))
                @test dimension(codomain(Evaluation(0.3, nothing), s)) == dimension(desymmetrize(s)[2])
                test_image_symmetry(Evaluation(0.0, nothing), symseq(s))
                test_image_symmetry(Evaluation(0.3, nothing), symseq(s))
            end
            @test codomain(Evaluation(0.0, nothing), oddsym(F) ⊗ evensym(F)) == F₀ ⊗ evensym(F)
            @test indices(codomain(Evaluation(0.0, nothing), oddsym(F) ⊗ oddsym(F))) == indices(F₀ ⊗ evensym(F))
            for s ∈ (evensym(T) ⊗ oddsym(F), evensym(C) ⊗ evensym(T))
                @test symmetry(codomain(Evaluation(0.0, nothing), s)) == symmetry(s)
                test_image_symmetry(Evaluation(0.0, nothing), symseq(s))
            end

            # the sum with the input keeps its group
            sc = evensym(F) ⊗ evensym(F)
            u = symseq(sc)
            E = project(Evaluation(0.0, 0.0), sc, codomain(Evaluation(0.0, 0.0), sc), ComplexF64)
            @test space(u(0.0, 0.0) + u) == space(E * u + u) == space(evaluate(u, (0.0, nothing)) + u) == sc
            @test codomain(Evaluation(0.3, 0.4), sc) == RadiiPolynomial._zero_space(sc)

            sd = d4sym(F ⊗ F)
            @test codomain(Evaluation(0.0, nothing), sd) == evensym(F₀) ⊗ evensym(F)
            @test codomain(Evaluation(0.3, nothing), sd) == F₀ ⊗ evensym(F)
            test_image_symmetry(Evaluation(0.0, nothing), symseq(sd))
            test_image_symmetry(Evaluation(nothing, π), symseq(sd))
        end

        aI = Sequence(interval(s5), interval.(coefficients(a5)))
        @test in_interval(real(full5(0.3, -0.4, 0.7)), real(aI(interval(0.3), interval(-0.4), interval(0.7))))
        cI = evaluate(aI, (interval(0.3), nothing, interval(0.7)))
        c5 = evaluate(a5, (0.3, nothing, 0.7))
        @test all(k -> in_interval(real(c5[k]), real(cI[k])), indices(space(cI)))
    end

    @testset "InfiniteSequence: the point must lie in the domain of convergence" begin
        ν₂, ν₁ = Ell1(GeometricWeight(2.0)), Ell1()
        exact_error(a, X) = InfiniteSequence(a, X; finite_error = 0.0, tail_error = 0.0, total_error = 0.0)
        𝒯, ℱ, 𝒞 = Sequence(Taylor(2), [1.0, 1.0, 1.0]), Sequence(Fourier(1, 1.0), ComplexF64[0.5, 1.0, 0.5]), Sequence(Chebyshev(2), [1.0, 1.0, 1.0])
        encloses(v) = y -> in_interval(v, y)
        # Taylor: |x| ≤ ν. Fourier: |ω Im(x)| ≤ log(ν). Chebyshev: Bernstein ellipse ν
        for (a, x, check, outside) ∈ (
                (exact_error(𝒯, ν₂), 1.5, encloses(1.0 + 1.5 + 1.5^2), (3.0,)),
                (InfiniteSequence(𝒯, ν₁), 1.0, encloses(3.0), (1.5,)),
                (exact_error(ℱ, ν₂), 0.3 + 0.5im, y -> y isa Complex, (0.3 + 1.0im,)),
                (InfiniteSequence(ℱ, ν₁), 0.3, y -> y isa Complex, (0.3 + 0.1im,)),
                (exact_error(𝒞, ν₂), 0.5, encloses(1.0), (2.0, 2.0im)),
                (InfiniteSequence(𝒞, ν₁), 1.0, encloses(5.0), (0.5im, 1.5)),
                (exact_error(Sequence(evensym(Taylor(4)), [1.0, 2.0, 3.0]), ν₂), 1.5, encloses(1.0 + 2*1.5^2 + 3*1.5^4), (3.0,)))
            @test check(evaluate(a, x))
            for y ∈ outside
                @test_throws DomainError evaluate(a, y)
            end
        end

        @test space(evaluate(InfiniteSequence(𝒯, ν₁), nothing)) == Taylor(2)

        t = exact_error(Sequence(Taylor(1) ⊗ Taylor(1), [1.0, 1.0, 1.0, 1.0]), Ell1((GeometricWeight(2.0), GeometricWeight(2.0))))
        @test space(evaluate(t, (0.5, nothing))) == Taylor(0) ⊗ Taylor(1)
        @test_throws DomainError evaluate(t, (3.0, 0.5))

        # the derivative is in unweighted ℓ¹: closed unit polydisk
        Dt = differentiate(InfiniteSequence(interval(sequence(t)), Ell1((GeometricWeight(interval(2.0)), GeometricWeight(interval(2.0))))), (1, 0))
        @test in_interval(1.5, evaluate(Dt, (interval(0.5), interval(0.5))))
        @test_throws DomainError evaluate(Dt, (interval(1.5), interval(0.5)))

        g = InfiniteSequence(𝒯, Ell1(AlgebraicWeight(2.0)))
        @test_throws DomainError evaluate(g, 0.5)
        @test space(evaluate(g, nothing)) == Taylor(2)
    end

end
