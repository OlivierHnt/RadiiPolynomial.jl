@testset "Refinement" begin

    @testset "envelope primitives: the box in interval, its midpoint in float" begin
        # a coefficient below the envelope μ lies in the box [-μ, μ]
        box = RadiiPolynomial._envelope_box(Interval{Float64}, interval(0.5))
        @test inf(box) == -0.5
        @test sup(box) == 0.5

        cbox = RadiiPolynomial._envelope_box(Complex{Interval{Float64}}, interval(0.5))
        @test in_interval(0.3, real(cbox))
        @test in_interval(-0.4, imag(cbox))

        @test RadiiPolynomial._envelope_box(Float64, interval(0.5)) === 0.0
        @test RadiiPolynomial._envelope_box(ComplexF64, interval(0.5)) === zero(ComplexF64)

        # the box of an envelope which is not guaranteed is not guaranteed either
        μ_ng = 1.0 * interval(0.5)
        @test !isguaranteed(μ_ng)
        @test !isguaranteed(RadiiPolynomial._envelope_box(Interval{Float64}, μ_ng))
        @test isguaranteed(box)

        # the ℓ¹ envelope is err/w and the ℓ² one carries the square root
        @test RadiiPolynomial._coefficient_bound(Ell1(), 1.0, 4.0) == 0.25
        @test RadiiPolynomial._coefficient_bound(Ell2(), 1.0, 4.0) == 0.5
    end

    @testset "polish!" begin
        noise(k) = (-1)^k * (1 + k % 3) # deterministic, of order 1
        decay = [2.0^-k for k ∈ 0:60]

        # the coefficients under the level, 64 ulps of the largest one by default, are zeroed
        a = polish!(Sequence(Chebyshev(60), decay .+ 1e-17 .* noise.(0:60)))
        K = findlast(!iszero, coefficients(a))
        @test 40 < K < 50
        @test coefficients(a)[1:K] == (decay .+ 1e-17 .* noise.(0:60))[1:K]
        @test polish!(copy(a)) == a

        # so is a plateau above a given level
        b = Sequence(Chebyshev(60), decay .+ 1e-8 .* noise.(0:60))
        @test polish!(copy(b)) == b
        @test 20 < findlast(!iszero, coefficients(polish!(copy(b), 1e-7))) < 30

        # a sequence which decays above the level is left as it is, whatever the decay
        algebraic = [inv((1.0 + k)^3) for k ∈ 0:60]
        for c ∈ (decay[1:41], algebraic, [k ≤ 20 ? 2.0^-k : 2.0^-20 * 1.1^-(k - 20) for k ∈ 0:60], [2.0^-k * (isodd(k) ? 0.01 : 1.0) for k ∈ 0:30])
            @test coefficients(polish!(Sequence(Taylor(length(c) - 1), copy(c)))) == c
        end

        # each direction of a tensor space, and each component of a cartesian space
        s = Taylor(8) ⊗ Chebyshev(60)
        t = polish!(Sequence(s, vec([50.0^-n * 2.0^-k + 1e-17 * noise(n + k) for n ∈ 0:8, k ∈ 0:60])))
        K₂ = maximum(k for n ∈ 0:8, k ∈ 0:60 if !iszero(t[(n, k)]))
        @test 40 < K₂ < 50
        @test all(!iszero(t[(0, k)]) for k ∈ 0:K₂)
        p = polish!(Sequence(Chebyshev(60)^2, [decay .+ 1e-17 .* noise.(0:60) ; algebraic]))
        @test component(p, 1) == a
        @test coefficients(component(p, 2)) == algebraic

        # a scalar space is left as it is
        z = Sequence(3.0)
        @test polish!(z) === z
    end
end
