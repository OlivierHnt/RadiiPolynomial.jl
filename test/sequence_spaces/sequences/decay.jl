@testset "Decay" begin

    @testset "the noise is read on the coefficients" begin
        # the rate is fitted on the indices before the noise, whatever its level
        noise(k) = (-1)^k * (1 + k % 3) # deterministic, of order 1
        for level ∈ (1e-16, 1e-10)
            a = Sequence(Chebyshev(80), [1.8^-k + level * noise(k) for k ∈ 0:80])
            @test rate(geometricweight(a)) ≈ 1.8 rtol=0.02
        end
        a = Sequence(Taylor(200), [(1.0 + k)^-3 + 1e-16 * noise(k) for k ∈ 0:200])
        @test rate(algebraicweight(a)) ≈ 3 rtol=0.02
        @test RadiiPolynomial.weight(a) isa AlgebraicWeight
    end

    @testset "a tensor space is fitted one direction at a time" begin
        noise(n, k) = (-1)^(n + k) * (1 + (n + 2k) % 3)
        a = Sequence(Taylor(8) ⊗ Chebyshev(60), vec([50.0^-n * 1.8^-k + 1e-16 * noise(n, k) for n ∈ 0:8, k ∈ 0:60]))
        @test all(isapprox.(rate.(geometricweight(a)), (50, 1.8); rtol = 0.02))

        # constant in the first direction: its coefficients past the first are at the level of the noise, a decay
        # at least as fast as the largest coefficient over the noise
        b = Sequence(Taylor(8) ⊗ Chebyshev(60), vec([(n == 0) * 1.8^-k + 1e-16 * noise(n, k) for n ∈ 0:8, k ∈ 0:60]))
        ν_T, ν_C = rate.(geometricweight(b))
        @test ν_T > 1e6
        @test ν_C ≈ 1.8 rtol=0.02

        # a direction of order 0 has no decay
        c = Sequence(Taylor(0) ⊗ Chebyshev(10), [2.0^-k for k ∈ 0:10])
        @test all(rate.(geometricweight(c)) .≈ (1, 2))
    end

    @testset "coefficients with no decay to read" begin
        # a coefficient equal to zero says nothing
        @test rate(geometricweight(Sequence(Taylor(5), zeros(6)))) == 1
        @test rate(geometricweight(Sequence(Taylor(0), [1.0]))) == 1
        @test rate(geometricweight(Sequence(Taylor(5), [1.0, 0, 0, 0, 0, 0]))) == 1
        @test rate(geometricweight(Sequence(Taylor(5), [1.0, 0.5, 0, 0, 0, 0]))) ≈ 2
        @test rate(geometricweight(Sequence(Chebyshev(20), [iseven(k) * 2.0^-k for k ∈ 0:20]))) ≈ 2
        @test rate(algebraicweight(Sequence(Taylor(5), zeros(6)))) == 0
    end

    @testset "interval and extended precision coefficients" begin
        a = Sequence(Taylor(60), [3.0^-k for k ∈ 0:60])
        @test rate(geometricweight(interval(a))) ≈ 3
        @test rate(geometricweight(Sequence(Taylor(60), big.(coefficients(a))))) ≈ 3
    end

    @testset "best rate between ν and a proposal" begin
        ν = (1.0, 1.05)
        objective(μ) = (1.05 / μ[2])^96 / (1.6 - μ[2]) + μ[1]^-8 # unbounded at the rate 1.6
        test(μ) = μ[2] < 1.6
        μ_min = RadiiPolynomial._best_rate(objective, test, ν, (300.0, 1.58))
        for ν̂ ∈ ((300.0, 2.0), (2.0, 1.06)) # a proposal past the rates passing the test, and one far below
            μ = RadiiPolynomial._best_rate(objective, test, ν, ν̂)
            @test test(μ)
            @test all(μ .> ν)
            @test objective(μ) < objective(RadiiPolynomial._interpolate(ν, ν̂, 0.5 * log(μ[2] / 1.05) / log(ν̂[2] / 1.05)))
        end
        @test 1.5 < μ_min[2] < 1.6
        @test RadiiPolynomial._best_rate(objective, μ -> false, ν, (300.0, 2.0)) === nothing
        @test RadiiPolynomial._interpolate(ν, (4.0, 2.1), 0) == ν
        @test all(RadiiPolynomial._interpolate(ν, (4.0, 2.1), 1) .≈ (4.0, 2.1))
    end
end
