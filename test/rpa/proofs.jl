@testset "Radii polynomial approach" begin

    @testset "cube root of 2 (scalar, second order)" begin
        f(x) = x^3 - exact(2)
        Df(x) = exact(3) * x^2

        x̃, newton_success = newton(x -> (f(x), Df(x)), 1.0)
        @test newton_success
        @test x̃ ≈ cbrt(2.0)

        # lo < 2^(1/3) < hi, width 2⁻¹⁹⁹
        c = Rational{BigInt}(cbrt(big(2)))
        lo, hi = c - 1 // big(2)^200, c + 1 // big(2)^200
        @test lo^3 < 2 < hi^3
        # off the root, so that the true error is not 0
        x̄ = x̃ + 1e-6
        @test hi < x̄ # true error in [x̄ - hi, x̄ - lo]

        # T(x) = x - A f(x), A ≈ Df(x̄)⁻¹
        x̄_interval, A = interval(x̄), interval(inv(Df(x̄)))
        Y = abs(A * f(x̄_interval))
        Z₁ = abs(interval(1) - A * Df(x̄_interval))
        # |D²T(x)| = |6 A x| ≤ 6 |A| (|x̄| + R) on the ball
        R = 10 * sup(Y)
        Z₂ = exact(6) * abs(A) * (abs(x̄_interval) + interval(R))
        @test isguaranteed(Y) && isguaranteed(Z₁) && isguaranteed(Z₂)
        @test 0 ≤ inf(Y) && sup(Y) < 2e-6
        @test sup(Z₁) < 1

        ie, contraction_success = interval_of_existence(Y, Z₁, Z₂, R)
        @test contraction_success
        @test isguaranteed(ie)
        @test 0 < inf(ie) && sup(ie) ≤ R
        # true error ≤ inf(ie)
        @test x̄ - lo ≤ inf(ie)
        # sharpness: r / e - 1 = O(e²), e ≈ 1e-6 the true error
        @test inf(ie) ≤ (1 + 1 // 10^9) * (x̄ - hi)
    end

    @testset "logistic initial value problem (Taylor, second order)" begin
        # u' = u (1 - u), u(0) = 1/2: F(u) = u - 1/2 - ∫₀ᵗ u (1 - u)
        F(u) = u - exact(0.5) - Integral() * (u * (exact(1) - u))
        DF(u) = exact(I) - Integral() * Multiplication(exact(1) - exact(2) * u)

        K = 10
        ū, newton_success = newton(u -> (F(u), DF(u)), zeros(Taylor(K)))
        @test newton_success
        @test space(ū) == Taylor(K)
        @test ū[0] == 0.5 # the integral never touches the index 0

        # identity off the truncation
        Π = Projection(Taylor(K))
        A_K = interval(inv(Π * DF(ū) * Π))
        A = A_K + (interval(I) - interval(Π))

        # T(u) = u - A F(u)
        ū_interval = interval(ū)
        ν = interval(1.2)
        X = Ell1(GeometricWeight(ν))
        Π₊ = Projection(Taylor(K + 1))
        Y = norm(A * F(ū_interval), X)
        Z₁ = opnorm(interval(Π₊) - A * DF(ū_interval) * Π₊, X)
        # F quadratic: Z₂ independent of R
        Z₂ = max(opnorm(A_K, X), interval(1)) * ν * interval(2)
        @test isguaranteed(Y) && isguaranteed(Z₁) && isguaranteed(Z₂)
        @test 0 ≤ inf(Y) && sup(Y) < 1e-3
        @test 0 ≤ inf(Z₁) && sup(Z₁) < 1

        ie, contraction_success = interval_of_existence(Y, Z₁, Z₂, Inf)
        @test contraction_success
        @test 0 < inf(ie) < 1e-3

        # exact Taylor coefficients: u₀ = 1/2, k uₖ = (u (1 - u))ₖ₋₁
        N = 60
        u = zeros(Rational{BigInt}, N + 1) # u[k+1] = uₖ
        u[1] = 1//2
        for k ∈ 1:N
            u[k+1] = (u[k] - sum(u[i+1] * u[k-i] for i ∈ 0:k-1)) // k
        end
        @test u[2] == 1//4 && u[4] == -1//48 # u = 1/2 + t/4 - t³/48 + …
        # u = 1 / (1 + e⁻ᵗ), poles ±iπ: remainder at t = 1.2 below (1.2/π)ᴺ
        ν_exact = Rational{BigInt}(1.2)
        @test sum(u[k+1] * ν_exact^k for k ∈ 0:N) ≈ 1 / (1 + exp(-big(ν_exact))) rtol=1e-20
        # d: lower bound of the distance between u and ū in X
        d = sum(abs(u[k+1] - (k ≤ K ? Rational{BigInt}(ū[k]) : 0)) * ν_exact^k for k ∈ 0:N)
        @test d ≤ inf(ie)
        # sharpness
        @test inf(ie) ≤ 11//10 * d
        # |u(t) - ū(t)| ≤ inf(ie) for |t| ≤ ν
        for t ∈ (-1.2, 0.7, 1.2)
            @test abs(1 / (1 + exp(-big(t))) - sum(big(ū[k]) * big(t)^k for k ∈ 0:K)) ≤ inf(ie)
        end
    end
end
