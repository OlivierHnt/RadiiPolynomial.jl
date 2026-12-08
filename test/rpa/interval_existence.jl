function _existence_fails(args...)
    ie, success = interval_of_existence(args...)
    return !success && isempty_interval(ie)
end

function _radii_fail(args...; kwargs...)
    rmin, η, success = RadiiPolynomial.set_of_radii(args...; kwargs...)
    return !success && isempty(rmin) && isempty(η)
end

# 0 < r ≤ R, η > 0, P(r) ≤ 0 and (Z + W r) η < η, in BigFloat
function _radii_hold(Y, Z, W, R, r, η)
    M = length(Y)
    length(r) == length(η) == M || return false
    big_interval = x -> interval(BigFloat, inf(x), sup(x))
    Y, Z, W, r, η = big_interval.(Y), big_interval.(Z), big_interval.(W), big_interval.(r), big_interval.(η)
    P = [Y[m] + sum(Z[m, i] * r[i] for i ∈ 1:M) + sum(W[m, i, j] * r[i] * r[j] for i ∈ 1:M, j ∈ 1:M) / exact(2) - r[m] for m ∈ 1:M]
    C = [sum(Z[m, i] * η[i] for i ∈ 1:M) + sum(W[m, i, j] * η[i] * r[j] for i ∈ 1:M, j ∈ 1:M) - η[m] for m ∈ 1:M]
    return all(p -> sup(p) ≤ 0, P) & all(c -> sup(c) < 0, C) & all(inf.(r) .> 0) & all(sup.(r) .≤ R) & all(inf.(η) .> 0)
end

@testset "Interval existence" begin

    # p(r) = Y + (Z₁ - 1) r ≤ 0 on [r*, R], r* = Y / (1 - Z₁)
    @testset "first order (Y, Z₁, R)" begin
        Y, Z₁ = interval(0.25), interval(0.5)   # r* = 0.5
        ie, success = interval_of_existence(Y, Z₁, 2.0)
        @test success
        @test isequal_interval(ie, interval(0.5, 2.0))
        @test isguaranteed(ie)
        @test decoration(ie) == decoration(Y) == decoration(Z₁)
        @test ie isa Interval{Float64}

        ie_real, success_real = interval_of_existence(0.25, 0.5, 2.0)
        @test success_real && isequal_interval(ie_real, ie) && isguaranteed(ie_real)

        # R is taken by its lower end
        ie_R, success_R = interval_of_existence(Y, Z₁, interval(2.0, 20.0))
        @test success_R && isequal_interval(ie_R, ie)
        @test _existence_fails(Y, Z₁, interval(0.1, 1.0))

        @test _existence_fails(interval(0.1), interval(1.0), 1.0)    # Z₁ ≥ 1
        @test _existence_fails(interval(-0.1), interval(0.5), 1.0)   # Y < 0
        @test _existence_fails(interval(0.1), interval(0.5), -1.0)   # R < 0
        @test _existence_fails(interval(0.1), interval(0.5), NaN)
        @test _existence_fails(interval(1.0), interval(0.5), 0.1)    # r* = 2 > R

        Y_trv = IntervalArithmetic._unsafe_interval(bareinterval(Y), trv, false)
        ie_trv, success_trv = interval_of_existence(Y_trv, Z₁, 2.0)
        @test success_trv && isequal_interval(ie_trv, ie)
        @test !isguaranteed(ie_trv)
        @test decoration(ie_trv) == trv

        @test_logs (:info,) interval_of_existence(Y, Z₁, 2.0; verbose = true)
        @test_logs interval_of_existence(Y, Z₁, 2.0; verbose = false)
    end

    # [r₁, min(R, x)]: r₁ the smaller root, x the largest float below the vertex
    @testset "second order (Y, Z₁, Z₂, R)" begin
        # r₁ = 1, r₂ = 3, vertex 2
        Y, Z₁, Z₂ = interval(0.75), interval(0.0), interval(0.5)
        ie, success = interval_of_existence(Y, Z₁, Z₂, 5.0)
        @test success
        @test inf(ie) == 1.0
        @test sup(ie) == prevfloat(2.0)
        @test sup(Z₂ * sup(ie)) < inf(one(Z₁) - Z₁)
        @test !(sup(Z₂ * nextfloat(sup(ie))) < inf(one(Z₁) - Z₁))
        @test isguaranteed(ie)
        @test decoration(ie) == decoration(Y) == decoration(Z₁) == decoration(Z₂)

        ie_R, success_R = interval_of_existence(Y, Z₁, Z₂, 1.0)
        @test success_R && isequal_interval(ie_R, interval(1.0, 1.0))

        ie_real, success_real = interval_of_existence(0.75, 0.0, 0.5, 5.0)
        @test success_real && isequal_interval(ie_real, ie)

        # Z₂ = 0: first order
        ie₀, success₀ = interval_of_existence(interval(0.25), interval(0.5), interval(0.0), 2.0)
        @test success₀ && isequal_interval(ie₀, interval(0.5, 2.0))

        @test _existence_fails(interval(2.0), interval(0.5), interval(1.0), 10.0)   # Δ = -3.75 < 0
        # double root r₁ = r₂ = 0.5: Z₁ + Z₂ r₁ = 1
        @test _existence_fails(interval(0.25), interval(0.0), interval(2.0), 1.0)
        @test _existence_fails(Y, Z₁, Z₂, 0.5)                                       # r₁ = 1 > R
        @test _existence_fails(interval(0.01), interval(1.0), interval(0.2), 10.0)  # Z₁ ≥ 1
        @test _existence_fails(interval(0.1), interval(0.1), interval(-0.1), 1.0)   # Z₂ < 0
        @test _existence_fails(interval(0.1), interval(0.1), interval(0.1), -1.0)   # R < 0

        # stable root 2Y / (-b + √Δ) at sup(Z₁); (-b - √Δ) / Z₂ cancels
        @testset "tiny Y" begin
            Y, Z₁, Z₂ = interval(1e-36), interval(0.886818866398, 0.886818866400), interval(0.7693526887)
            ie, success = interval_of_existence(Y, Z₁, Z₂, Inf)
            @test success
            b = interval(sup(Z₁)) - one(Z₁)
            @test inf(ie) == sup(exact(2) * Y / (-b + sqrt(b^2 - exact(2) * Z₂ * Y)))
            @test inf(ie) < 1e-35
        end

        @testset "Rational inputs: the vertex rounds up in Float64" begin
            Y, Z₁, Z₂ = interval(1//100), interval(0//1), interval(10//1)
            z = inf(-(Z₁ - one(Z₁)) / Z₂)
            @test z == 1//10 && float(z) > z

            ie, success = interval_of_existence(Y, Z₁, Z₂, 1.0)
            @test success
            @test ie isa Interval{Float64}
            @test sup(ie) < 0.1
            @test sup(Z₂ * sup(ie)) < inf(one(Z₁) - Z₁)
            @test !(sup(Z₂ * nextfloat(sup(ie))) < inf(one(Z₁) - Z₁))
        end
    end

    @testset "set_of_radii" begin
        W₀ = zeros(Interval{Float64}, 2, 2, 2)

        @testset "decoupled linear problem" begin
            # rₘ = Yₘ / (1 - Zₘₘ)
            Y = [interval(0.01), interval(0.02)]
            Z = [interval(0.1) interval(0.0); interval(0.0) interval(0.2)]
            rmin, η, success = RadiiPolynomial.set_of_radii(Y, Z, W₀, [10.0, 10.0])
            @test success
            @test _radii_hold(Y, Z, W₀, [10.0, 10.0], rmin, η)
            @test sup.(rmin) ≈ [0.01 / (1 - 0.1), 0.02 / (1 - 0.2)] atol = 1e-6
            @test all(isguaranteed, rmin)

            @test _radii_fail(Y, Z, W₀, [-1.0, 10.0])
            @test _radii_fail([interval(-0.01), interval(0.02)], Z, W₀, [10.0, 10.0])
        end

        @testset "one dimension" begin
            # P(r) = 0.01 - 0.9 r + 0.1 r², r₁ = (0.9 - √0.806) / 0.2
            Y, Z, W = [interval(0.01)], fill(interval(0.1), 1, 1), fill(interval(0.2), 1, 1, 1)
            rmin, η, success = RadiiPolynomial.set_of_radii(Y, Z, W, [10.0])
            @test success
            @test η == [1.0]
            @test _radii_hold(Y, Z, W, [10.0], rmin, η)
            @test sup(rmin[1]) ≈ 0.011124862507311817 atol = 1e-12
            @test _radii_fail(Y, Z, W, [0.005])   # r₁ > R
        end

        @testset "radii polynomials never nonpositive" begin
            # Zₘₘ = 2: Pₘ(r) = Yₘ + rₘ > 0
            @test _radii_fail([interval(1.0)], fill(interval(2.0), 1, 1), zeros(Interval{Float64}, 1, 1, 1), [100.0]; verbose = true)
            @test _radii_fail(fill(interval(1.0), 2), [interval(2.0) interval(0.0); interval(0.0) interval(2.0)], W₀, [100.0, 100.0]; verbose = true)
            # Z = I: singular Jacobian at the root
            @test _radii_fail(fill(interval(0.01), 2), [interval(1.0) interval(0.0); interval(0.0) interval(1.0)], W₀, [10.0, 10.0])
        end

        @testset "decoupled quadratic problem" begin
            # each component: Y = 0.75, Z₁ = 0, Z₂ = 0.5, root 1
            Y = [interval(0.75), interval(0.75)]
            Z = zeros(Interval{Float64}, 2, 2)
            W = zeros(Interval{Float64}, 2, 2, 2)
            W[1, 1, 1] = W[2, 2, 2] = interval(0.5)

            rmin, η, success = RadiiPolynomial.set_of_radii(Y, Z, W, [5.0, 5.0])
            @test success
            @test _radii_hold(Y, Z, W, [5.0, 5.0], rmin, η)
            @test sup.(rmin) ≈ [1.0, 1.0] atol = 1e-6
            @test all(isguaranteed, rmin)
            @test all(r -> decoration(r) == com, rmin)

            @test _radii_fail(Y, Z, W, [0.5, 0.5]; verbose = true)   # radii > R
            @test _radii_fail(Y, Z, W, [5.0]; verbose = true)        # inconsistent sizes

            Y_ng = [interval(0.75) + 0, interval(0.75)]
            @test !isguaranteed(Y_ng[1])
            rmin_ng, η_ng, success_ng = RadiiPolynomial.set_of_radii(Y_ng, Z, W, [5.0, 5.0])
            @test success_ng
            @test _radii_hold(Y_ng, Z, W, [5.0, 5.0], rmin_ng, η_ng)
            @test !any(isguaranteed, rmin_ng)
        end

        @testset "zero Y entry at a tiny scale" begin
            Z = [0.1 0.2; 0.3 0.1]
            for s ∈ (1e-1, 1e-14, 1e-100), Y ∈ ([s, 0.0], [0.0, s])
                rmin, η, success = RadiiPolynomial.set_of_radii(interval.(Y), interval.(Z), W₀, [1.0, 1.0])
                @test success
                @test _radii_hold(interval.(Y), interval.(Z), W₀, [1.0, 1.0], rmin, η)
                @test sup.(rmin) ≈ (I - Z) \ Y rtol = 1e-12
            end
        end

        @testset "contraction seen on the upper bounds, down to tiny components of the test vector" begin
            Y = [interval(1e-10), interval(1e-20)]
            Z = [interval(0.5) interval(0, 1e-12); interval(0, 1e-12) interval(0, 1e-12)]
            rmin, η, success = RadiiPolynomial.set_of_radii(Y, Z, W₀, [1.0, 1.0])
            @test success
            @test _radii_hold(Y, Z, W₀, [1.0, 1.0], rmin, η)
            @test sup(maximum(Z * η ./ η)) ≈ 0.5

            # spectral radius 0.7, tiny Perron vector components
            Z = interval.([0.7 0.0 2.7e-14 0.0; 1e-12 7.9e-15 1.8e-13 7.6e-4; 0.0 9.2e-17 5.8e-30 0.0; 0.0 1.5e-23 0.0 4.4e-4])
            rmin, η, success = RadiiPolynomial.set_of_radii(fill(interval(1e-10), 4), Z, zeros(Interval{Float64}, 4, 4, 4), fill(1.0, 4))
            @test success
            @test _radii_hold(fill(interval(1e-10), 4), Z, zeros(Interval{Float64}, 4, 4, 4), fill(1.0, 4), rmin, η)
            @test sup(maximum(Z * η ./ η)) ≈ 0.7
        end

        # P₁ = Y₁ + 4 r₁ r₂ - r₁, P₂ = Y₂ - r₂, root r = (0.05, 0.2)
        @testset "coupled quadratic problem" begin
            Y, Z = [interval(0.01), interval(0.2)], zeros(Interval{Float64}, 2, 2)
            W = zeros(Interval{Float64}, 2, 2, 2)
            W[1, 2, 1] = interval(8.0)
            rmin, η, success = RadiiPolynomial.set_of_radii(Y, Z, W, [1.0, 1.0])
            @test success
            @test sup.(rmin) ≈ [0.05, 0.2] atol = 1e-6
            @test _radii_hold(Y, Z, W, [1.0, 1.0], rmin, η)

            # wide bounds, W without symmetry
            Y = [interval(0.01, 0.011), interval(0.02, 0.021)]
            Z = [interval(0.1, 0.11) interval(0.2, 0.21); interval(0.05, 0.06) interval(0.3, 0.31)]
            W = [interval(k / 8, (k + 1) / 8) for k ∈ reshape([3, 8, 1, 6, 7, 2, 5, 4], 2, 2, 2)]
            rmin, η, success = RadiiPolynomial.set_of_radii(Y, Z, W, [1.0, 1.0])
            @test success
            @test _radii_hold(Y, Z, W, [1.0, 1.0], rmin, η)
        end

        # same P and root, but Z + Σⱼ W[:,:,j] rⱼ = [1.6 0; 0 0]
        @testset "inclusion without contraction" begin
            A = [interval(1.6) interval(0.0); interval(0.0) interval(0.0)]
            η = RadiiPolynomial._perron_vector(A)
            @test η[1] > η[2] > 0
            @test sup(maximum(A * η ./ η)) ≈ 1.6

            W = zeros(Interval{Float64}, 2, 2, 2)
            W[1, 1, 2] = interval(8.0)
            @test _radii_fail([interval(0.01), interval(0.2)], zeros(Interval{Float64}, 2, 2), W, [50.0, 50.0]; verbose = true)
        end
    end
end
