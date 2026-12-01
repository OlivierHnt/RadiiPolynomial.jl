@testset "InfiniteLinearOperator" begin

    X = Ell1(GeometricWeight(interval(2.0)))
    ℱ = Fourier(1, 1.0)
    g = InfiniteSequence(Sequence(ℱ, interval.(complex.([0.5, 1.0, 0.5]))), X; total_error = interval(0.125))
    M = InfiniteLinearOperator(Multiplication(sequence(g)), X; total_error = total_error(g))
    u = InfiniteSequence(Sequence(Fourier(2, 1.0), interval.(complex.(collect(1.0:5.0)))), X; total_error = interval(0.25))

    @testset "construction" begin
        @test operator(M) isa Multiplication
        @test isequal_interval(total_error(M), interval(0.125))
        @test domain_banachspace(M) == X && codomain_banachspace(M) == X
        @test domain(M, ℱ) == domain(operator(M), ℱ) && codomain(M, ℱ) == codomain(operator(M), ℱ)

        # without `total_error`, the error is zero
        @test total_error(InfiniteLinearOperator(Multiplication(Sequence(Taylor(1), [1.0, 0.5])), Ell1())) === 0.0
        @test isequal_interval(total_error(InfiniteLinearOperator(Multiplication(sequence(g)), X)), interval(0.0))
        # an operator without `eltype`: the error is given
        @test_throws MethodError InfiniteLinearOperator(Derivative(1), X)
        @test total_error(InfiniteLinearOperator(Derivative(1), X; total_error = 0.5)) === 0.5
        A = InfiniteLinearOperator(LinearOperator(Taylor(1), Taylor(2), interval.(ones(3, 2))), Ell1(GeometricWeight(interval(3.0))), Ell1())
        @test isequal_interval(total_error(A), interval(0.0))
        @test domain(A) == Taylor(1) && codomain(A) == Taylor(2)

        @test_throws ArgumentError InfiniteLinearOperator(Multiplication(sequence(g)), X; total_error = interval(-1.0))
        # as `InfiniteSequence`: ℓ¹ norms only, a scalar space with `Ell1()`, no cartesian space
        @test_throws ArgumentError InfiniteLinearOperator(LinearOperator(ℱ, ℱ, zeros(3, 3)), Ell2())
        @test_throws ArgumentError InfiniteLinearOperator(LinearOperator(ℱ, ScalarSpace(), zeros(1, 3)), Ell1(), Ell1(GeometricWeight(2.0)))
        @test_throws ArgumentError InfiniteLinearOperator(LinearOperator(ScalarSpace()^2, ScalarSpace()^2, [1.0 0.0; 0.0 1.0]), Ell1())

        # the error is only given as a keyword
        @test_throws MethodError InfiniteLinearOperator(Multiplication(sequence(g)), interval(0.125), X, X)
        @test_throws MethodError typeof(M)(operator(M), total_error(M), X, X)
    end

    @testset "opnorm" begin
        # the multiplication by a ball has the norm of the ball
        @test isequal_interval(opnorm(M), norm(g))
        K = project(Multiplication(sequence(g)), Fourier(2, 1.0), Fourier(3, 1.0))
        @test isequal_interval(opnorm(InfiniteLinearOperator(K, X; total_error = interval(0.5))), opnorm(K, X) + interval(0.5))
        # between a scalar and a sequence space
        C = LinearOperator(ScalarSpace(), ℱ, interval.(complex.(reshape([1.0, 2.0, 3.0], 3, 1))))
        @test isequal_interval(opnorm(InfiniteLinearOperator(C, Ell1(), X)), interval(10.0))
        ℓ = Sequence(ℱ, interval.([1.0 + 2.0im, 0.5, 1.0 - 2.0im]))'
        @test isequal_interval(opnorm(InfiniteLinearOperator(ℓ, X, Ell1())), opnorm(ℓ, X))
        # a multiplication into a larger Banach space
        @test isequal_interval(opnorm(InfiniteLinearOperator(Multiplication(sequence(g)), X, Ell1())), norm(sequence(g), Ell1()))
        @test_throws DomainError opnorm(InfiniteLinearOperator(Multiplication(sequence(g)), Ell1(), X))
        # as `norm(::InfiniteSequence, ::BanachSpace)`: from a smaller Banach space, into a larger one
        @test isequal_interval(opnorm(M, X, X), opnorm(M)) && isequal_interval(opnorm(M, X), opnorm(M))
        X₃ = Ell1(GeometricWeight(interval(3.0)))
        @test isequal_interval(opnorm(M, X₃, X), opnorm(M))
        @test isequal_interval(opnorm(M, X₃, Ell1()), norm(sequence(g), Ell1()) + interval(0.125))
        @test_throws DomainError opnorm(M, Ell1(), X)
        @test_throws DomainError opnorm(M, X, X₃)

        # sum, opposite and identity, without error
        N = Multiplication(sequence(g))
        K = project(N, Fourier(2, 1.0), Fourier(3, 1.0))
        @test isequal_interval(opnorm(Add(N, K), X), opnorm(N, X) + opnorm(K, X))
        @test isequal_interval(opnorm(Add(N, K), X, X), opnorm(N, X) + opnorm(K, X))
        @test isequal_interval(opnorm(Negate(K), X), opnorm(K, X))
        @test opnorm(UniformScalingOperator(-2.0), X) == 2.0
        @test opnorm(UniformScalingOperator(-2.0), X, Ell1()) == 2.0
        @test_throws DomainError opnorm(UniformScalingOperator(-2.0), Ell1(), X)
        # a functional after a multiplication, from `X` into the scalars
        ℓ = Sequence(ℱ, interval.([1.0 + 2.0im, 0.5, 1.0 - 2.0im]))'
        @test isequal_interval(opnorm(ComposedOperator(ℓ, N), X, Ell1()), opnorm(ℓ, X) * opnorm(N, X))
        @test isequal_interval(opnorm(ComposedOperator(ℓ, N), X), opnorm(ℓ, X) * opnorm(N, X))
        @test isequal_interval(opnorm(Negate(ℓ), X), opnorm(ℓ, X))
    end

    @testset "action" begin
        # as the product of two balls
        v = M * u
        @test v isa InfiniteSequence && banachspace(v) == X
        @test sequence(v) == sequence(g) * sequence(u)
        @test isequal_interval(total_error(v), total_error(g * u))
        @test M(u) == sequence(v) || isequal_interval(total_error(M(u)), total_error(v))
        # the image of a `LinearOperator` lies in its codomain: only the error of the operator has a tail
        K = project(operator(M), Fourier(2, 1.0), Fourier(3, 1.0))
        w = K * u
        @test isequal_interval(finite_error(w), opnorm(K, X) * total_error(u)) && iszero(tail_error(w)) && isequal_interval(total_error(w), finite_error(w))
        w = InfiniteLinearOperator(K, X; total_error = interval(0.125)) * u
        @test isequal_interval(tail_error(w), interval(0.125) * norm(u))
        @test isequal_interval(finite_error(w), opnorm(K, X) * total_error(u) + interval(0.125) * norm(u)) && isequal_interval(total_error(w), finite_error(w))
        # a multiplication reaches any index
        @test isequal_interval(tail_error(v), total_error(v)) && isequal_interval(finite_error(v), total_error(v))
        # on a `Sequence`: the error of the operator only
        @test isequal_interval(total_error(M * sequence(u)), total_error(M) * norm(sequence(u), X))
        @test_throws ArgumentError M * InfiniteSequence(sequence(u), Ell1(); total_error = interval(0.25))

        # x in the ball `u`, and an operator within the error of `M`
        x = mid.(sequence(u)) + Sequence(Fourier(3, 1.0), complex.([0.0, 0.01, -0.02, 0.0, 0.03, 0.0, 0.004]))
        @test sup(norm(interval(x) - sequence(u), X)) ≤ 0.25
        h = mid.(sequence(g)) + Sequence(Fourier(2, 1.0), complex.([0.005, 0.0, -0.02, 0.0, 0.004]))
        @test sup(norm(interval(h) - sequence(g), X)) ≤ 0.125
        @test sup(norm(interval(h * x) - sequence(v), X)) ≤ sup(total_error(v))

        # into a scalar space: no tail, the error is carried by the coefficient
        ℓ = Sequence(ℱ, [1.0 + 2.0im, 0.5 + 0.0im, 1.0 - 2.0im])'
        L = InfiniteLinearOperator(interval(ℓ), X, Ell1(); total_error = interval(0.0625))
        w = L * u
        @test w isa Sequence{ScalarSpace}
        @test in_interval((ℓ * x)[1], w[1])
        @test radius(real(w[1])) ≥ 0.0625 * sup(norm(u))
    end

    @testset "arithmetic" begin
        @test (+M) === M
        @test isequal_interval(total_error(-M), total_error(M))
        @test isequal_interval(total_error(interval(-2) * M), interval(0.25)) && isequal_interval(total_error(M * interval(-2)), interval(0.25))
        @test isequal_interval(total_error(M + M), interval(0.25)) && isequal_interval(total_error(M - M), interval(0.25))
        @test sequence(operator(M + M)) == 2sequence(g)
        # as the sum of two `InfiniteSequence`: from the smaller domain, into the larger codomain
        M₁ = InfiniteLinearOperator(Multiplication(sequence(g)), Ell1(); total_error = interval(0.5))
        S = M + M₁
        @test domain_banachspace(S) == X && codomain_banachspace(S) == Ell1()
        @test isequal_interval(total_error(S), interval(0.625))
        @test domain_banachspace(M₁ - M) == X && codomain_banachspace(M₁ - M) == Ell1()

        # (A + E_A)(B + E_B): ‖A‖ e_B + e_A ‖B‖ + e_A e_B
        P = M * M
        @test sequence(operator(P)) == sequence(g) * sequence(g)
        @test isequal_interval(total_error(P), 2norm(sequence(g), X) * interval(0.125) + interval(0.125)^2)
        @test sup(opnorm(P)) ≤ sup(opnorm(M))^2

        # a functional after a multiplication, as the composition applied in two steps
        ℓ = Sequence(ℱ, [1.0 + 2.0im, 0.5 + 0.0im, 1.0 - 2.0im])'
        L = InfiniteLinearOperator(interval(ℓ), X, Ell1())
        LM = L * M
        @test domain_banachspace(LM) == X && codomain_banachspace(LM) == Ell1()
        @test isequal_interval(total_error(LM), opnorm(interval(ℓ), X) * interval(0.125))
        x = mid.(sequence(u)) + Sequence(Fourier(3, 1.0), complex.([0.0, 0.01, -0.02, 0.0, 0.03, 0.0, 0.004]))
        h = mid.(sequence(g)) + Sequence(Fourier(2, 1.0), complex.([0.005, 0.0, -0.02, 0.0, 0.004]))
        @test in_interval((ℓ * (h * x))[1], (LM * u)[1]) && in_interval((ℓ * (h * x))[1], (L * (M * u))[1])
        @test_throws ArgumentError M * L
    end

    @testset "with operators without error" begin
        N = Multiplication(sequence(g))
        x = mid.(sequence(u)) + Sequence(Fourier(3, 1.0), complex.([0.0, 0.01, -0.02, 0.0, 0.03, 0.0, 0.004]))
        h = mid.(sequence(g)) + Sequence(Fourier(2, 1.0), complex.([0.005, 0.0, -0.02, 0.0, 0.004]))
        c = mid.(sequence(g))
        encloses(v, y) = sup(norm(interval(y) - sequence(v), X)) ≤ sup(total_error(v))
        # in a sum, it takes the Banach spaces of the other
        @test M + N isa InfiniteLinearOperator && N - M isa InfiniteLinearOperator
        @test domain_banachspace(M + N) == X && isequal_interval(total_error(M + N), total_error(M))
        @test encloses((M + N) * u, h * x + c * x) && encloses((N - M) * u, c * x - h * x)
        @test M + interval(I) isa InfiniteLinearOperator
        # in a product, not materialized: the error follows the action
        @test N * M isa ComposedOperator && encloses((N * M) * u, c * (h * x))
        @test M * N isa ComposedOperator && encloses((M * N) * u, h * (c * x))
        @test encloses((M + interval(I)) * u, h * x + x)
        @test isequal_interval(opnorm(N * M, X), opnorm(N, X) * opnorm(M))
        K = project(N, Fourier(3, 1.0), Fourier(3, 1.0))
        @test operator(M + K) isa Add && isequal_interval(opnorm(M + K), opnorm(N, X) + opnorm(K, X) + total_error(M))
        @test encloses((M + K) * u, h * x + mid.(K) * project(x, Fourier(3, 1.0)))
        # a `LinearOperator` on one side: not materialized, the error follows the action
        Kf = mid.(K)
        @test K * M isa ComposedOperator && M * K isa ComposedOperator
        @test encloses((K * M) * u, Kf * project(h * x, Fourier(3, 1.0)))
        @test encloses((M * K) * u, h * (Kf * project(x, Fourier(3, 1.0))))
        @test isequal_interval(opnorm(K * M, X), opnorm(K, X) * opnorm(M))
        # a functional
        ℓ = Sequence(ℱ, interval.([1.0 + 2.0im, 0.5, 1.0 - 2.0im]))'
        @test ℓ * M isa ComposedOperator && in_interval((mid.(ℓ) * (h * x))[1], ((ℓ * M) * u)[1])
        # a `LinearOperator` on both sides: a `LinearOperator`, as with a projection on both sides
        B = K * M * K
        @test B isa LinearOperator && domain(B) == Fourier(3, 1.0) && codomain(B) == Fourier(3, 1.0)
        Π = project(Multiplication(h), Fourier(3, 1.0), Fourier(3, 1.0))
        @test all(in_interval.(coefficients(Kf * Π * Kf), coefficients(B)))
        @test K * (M * K) isa LinearOperator && all(in_interval.(coefficients(Kf * Π * Kf), coefficients(K * (M * K))))
    end

    @testset "projection" begin
        # as the projection of an `InfiniteSequence`: the error is spread over the coefficients, |E_ij| ≤ e w_j / w_i
        dom, codom = Fourier(2, 1.0), Fourier(3, 1.0)
        C = project(M, dom, codom)
        K = project(operator(M), dom, codom)
        @test C isa LinearOperator && domain(C) == dom && codomain(C) == codom
        @test all(in_interval.(mid.(coefficients(K)), coefficients(C)))
        @test radius(real(C[0, 0])) == 0.125 && radius(real(C[3, 0])) == 0.125 / 8 && radius(real(C[0, 2])) == 0.125 * 4
        # an operator within the error of `M`
        h = mid.(sequence(g)) + Sequence(Fourier(2, 1.0), complex.([0.005, 0.0, -0.02, 0.0, 0.004]))
        @test all(in_interval.(coefficients(project(Multiplication(h), dom, codom)), coefficients(C)))
        # without error, the projection of the operator
        @test all(isequal_interval.(coefficients(project(InfiniteLinearOperator(operator(M), X), dom, codom)), coefficients(K)))
        # a functional
        ℓ = Sequence(ℱ, interval.([1.0 + 2.0im, 0.5, 1.0 - 2.0im]))'
        R = project(InfiniteLinearOperator(ℓ, X, Ell1(); total_error = interval(0.5)), dom, ScalarSpace())
        @test radius.(real.(vec(coefficients(R)))) == [2.0, 1.0, 0.5, 1.0, 2.0]

        # as the projection of an `InfiniteSequence` is a `Sequence`: a projection on both sides is a `LinearOperator`;
        # on one side, it is not materialized
        B = Projection(codom) * M * Projection(dom)
        @test B isa LinearOperator && all(isequal_interval.(coefficients(B), coefficients(C)))
        @test Projection(codom) * M isa ComposedOperator && M * Projection(dom) isa ComposedOperator
    end

    @testset "interval, show" begin
        Mf = InfiniteLinearOperator(Multiplication(Sequence(Taylor(1), [1.0, 0.5])), Ell1(); total_error = 0.25)
        @test total_error(interval(Mf)) isa Interval{Float64}
        @test sprint(show, MIME"text/plain"(), Mf) ==
            "Multiplication{Sequence{Taylor, Vector{Float64}}}(Sequence(Taylor(1), [1.0, 0.5]))\nError: 0.25\nBanach spaces: ℓ¹() → ℓ¹()"
    end

end
