@testset "Integral" begin

    # no condition: c₀ = 0
    E₀ = Evaluation(nothing)
    conditions(α) = map(n -> n == 0 ? nothing : E₀, α)

    @testset "Constructors" begin
        @test Integral() == Integral(E₀)
        @test Integral(Evaluation(-1.0), nothing) == Integral((Evaluation(-1.0), nothing))

        @test order(Integral()) == order(Integral(Evaluation(-1.0))) == 1
        @test order(Integral(nothing)) == 0
        @test order(Integral(Evaluation(-1.0), nothing, E₀)) == (1, 0, 1)

        @test_throws ArgumentError Integral(())
    end

    @testset "Taylor" begin
        ∫ = Integral()
        @test domain(∫, Taylor(3)) == Taylor(2)
        @test codomain(∫, Taylor(3)) == Taylor(4)

        @test eltype(integrate(Sequence(Taylor(2), [1, 2, 3]))) == Float64

        # cᵢ₊₁ = aᵢ/(i+1), c₀ = 0
        test_action(∫, Sequence(Taylor(1), [2.0, 4.0]), Sequence(Taylor(2), [0.0, 2.0, 2.0]); inplace! = integrate!)
        a = Sequence(Taylor(2), [1.0, -1.0, 1.0])
        test_action(∫, a, Sequence(Taylor(3), [0.0, 1.0, -1/2, 1/3]); inplace! = integrate!)
        @test ∫(∫(a)) == Sequence(Taylor(4), [0.0, 0.0, 1/2, -1/6, 1/12])
        @test differentiate(∫(a)) == a
        @test_throws ArgumentError integrate!(fill(Inf, Taylor(1)), a)

        @test ∫(Sequence(Taylor(2), ComplexF64[2 + 2im, -4.0, 6im])) == Sequence(Taylor(3), ComplexF64[0.0, 2 + 2im, -2.0, 2im])
        @test integrate(Sequence(Taylor(1), interval.([2.0, 4.0]))) == Sequence(Taylor(2), interval.([0.0, 2.0, 2.0]))
        c = ∫(interval.(a))
        @test all(isequal_interval.(coefficients(c)[1:3], interval.([0.0, 1.0, -0.5])))
        @test in_interval(1//3, c[3])
    end

    @testset "Fourier" begin
        s = Fourier(1, 1.0)
        ∫ = Integral()

        # the mean is sent to zero
        @test domain(∫, Fourier(3, 1.0)) == codomain(∫, Fourier(3, 1.0)) == Fourier(3, 1.0)

        a_mean = Sequence(s, [0.5, 1.0, 0.5])
        @test integrate(a_mean) == ∫(a_mean) == integrate(Sequence(s, [0.5, 0.0, 0.5]))
        @test ∫(a_mean) == project(∫, s, s, ComplexF64) * a_mean
        @test differentiate(∫(a_mean)) == a_mean - 1

        # ∫cos = sin, ∫sin = -cos
        a = Sequence(s, [0.5, 0.0, 0.5])
        sin_ = Sequence(s, [0.5im, 0.0, -0.5im])
        test_action(∫, a, sin_; inplace! = integrate!)
        @test ∫(∫(a)) == project(∫, s, s, ComplexF64)^2 * a == -a
        @test differentiate(∫(a)) == a
        @test_throws ArgumentError integrate!(fill(complex(Inf), Fourier(2, 1.0)), a)

        # cₖ = aₖ/(iωk) = -2i aₖ/k at ω = 0.5
        test_action(∫, Sequence(Fourier(2, 0.5), [1.0, 2.0im, 3.0, -2.0 + 1.0im, 0.5]),
            Sequence(Fourier(2, 0.5), [1.0im, -4.0, 0.0, 2.0 + 4.0im, -0.5im]); inplace! = integrate!)

        c = integrate(interval.(a))
        @test all(isequal_interval.(real.(coefficients(c)), interval(0.0)))
        @test all(isequal_interval.(imag.(coefficients(c)), interval.([0.5, 0.0, -0.5])))
    end

    @testset "Chebyshev" begin
        ∫ = Integral()

        # row i reads the columns i-1 and i+1
        @test domain(∫, Chebyshev(3)) == Chebyshev(4)
        b = Sequence(Chebyshev(7), collect(1.0:8.0))
        @test (Projection(Chebyshev(3)) * ∫) * b ≈ project(∫(b), Chebyshev(3))
        @test codomain(∫, Chebyshev(3)) == Chebyshev(4)

        @test eltype(integrate(Sequence(Chebyshev(2), [1, 2, 3]))) == Float64

        # cᵢ = (aᵢ₋₁ - aᵢ₊₁)/(2i), c₀ = 0
        test_action(∫, Sequence(Chebyshev(0), [2.0]), Sequence(Chebyshev(1), [0.0, 1.0]); inplace! = integrate!)
        test_action(∫, Sequence(Chebyshev(1), [1.0, 3.0]), Sequence(Chebyshev(2), [0.0, 0.5, 0.75]); inplace! = integrate!)
        a3 = Sequence(Chebyshev(3), [1.0, 2.0, 3.0, 4.0])
        test_action(∫, a3, Sequence(Chebyshev(4), [0.0, -1.0, -0.5, 0.5, 0.5]); inplace! = integrate!)
        @test differentiate(∫(a3)) == a3

        a = Sequence(Chebyshev(2), [1.0, 0.5, 0.5])
        @test ∫(∫(a))[0] == 0.0 && ∫(∫(a))[1] != 0.0
        @test differentiate(∫(∫(a3)), 2) ≈ a3

        @test ∫(Sequence(Chebyshev(1), ComplexF64[2 + 2im, 4.0])) == Sequence(Chebyshev(2), ComplexF64[0.0, 1 + 1im, 1.0])
        @test integrate(Sequence(Chebyshev(1), interval.([1.0, 3.0]))) == Sequence(Chebyshev(2), interval.([0.0, 0.5, 0.75]))
    end

    @testset "No integration" begin
        ∫⁰ = Integral(nothing)
        for s ∈ (Taylor(2), Fourier(1, 1.0), Chebyshev(2))
            a = Sequence(s, [0.5, 1.0, 0.5])
            @test domain(∫⁰, s) == codomain(∫⁰, s) == s
            test_action(∫⁰, a, a; inplace! = (c, a) -> integrate!(c, a, nothing))
        end
        @test eltype(integrate(Sequence(Taylor(2), [1, 2, 3]), nothing)) == Int
    end

    @testset "Tensor space" begin
        # `dim`: the Fourier direction, made mean-free
        function check(s, dim, α)
            a = Sequence(s, collect(1.0:dimension(s)))
            selectdim(a, dim, 0) .= 0.0
            ℐ = Integral(conditions(α))
            @test order(ℐ) == α
            @test project(ℐ, s, codomain(ℐ, s), ComplexF64) * a ≈ integrate(a, conditions(α)) == ℐ(a)
            @test differentiate(ℐ(a), α) ≈ a
        end

        check(Taylor(2) ⊗ Fourier(2, 0.5) ⊗ Chebyshev(2), 2, (1, 1, 1))
        check(Fourier(1, 1.0) ⊗ Taylor(1) ⊗ Chebyshev(3), 1, (0, 1, 1))
        check(Chebyshev(3) ⊗ Fourier(1, 1.0) ⊗ Chebyshev(2), 2, (1, 0, 1))

        # c₍ₖ,ᵢ₎ = -2i a₍ₖ,ᵢ₎/k at ω = 0.5, the mean is sent to zero
        s = Fourier(1, 0.5) ⊗ Taylor(1)
        ℰ = (E₀, nothing)
        a = Sequence(s, collect(1.0:dimension(s)))
        a₀ = copy(a)
        selectdim(a₀, 1, 0) .= 0.0
        @test integrate(a, ℰ) == integrate(a₀, ℰ) == Sequence(s, [2.0im, 0.0, -6.0im, 8.0im, 0.0, -12.0im])
        @test integrate(a, ℰ) ≈ project(Integral(ℰ), s, codomain(Integral(ℰ), s), ComplexF64) * a

        s = Taylor(0) ⊗ Chebyshev(0) ⊗ Fourier(2, 1.0)
        a = Sequence(s, [1.0, 2.0, 3.0, 4.0, 5.0])
        r = Integral(nothing, E₀, nothing) * a
        @test space(r) == Taylor(0) ⊗ Chebyshev(1) ⊗ Fourier(2, 1.0)
        for k ∈ -2:2
            r₁ = Integral() * Sequence(Chebyshev(0), [a[(0, 0, k)]])
            @test r[(0, 0, k)] == r₁[0] && r[(0, 1, k)] == r₁[1]
        end
    end

    @testset "Condition" begin
        ∫₋₁ = Integral(Evaluation(-1.0))
        inplace!(c, a) = integrate!(c, a, Evaluation(-1.0))
        @test domain(∫₋₁, Chebyshev(3)) == UndefSpace() # the T₀ row is dense
        @test codomain(∫₋₁, Chebyshev(3)) == Chebyshev(4)
        test_action(∫₋₁, Sequence(Chebyshev(0), [2.0]), Sequence(Chebyshev(1), [2.0, 1.0]); inplace! = inplace!)
        test_action(∫₋₁, Sequence(Chebyshev(1), [1.0, 3.0]), Sequence(Chebyshev(2), [-0.5, 0.5, 0.75]); inplace! = inplace!)
        # the T₀ row holds 2/3: only ≈
        test_action(∫₋₁, Sequence(Chebyshev(3), [1.0, 2.0, 3.0, 4.0]), Sequence(Chebyshev(4), [-1.0, -1.0, -0.5, 0.5, 0.5]); inplace! = inplace!, cmp = ≈)
        @test ∫₋₁(Sequence(Chebyshev(1), ComplexF64[2 + 2im, 4.0])) == Sequence(Chebyshev(2), ComplexF64[0 + 2im, 1 + 1im, 1.0])
        @test integrate(Sequence(Chebyshev(1), interval.([1.0, 3.0])), Evaluation(interval(-1.0))) == Sequence(Chebyshev(2), interval.([-0.5, 0.5, 0.75]))

        for x ∈ (-1.0, 0.3, 1.0), s ∈ (Taylor(4), Fourier(3, 1.0), Chebyshev(4))
            ℐ = Integral(Evaluation(x))
            a = Sequence(s, collect(1.0:dimension(s)))
            s isa Fourier && (a[0] = 0.0)
            c, c₀ = ℐ(a), Integral()(a)
            @test all(c[k] == c₀[k] for k ∈ indices(space(c)) if k != 0)
            @test abs(c(x)) ≤ 1e-13
            @test differentiate(c) ≈ a
            @test project(ℐ, s, space(c), eltype(c)) * a ≈ c == mul!(fill(eltype(c)(Inf), space(c)), ℐ, a)
        end
        @test Integral(Evaluation(0.0))(Sequence(Taylor(2), [1.0, -1.0, 1.0])) == Integral()(Sequence(Taylor(2), [1.0, -1.0, 1.0]))

        u = Sequence(Chebyshev(2), [1.0, 0.5, 0.25])
        W = ∫₋₁(∫₋₁(u))
        @test (∫₋₁ * ∫₋₁) * u == W
        @test abs(W(-1.0)) ≤ 1e-13 && abs(differentiate(W)(-1.0)) ≤ 1e-13
        @test differentiate(W, 2) ≈ u

        s = Taylor(2) ⊗ Chebyshev(2) ⊗ Fourier(1, 1.0)
        a = Sequence(s, ComplexF64.(1.0:dimension(s)))
        selectdim(a, 3, 0) .= 0.0
        for ℰ ∈ ((Evaluation(0.5), Evaluation(-1.0), Evaluation(0.2)), (E₀, Evaluation(1.0), nothing))
            ℐ = Integral(ℰ)
            c = ℐ(a)
            @test project(ℐ, s, codomain(ℐ, s), ComplexF64) * a ≈ c == integrate(a, ℰ)
            @test differentiate(c, order(ℐ)) ≈ a
            for (d, xᵢ) ∈ enumerate(RadiiPolynomial._integral_value(ℰ))
                isnothing(xᵢ) || @test maximum(abs, coefficients(evaluate(c, ntuple(i -> i == d ? xᵢ : nothing, 3)))) ≤ 1e-12
            end
        end

        # ∫odd stays even, ∫even loses its symmetry
        sE, sO = evensym(Fourier(3, 1.0)), oddsym(Fourier(3, 1.0))
        full(x) = Sequence(desymmetrize(space(x)), [RadiiPolynomial.getcoefficient(x, (desymmetrize(space(x)), j)) for j ∈ -3:3])
        for (s, codom) ∈ ((sO, sE), (sE, RadiiPolynomial._compatible_space_with_constant_index(sO)))
            ℐ = Integral(Evaluation(0.3))
            a = Sequence(s, ComplexF64[0.0, 2.0, 0.0, 3.0][1:dimension(s)])
            @test domain(ℐ, s) == UndefSpace()
            @test codomain(ℐ, s) == codom
            @test full(ℐ(a)) ≈ ℐ(full(a))
            @test abs(ℐ(a)(0.3)) ≤ 1e-13
        end

        @testset "InfiniteSequence error propagation" begin
            finite, tail = map(f -> ((X, s, p) -> f(Float64, X, s, p)), (RadiiPolynomial._integral_condition_finite_error, RadiiPolynomial._integral_condition_tail_error))
            X = Ell1(GeometricWeight(2.0))

            # the factors bound |(∫ eⱼ)(x)| / wⱼ over j ≤ N and j > N
            for s ∈ (Taylor(3), Fourier(3, 0.5), Chebyshev(0), Chebyshev(1), Chebyshev(3)), x ∈ (-1.0, 0.3, 1.0, 0.5im)
                s₊ = s isa Fourier ? Fourier(40, 0.5) : typeof(s)(40)
                col = map(indices(s₊)) do j
                    e = zeros(ComplexF64, s₊)
                    e[j] = 1.0
                    abs(Integral(Evaluation(x))(e)[0]) / norm(e, X)
                end
                head = [c for (j, c) ∈ zip(indices(s₊), col) if abs(j) ≤ order(s)]
                rest = [c for (j, c) ∈ zip(indices(s₊), col) if abs(j) > order(s)]
                @test maximum(head) ≤ finite(X, s, x) * (1 + 1e-12)
                @test maximum(rest) ≤ tail(X, s, x) * (1 + 1e-12)
                if s isa Chebyshev && isreal(x) && abs(x) == 1
                    @test maximum(head) ≈ finite(X, s, x)
                    @test maximum(rest) ≈ tail(X, s, x)
                end
            end

            # at -1: finite and total 1 + ν, cross 1/(2ν(j-1)) + 1/(νʲ(j²-1)) at j = N+1
            a = InfiniteSequence(Sequence(Chebyshev(3), [1.0, 0.5, 0.2, 0.05]), X; finite_error = 0.5, tail_error = 0.25, total_error = 0.75)
            r₀, r = integrate(a), integrate(a, Evaluation(-1.0))
            @test sequence(r) == integrate(sequence(a), Evaluation(-1.0))
            @test finite_error(r) ≈ (1 + 2.0) * 0.5 + (1 / (2 * 2.0 * 3) + 1 / (2.0^4 * 15)) * 0.25
            @test tail_error(r) == tail_error(r₀)
            @test total_error(r) ≈ min(finite_error(r) + tail_error(r), (1 + 2.0) * 0.75)
            @test banachspace(r) == X

            @test_throws DomainError integrate(a, Evaluation(3.0)) # outside the Bernstein ellipse
            b = InfiniteSequence(Sequence(Chebyshev(1), [1.0, 3.0]), Ell1(IdentityWeight()))
            @test iszero(total_error(integrate(b, Evaluation(-1.0))))

            factors = map(f -> ((X, s, p) -> f(Float64, X, s, p)), (RadiiPolynomial._integral_finite_error, RadiiPolynomial._integral_cross_error,
                       RadiiPolynomial._integral_tail_error, RadiiPolynomial._integral_total_error))
            κf, κc, κt, κo = factors

            # the factors bound the column norms on the head rows and on the others
            X² = Ell1((GeometricWeight(2.0), GeometricWeight(1.5)))
            for (s, big, ℰ) ∈ ((Taylor(2) ⊗ Chebyshev(2), Taylor(9) ⊗ Chebyshev(9), (E₀, Evaluation(-1.0))),
                               (Taylor(2) ⊗ Chebyshev(2), Taylor(9) ⊗ Chebyshev(9), (Evaluation(0.25), Evaluation(1.0))),
                               (Fourier(1, 1.0) ⊗ Taylor(2), Fourier(6, 1.0) ⊗ Taylor(9), (Evaluation(-0.5), nothing)))
                head = codomain(Integral(ℰ), s)
                fin = cr = tl = tot = 0.0
                for j ∈ indices(big)
                    all(abs.(j) .≤ Tuple(order(big)) .- 2) || continue
                    e = zeros(ComplexF64, big)
                    e[j] = 1.0
                    img = Integral(ℰ)(e)
                    w = norm(e, X²)
                    h, t = norm(project(img, head), X²) / w, norm(img, X²) / w
                    if all(abs.(j) .≤ Tuple(order(s)))
                        fin = max(fin, t)
                    else
                        cr, tl = max(cr, h), max(tl, t - h)
                    end
                    tot = max(tot, t)
                end
                @test fin ≤ κf(X², s, ℰ) * (1 + 1e-12)
                @test cr ≤ κc(X², s, ℰ) * (1 + 1e-12)
                @test tl ≤ κt(X², s, ℰ) * (1 + 1e-12)
                @test tot ≤ κo(X², s, ℰ) * (1 + 1e-12)
            end
            Y² = Ell1((GeometricWeight(2.0), GeometricWeight(2.0)))
            c = InfiniteSequence(Sequence(Taylor(2) ⊗ Taylor(2), ones(9)), Y²; finite_error = 0.5, tail_error = 0.25, total_error = 0.75)
            t = integrate(c, (Evaluation(0.5), E₀))
            @test finite_error(t) == (2.0 + 0.5) * 2.0 * 0.5 + 0.5 * 0.25^3 / 4 * 2.0 * 0.25
            @test total_error(t) == min(finite_error(t) + tail_error(t), (2.0 + 0.5) * 2.0 * 0.75)
        end
    end

    @testset "Cartesian space" begin
        a = Sequence(Taylor(2)^2 × Fourier(1, 1.0) × Chebyshev(2), collect(1.0:12.0))
        component(a, 2)[0] = 0.0 # mean-free Fourier component
        ∫ = Integral()
        c = ∫(a)
        codom = Taylor(3)^2 × Fourier(1, 1.0) × Chebyshev(3)
        @test c == integrate!(fill(complex(Inf), codom), a) == mul!(fill(complex(Inf), codom), ∫, a)
        @test component(c, 1) == integrate(component(a, 1))
        @test component(c, 3) == integrate(component(a, 3))
    end

    @testset "Symmetric space" begin
        sE, sO = evensym(Fourier(3, 1.0)), oddsym(Fourier(3, 1.0))
        ∫ = Integral()

        @test codomain(∫, sE) == domain(∫, sE) == sO
        @test codomain(∫, sO) == domain(∫, sO) == sE

        # aₖ/(iωk) on k = 1, 2, 3
        a = Sequence(sE, ComplexF64[0.0, 2.0, 0.0, 3.0])
        expected = Sequence(sO, ComplexF64[-2.0im, 0.0, -1.0im])
        test_action(∫, a, expected; inplace! = integrate!)

        full(x) = Sequence(desymmetrize(space(x)), [RadiiPolynomial.getcoefficient(x, (desymmetrize(space(x)), j)) for j ∈ -3:3])
        @test integrate(full(a)) == full(expected)

        @test differentiate(∫(a)) == a

        @test domain(Integral(nothing), sE) == codomain(Integral(nothing), sE) == sE
        @test Integral(nothing) * a == integrate(a, nothing) == a

        a_mean = Sequence(sE, ComplexF64[1.0, 2.0, 0.0, 3.0])
        @test integrate(a_mean) == ∫(a_mean) == expected

        @testset "image of the group" begin
            F, T, C = Fourier(2, 1.0), Taylor(4), Chebyshev(4)
            for s ∈ (evensym(F), oddsym(F), evensym(T), oddsym(T), evensym(C), oddsym(C)), x ∈ (nothing, 0.0, 0.3)
                test_image_symmetry(Integral(Evaluation(x)), symseq(s))
            end
            @test codomain(∫, evensym(T)) == oddsym(Taylor(5))
            @test codomain(∫, evensym(C)) == oddsym(Chebyshev(5))
            @test codomain(∫, oddsym(C)) == evensym(Chebyshev(5)) # zero constant coefficient
            @test domain(∫, oddsym(Taylor(5))) == evensym(T)

            # a(e^{2iπ/3} x) = a(x)
            s₃ = SymmetricSpace(Taylor(6), Group(GroupElement(LatticeAut([1;;]), Cocycle(0//1, [2//3]))))
            @test codomain(∫, s₃) == SymmetricSpace(Taylor(7), Group(GroupElement(LatticeAut([1;;]), Cocycle(4//3, [2//3]))))
            @test domain(∫, codomain(∫, s₃)) == s₃
            test_image_symmetry(∫, symseq(s₃))

            # a condition keeps the elements with θ = 0, and the ones fixing its value
            @test codomain(Integral(Evaluation(0.0)), evensym(F)) == oddsym(F)
            @test codomain(Integral(Evaluation(0.0)), evensym(T)) == oddsym(Taylor(5))
            @test codomain(Integral(Evaluation(0.0)), evensym(C)) == oddsym(Chebyshev(5))
            odd = GroupElement(LatticeAut([1;;]), Cocycle(1//1, [1//1]))
            @test codomain(Integral(Evaluation(0.3)), oddsym(T)) == evensym(Taylor(5))
            @test symmetry(codomain(Integral(Evaluation(0.3)), evensym(T))) == RadiiPolynomial._trivial_symmetry(Val(1))
            test_image_symmetry(Integral(Evaluation(0.3)), symseq(evensym(T)); dropped = (odd,))

            for s ∈ (evensym(F) ⊗ oddsym(T), oddsym(C) ⊗ oddsym(F), evensym(T) ⊗ C, d4sym(F ⊗ F)),
                    ℰ ∈ ((Evaluation(nothing), nothing), (nothing, Evaluation(nothing)), (Evaluation(0.0), Evaluation(nothing)), (Evaluation(0.3), Evaluation(0.0)))
                test_image_symmetry(Integral(ℰ), symseq(s))
            end
            @test codomain(Integral(Evaluation(nothing), nothing), evensym(F) ⊗ oddsym(T)) == oddsym(F) ⊗ oddsym(T)

            # an exchange of the variables is kept when both are integrated without a value
            sd = d4sym(F ⊗ F)
            @test length(elements(symmetry(codomain(Integral(Evaluation(nothing), Evaluation(nothing)), sd)))) == 8
            @test length(elements(symmetry(codomain(Integral(Evaluation(0.0), Evaluation(0.0)), sd)))) == 4
            test_image_symmetry(Integral(Evaluation(nothing), Evaluation(nothing)), symseq(sd))
            test_image_symmetry(Integral(Evaluation(nothing), nothing), symseq(sd); dropped = filter(g -> g.lattice_aut.matrix[1,1] == 0, collect(elements(symmetry(sd)))))

            # a(-x₁, -x₂) = a(x₁, x₂): the condition keeps the image only on a slice mapped to itself
            g = GroupElement(LatticeAut([-1 0 ; 0 -1]), Cocycle(0//1, [0//1, 0//1]))
            g′ = GroupElement(LatticeAut([-1 0 ; 0 -1]), Cocycle(1//1, [0//1, 0//1]))
            sg = SymmetricSpace(F ⊗ F, Group(g))
            @test codomain(Integral(Evaluation(nothing), nothing), sg) == codomain(Integral(Evaluation(0.0), nothing), sg) == SymmetricSpace(F ⊗ F, Group(g′))
            @test codomain(Integral(Evaluation(0.3), nothing), sg) == SymmetricSpace(F ⊗ F)
            test_image_symmetry(Integral(Evaluation(0.3), nothing), symseq(sg); dropped = (g′,))
        end
    end

    @testset "InfiniteSequence error propagation" begin
        factors = map(f -> ((X, s, p) -> f(Float64, X, s, p)), (RadiiPolynomial._integral_finite_error, RadiiPolynomial._integral_cross_error,
                   RadiiPolynomial._integral_tail_error, RadiiPolynomial._integral_total_error))
        finite, cross, tail, total = factors
        X = Ell1(GeometricWeight(2.0))
        X² = Ell1((GeometricWeight(2.0), GeometricWeight(2.0)))

        # Taylor: finite and total ν, tail ν/(N+2)
        ∫a = integrate(InfiniteSequence(Sequence(Taylor(2), [1.0, 1.0, 1.0]), X; finite_error = 0.5, tail_error = 0.25, total_error = 0.75))
        @test finite_error(∫a) == 2.0 * 0.5
        @test tail_error(∫a) == 0.5 * 0.25
        @test total_error(∫a) == min(2.0 * 0.5 + 0.5 * 0.25, 2.0 * 0.75)
        @test banachspace(∫a) == X

        for Y ∈ (X, Ell1(IdentityWeight()))
            b = InfiniteSequence(Sequence(Fourier(1, 1.0), [0.5im, 0.0, -0.5im]), Y)
            @test sequence(integrate(b)) == integrate(sequence(b))
            @test iszero(total_error(integrate(b)))
            @test banachspace(integrate(b)) == Y
        end

        # identity weight = geometric weight of rate 1
        errors(s, Y, ℰ) = (r = integrate(InfiniteSequence(ones(s), Y; finite_error = 0.5, tail_error = 0.25, total_error = 0.75), ℰ);
                           (finite_error(r), tail_error(r), total_error(r)))
        @test errors(Chebyshev(3), Ell1(IdentityWeight()), Evaluation(0.5)) == errors(Chebyshev(3), Ell1(GeometricWeight(1.0)), Evaluation(0.5))
        let s = Taylor(1) ⊗ Chebyshev(3), ℰ = (nothing, Evaluation(-1.0))
            @test errors(s, Ell1(IdentityWeight()), ℰ) == errors(s, Ell1((GeometricWeight(1.0), GeometricWeight(1.0))), ℰ)
        end
        r = integrate(InfiniteSequence(ones(Interval{Float64}, Chebyshev(3)), Ell1(); finite_error = interval(0.5), tail_error = interval(0.25), total_error = interval(0.75)), Evaluation(exact(1)))
        @test isguaranteed(finite_error(r)) & isguaranteed(tail_error(r)) & isguaranteed(total_error(r))
        @test banachspace(r) == Ell1()

        d = InfiniteSequence(Sequence(Taylor(2), [1.0, 1.0, 1.0]), X; finite_error = 0.5, tail_error = 0.25, total_error = 0.75)
        ∫⁰d = integrate(d, nothing)
        @test sequence(∫⁰d) == sequence(d)
        @test (finite_error(∫⁰d), tail_error(∫⁰d), total_error(∫⁰d)) == (0.5, 0.25, 0.75)

        # tensor tail: max_i tailᵢ ∏_{l≠i} totalₗ
        s² = Taylor(2) ⊗ Taylor(2)
        @test finite(X², s², (E₀, E₀)) == total(X², s², (E₀, E₀)) == 2.0 * 2.0
        @test tail(X², s², (E₀, E₀)) == 0.5 * 2.0
        @test tail_error(integrate(InfiniteSequence(Sequence(s², ones(9)), X²; finite_error = 0.0, tail_error = 1.0, total_error = 1.0), (E₀, E₀))) == 1.0
        @test finite(X², s², (E₀, nothing)) == total(X², s², (E₀, nothing)) == 2.0
        @test finite_error(integrate(InfiniteSequence(Sequence(s², ones(9)), X²; finite_error = 0.5, tail_error = 0.0, total_error = 0.5), (E₀, nothing))) == 2.0 * 0.5

        # Fourier: finite 1/ω (0 when N = 0), tail 1/(ω(N+1)), total 1/ω
        f = InfiniteSequence(Sequence(Fourier(3, 0.5), [0, 0, 0.5im, 0, -0.5im, 0, 0]), X; finite_error = 0.25, tail_error = 1.0, total_error = 1.25)
        ∫f = integrate(f)
        @test sequence(∫f) == integrate(sequence(f))
        @test finite_error(∫f) == 2.0 * 0.25
        @test tail_error(∫f) == 0.5 * 1.0
        @test total_error(∫f) == min(2.0 * 0.25 + 0.5 * 1.0, 2.0 * 1.25)
        @test finite(X, Fourier(0, 0.5), E₀) == 0.0
        @test total(X, Fourier(0, 0.5), E₀) == inv(0.5)

        @test cross(X, Taylor(2), E₀) == cross(X, Fourier(3, 1.0), E₀) == 0.0

        @testset "Chebyshev: triangular propagation" begin
            # a tail column j reaches the head row j-1
            for ν ∈ (1.0, 1.5, 2.0), N ∈ (0, 1, 3, 8)
                Xν = Ell1(GeometricWeight(ν))
                cols = _calculus_chebyshev_columns(integrate, Chebyshev(N+1), Xν, Xν)
                _calculus_test_chebyshev_factors(factors, Xν, N, cols, E₀)
                # attained at j = 0
                @test finite(Xν, Chebyshev(N), E₀) == total(Xν, Chebyshev(N), E₀) == ν
            end

            a = InfiniteSequence(Sequence(Chebyshev(3), [1.0, 0.5, 0.2, 0.05]), X; finite_error = 0.5, tail_error = 0.25, total_error = 0.75)
            _calculus_test_triangular(integrate(a), factors, X, Chebyshev(3), E₀)
            @test banachspace(integrate(a)) == X

            @test finite(Ell1(GeometricWeight(1.0)), Chebyshev(2), E₀) == 1.0
            @test cross(X, Chebyshev(2), nothing) == 0.0
            @test finite(X, Chebyshev(2), nothing) == tail(X, Chebyshev(2), nothing) == 1.0
        end
    end

    @testset "Composition" begin
        ∫ = Integral()
        a = Sequence(Taylor(2), [1.0, -1.0, 1.0])

        ∫² = ∫ * ∫
        @test ∫²(a) == ∫(∫(a)) == Sequence(Taylor(4), [0.0, 0.0, 1/2, -1/6, 1/12])
        @test codomain(∫², Taylor(3)) == Taylor(5)
        @test project(∫², Taylor(2), Taylor(4), Float64) * a == ∫²(a)

        @test ∫^1 == ∫
        @test ∫^2 == ∫²
        @test (∫^3)(a) == ∫(∫(∫(a)))
        @test (∫^0)(a) == a
        @test_throws DomainError ∫^(-1)
        n = -1
        @test_throws DomainError ∫^n
    end

end
