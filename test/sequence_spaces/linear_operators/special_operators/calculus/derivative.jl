@testset "Derivative" begin

    @testset "Constructors and algebra" begin
        _calculus_test_algebra(Derivative)
    end

    @testset "Taylor" begin
        ∂¹ = Derivative(1)
        @test codomain(∂¹, Taylor(3)) == Taylor(2)
        @test codomain(Derivative(4), Taylor(3)) == Taylor(0)
        @test domain(Derivative(2), Taylor(3)) == Taylor(5)
        @test domain(Derivative(0), Taylor(3)) == codomain(Derivative(0), Taylor(3)) == Taylor(3)

        a_int = Sequence(Taylor(2), [1, 2, 3])
        @test eltype(differentiate(a_int, 0)) == Int
        @test differentiate(a_int, 0) == a_int

        a = Sequence(Taylor(2), [1.0, -1.0, 1.0])
        test_action(∂¹, a, Sequence(Taylor(1), [-1.0, 2.0]); inplace! = differentiate!)
        test_action(Derivative(4), a, Sequence(Taylor(0), [0.0]); inplace! = (c, a) -> differentiate!(c, a, 4))
        test_action(Derivative(2), Sequence(Taylor(3), [1.0, 2.0, 3.0, 4.0]), Sequence(Taylor(1), [6.0, 24.0]);
            inplace! = (c, a) -> differentiate!(c, a, 2))
        @test ∂¹(∂¹(a)) == Sequence(Taylor(0), [2.0])
        @test_throws ArgumentError differentiate!(zeros(Taylor(5)), a)

        @test ∂¹(Sequence(Taylor(2), ComplexF64[1 + 1im, -1.0, 2im])) == Sequence(Taylor(1), ComplexF64[-1.0, 4im])
        @test ∂¹(interval.(a)) == Sequence(Taylor(1), interval.([-1.0, 2.0]))
    end

    @testset "Fourier" begin
        ω = 1.5
        s = Fourier(2, ω)
        @test domain(Derivative(3), s) == codomain(Derivative(3), s) == s

        a = Sequence(s, ComplexF64[1.0, 2.0, 3.0, -2.0, 0.5])
        c0 = differentiate(Sequence(s, [1.0, 2.0, 3.0, -2.0, 0.5]), 0)
        @test eltype(c0) == ComplexF64
        @test c0 == a

        # (∂ⁿa)ₖ = (iωk)ⁿ aₖ
        for (n, expected) ∈ (1 => [-3.0im, -3.0im, 0.0, -3.0im, 1.5im], 2 => [-9.0, -4.5, 0.0, 4.5, -4.5],
                             3 => [27.0im, 6.75im, 0.0, 6.75im, -13.5im], 4 => [81.0, 10.125, 0.0, -10.125, 40.5])
            test_action(Derivative(n), a, Sequence(s, ComplexF64.(expected)); inplace! = (c, a) -> differentiate!(c, a, n))
        end
        @test Derivative(1)(Derivative(1)(a)) == Derivative(2)(a)
        @test_throws ArgumentError differentiate!(fill(complex(Inf), Fourier(1, ω)), a)

        x = interval(1) / interval(3)
        d = Derivative(1)(Sequence(Fourier(1, 1.0), [complex(x), complex(interval(0.0)), complex(x)]))
        @test in_interval(1/3, imag(d[1]))
        @test in_interval(-1/3, imag(d[-1]))
        @test isequal_interval(real(d[0]), interval(0.0)) & isequal_interval(imag(d[0]), interval(0.0))
    end

    @testset "Chebyshev" begin
        ∂¹ = Derivative(1)
        # row i reads every column j > i with j - i odd
        @test domain(∂¹, Chebyshev(3)) == UndefSpace()
        @test domain(Derivative(0), Chebyshev(3)) == Chebyshev(3)
        @test codomain(∂¹, Chebyshev(3)) == Chebyshev(2)
        @test codomain(Derivative(2), Chebyshev(3)) == Chebyshev(1)

        a_int = Sequence(Chebyshev(2), [1, 2, 3])
        @test eltype(differentiate(a_int, 0)) == Int
        @test differentiate(a_int, 0) == a_int

        # cᵢ = 2 Σ j aⱼ over j > i with j - i odd
        a = Sequence(Chebyshev(3), [1.0, 2.0, 3.0, 4.0])
        test_action(∂¹, a, Sequence(Chebyshev(2), [28.0, 12.0, 24.0]); inplace! = differentiate!)
        @test project(Derivative(0), Chebyshev(3), Chebyshev(3), Float64)(a) == a
        @test_throws ArgumentError differentiate!(zeros(Chebyshev(5)), a)

        a2 = Sequence(Chebyshev(2), [1.0, 0.5, 0.5])
        @test ∂¹(a2) == Sequence(Chebyshev(1), [1.0, 2.0])
        @test ∂¹(interval.(a2)) == Sequence(Chebyshev(1), interval.([1.0, 2.0]))
        @test ∂¹(Sequence(Chebyshev(3), ComplexF64[1 + 1im, 2.0, 3.0, 4im])) == Sequence(Chebyshev(2), ComplexF64[4 + 24im, 12.0, 24.0im])
        @test differentiate(Sequence(Chebyshev(0), [5.0]), 1) == Sequence(Chebyshev(0), [0.0])

        # order 2: cᵢ = Σ j(j² - i²) aⱼ over j > i with j - i even
        ∂² = Derivative(2)
        @test domain(∂², Chebyshev(3)) == UndefSpace()
        test_action(∂², a, Sequence(Chebyshev(1), [24.0, 96.0]); inplace! = (c, a) -> differentiate!(c, a, 2))
        a5 = Sequence(Chebyshev(5), [1.0, -2.0, 0.5, 3.0, -1.0, 2.0])
        @test ∂²(interval.(a5)) == interval.(∂²(a5))
        a9 = Sequence(Chebyshev(9), [sin(1.7i) for i ∈ 1:10])
        for n ∈ (3, 5)
            @test differentiate(a9, n) ≈ foldl((b, _) -> ∂¹(b), 1:n; init = a9)
            @test project(Derivative(n), Chebyshev(9), Chebyshev(9-n), Float64) ≈
                foldl((M, k) -> project(∂¹, Chebyshev(9-k), Chebyshev(8-k), Float64) * M, 1:n-1; init = project(∂¹, Chebyshev(9), Chebyshev(8), Float64))
        end
        @test differentiate(Sequence(Chebyshev(4), [1, 2, 3, 4, 5]), 2) == Sequence(Chebyshev(2), [344, 96, 240])
        @test differentiate(a2, 3) == Sequence(Chebyshev(0), [0.0])
        @test ∂²(integrate(integrate(a5))) ≈ a5
    end

    @testset "Tensor space" begin
        # ∂ₓ∂ᵧ∂_z keeps the modes (1, k ≠ 0, 1)
        s = Taylor(1) ⊗ Fourier(1, 1.0) ⊗ Chebyshev(1)
        a = Sequence(s, collect(1.0:12.0))
        ∂₁₁₁ = Derivative((1, 1, 1))
        @test project(∂₁₁₁, s, codomain(∂₁₁₁, s), ComplexF64) * a == differentiate(a, (1, 1, 1)) ==
            Sequence(Taylor(0) ⊗ Fourier(1, 1.0) ⊗ Chebyshev(0), ComplexF64[-16.0im, 0.0, 24.0im])
        @test differentiate(a, (0, 0, 0)) == Sequence(s, ComplexF64.(collect(1.0:12.0)))

        @test eltype(differentiate(Sequence(Taylor(1) ⊗ Taylor(1), collect(1.0:4.0)), (1, 1))) == Float64
        @test eltype(differentiate(Sequence(Taylor(1) ⊗ Fourier(1, 1.0), collect(1.0:6.0)), (1, 1))) == ComplexF64

        @test domain(Derivative((0, 1)), Taylor(1) ⊗ Chebyshev(2)) == UndefSpace()
        @test codomain(Derivative((0, 1)), Taylor(1) ⊗ Chebyshev(2)) == Taylor(1) ⊗ Chebyshev(1)
        @test domain(Derivative((1, 2)), Taylor(1) ⊗ Taylor(2)) == Taylor(2) ⊗ Taylor(4)

        @test differentiate(Sequence(Taylor(1) ⊗ Taylor(1), interval.(collect(1.0:4.0))), (1, 1)) ==
            Sequence(Taylor(0) ⊗ Taylor(0), interval.([4.0]))

        @testset "each base space as a first and as a later factor" begin
            @test differentiate(Sequence(Taylor(1) ⊗ Taylor(2), collect(1.0:6.0)), (1, 0)) ==
                Sequence(Taylor(0) ⊗ Taylor(2), [2.0, 4.0, 6.0])
            @test differentiate(Sequence(Taylor(1) ⊗ Taylor(0), collect(1.0:2.0)), (1, 1)) == Sequence(Taylor(0) ⊗ Taylor(0), [0.0])
            @test differentiate(Sequence(Taylor(0) ⊗ Chebyshev(0), [3.0]), (0, 1)) == Sequence(Taylor(0) ⊗ Chebyshev(0), [0.0])

            ω = 1.5
            vals = ComplexF64[1.0, 2.0, 3.0, -2.0, 0.5]
            ∂¹vals, ∂³vals = ComplexF64[-3.0im, -3.0im, 0.0, -3.0im, 1.5im], ComplexF64[27.0im, 6.75im, 0.0, 6.75im, -13.5im]
            s₁, s₂ = Fourier(2, ω) ⊗ Taylor(0), Taylor(0) ⊗ Fourier(2, ω)
            @test differentiate(Sequence(s₁, vals), (1, 0)) == Sequence(s₁, ∂¹vals)
            @test differentiate(Sequence(s₁, vals), (3, 0)) == Sequence(s₁, ∂³vals)
            @test differentiate(Sequence(s₂, vals), (0, 3)) == Sequence(s₂, ∂³vals)

            sT₁ = Taylor(3) ⊗ Fourier(1, 1.0)
            aT₁ = Sequence(sT₁, collect(1.0:12.0))
            test_action(Derivative((2, 0)), aT₁,
                Sequence(codomain(Derivative((2, 0)), sT₁), ComplexF64[6.0, 24.0, 14.0, 48.0, 22.0, 72.0]))
            @test differentiate(aT₁, (2, 0)) == Derivative((2, 0))(aT₁)

            sT₂ = Fourier(1, 1.0) ⊗ Taylor(3)
            aT₂ = Sequence(sT₂, collect(1.0:12.0))
            test_action(Derivative((0, 2)), aT₂,
                Sequence(codomain(Derivative((0, 2)), sT₂), ComplexF64[14.0, 16.0, 18.0, 60.0, 66.0, 72.0]))

            @test coefficients(differentiate(Sequence(Taylor(0) ⊗ Chebyshev(3), collect(1.0:4.0)), (0, 2))) ==
                coefficients(differentiate(Sequence(Chebyshev(3), collect(1.0:4.0)), 2)) == [24.0, 96.0]
            sC₂ = Chebyshev(4) ⊗ Taylor(2) ⊗ Chebyshev(3)
            aC₂ = Sequence(sC₂, collect(1.0:dimension(sC₂)))
            for α ∈ ((2, 0, 0), (0, 0, 2), (3, 1, 2))
                @test project(Derivative(α), sC₂, codomain(Derivative(α), sC₂), Float64) * aC₂ == differentiate(aC₂, α)
            end
        end
    end

    @testset "Cartesian space" begin
        a = Sequence(Taylor(2)^2 × Fourier(1, 1.0) × Chebyshev(2), collect(1.0:12.0))
        ∂¹ = Derivative(1)
        c = ∂¹(a)
        test_action(∂¹, a, Sequence(Taylor(1)^2 × Fourier(1, 1.0) × Chebyshev(1),
            ComplexF64[2.0, 6.0, 5.0, 12.0, -7.0im, 0.0, 9.0im, 22.0, 48.0]); inplace! = differentiate!)
        @test component(c, 1) == differentiate(component(a, 1))
        @test component(c, 3) == differentiate(component(a, 3))

        @test domain(∂¹, Taylor(2)^2) == Taylor(3)^2
        @test codomain(∂¹, Taylor(2)^2) == Taylor(1)^2
        @test codomain(∂¹, Taylor(2) × Fourier(1, 1.0)) == Taylor(1) × Fourier(1, 1.0)
    end

    @testset "Symmetric space" begin
        sE, sO = evensym(Fourier(2, 1.0)), oddsym(Fourier(2, 1.0))
        ∂¹ = Derivative(1)

        @test codomain(∂¹, sE) == sO
        @test domain(∂¹, sO) == sE
        @test codomain(Derivative(2), sE) == sE

        # (iωk)aₖ on k = 1, 2
        a = Sequence(sE, ComplexF64[1.0, 2.0, 3.0])
        expected = Sequence(sO, ComplexF64[2.0im, 6.0im])
        test_action(∂¹, a, expected; inplace! = differentiate!)

        c2 = differentiate(expected)
        @test space(c2) == sE
        @test c2 == differentiate(a, 2)

        @testset "image of the group" begin
            F, T, C = Fourier(2, 1.0), Taylor(4), Chebyshev(4)
            for s ∈ (sE, sO, evensym(T), oddsym(T), evensym(C), oddsym(C)), n ∈ 0:3
                test_image_symmetry(Derivative(n), symseq(s))
            end
            @test codomain(∂¹, evensym(T)) == oddsym(Taylor(3))
            @test codomain(∂¹, oddsym(C)) == evensym(Chebyshev(3))
            @test domain(∂¹, oddsym(Taylor(3))) == evensym(T)
            @test domain(∂¹, evensym(C)) == UndefSpace()

            # a(e^{2iπ/3} x) = a(x)
            s₃ = SymmetricSpace(Taylor(6), Group(GroupElement(LatticeAut([1;;]), Cocycle(0//1, [2//3]))))
            @test codomain(∂¹, s₃) == SymmetricSpace(Taylor(5), Group(GroupElement(LatticeAut([1;;]), Cocycle(2//3, [2//3]))))
            @test domain(∂¹, codomain(∂¹, s₃)) == s₃
            test_image_symmetry(∂¹, symseq(s₃))
            test_image_symmetry(Derivative(2), symseq(s₃))

            for s ∈ (sE ⊗ oddsym(T), oddsym(C) ⊗ sO, evensym(T) ⊗ C), n ∈ ((1, 0), (0, 1), (1, 2))
                test_image_symmetry(Derivative(n), symseq(s))
            end
            @test codomain(Derivative(1, 1), sE ⊗ oddsym(T)) == oddsym(F) ⊗ evensym(Taylor(3))

            # the elements exchanging the two variables are kept for equal orders
            exchange(s) = SymmetricSpace(s ⊗ s, Group(GroupElement(LatticeAut([0 1 ; 1 0]), Cocycle(0//1, [0//1, 0//1]))))
            for n ∈ ((1, 1), (2, 2)), s ∈ (d4sym(F ⊗ F), exchange(T), exchange(C), exchange(oddsym(T)))
                @test length(elements(symmetry(codomain(Derivative(n), s)))) == length(elements(symmetry(s)))
                test_image_symmetry(Derivative(n), symseq(s))
            end
            @test domain(Derivative(1, 1), codomain(Derivative(1, 1), d4sym(F ⊗ F))) == d4sym(F ⊗ F)
            sω = d4sym(F ⊗ Fourier(2, 2.0)) # different frequencies
            @test length(elements(symmetry(codomain(Derivative(1, 1), sω)))) == 8
            test_image_symmetry(Derivative(1, 1), symseq(sω))
            @test length(elements(symmetry(codomain(Derivative(1, 0), exchange(T))))) == 1
            test_image_symmetry(Derivative(1, 0), symseq(exchange(T)))

            sd = d4sym(F ⊗ F)
            mixing = filter(g -> g.lattice_aut.matrix[1,1] == 0, collect(elements(symmetry(sd))))
            @test length(mixing) == 4
            for n ∈ ((1, 0), (2, 1), (3, 1))
                @test length(elements(symmetry(codomain(Derivative(n), sd)))) == 4
                test_image_symmetry(Derivative(n), symseq(sd); dropped = mixing)
            end
            @test codomain(Derivative(1, 0), sd) == oddsym(F) ⊗ sE
        end
    end

    @testset "InfiniteSequence error propagation" begin
        factors = map(f -> ((X, s, p) -> f(Float64, X, s, p)), (RadiiPolynomial._derivative_finite_error, RadiiPolynomial._derivative_cross_error,
                   RadiiPolynomial._derivative_tail_error, RadiiPolynomial._derivative_total_error))
        finite, cross, tail, total = factors
        X = Ell1(GeometricWeight(2.0))

        # identity weight = geometric weight of rate 1
        let s = Taylor(1) ⊗ Chebyshev(3)
            errors(Y, α) = (r = differentiate(InfiniteSequence(ones(s), Y; finite_error = 0.5, tail_error = 0.25, total_error = 0.75), α);
                            (finite_error(r), tail_error(r), total_error(r)))
            @test errors(Ell1((IdentityWeight(), GeometricWeight(2.0))), (0, 1)) == errors(Ell1((GeometricWeight(1.0), GeometricWeight(2.0))), (0, 1))
            @test errors(Ell1(), (0, 0)) == errors(Ell1((GeometricWeight(1.0), GeometricWeight(1.0))), (0, 0)) == (0.5, 0.25, 0.75)
            @test_throws DomainError errors(Ell1((IdentityWeight(), GeometricWeight(2.0))), (1, 0))
            @test_throws DomainError errors(Ell1(), (0, 1))
            @test_throws DomainError differentiate(InfiniteSequence(ones(Taylor(2)), Ell1(); total_error = 0.1))
            r = differentiate(InfiniteSequence(ones(Interval{Float64}, s), Ell1((IdentityWeight(), GeometricWeight(interval(2.0)))); total_error = interval(0.1)), (0, 1))
            @test isguaranteed(total_error(r))
        end
        X² = Ell1((GeometricWeight(2.0), GeometricWeight(2.0)))

        # Taylor: finite max_{α≤k≤N} k!/(k-α)! ν⁻ᵏ, tail sup_{k>N}, total sup_{k≥α}
        Dc = differentiate(InfiniteSequence(Sequence(Taylor(2), [1.0, 1.0, 1.0]), X; finite_error = 1.0, tail_error = 1.0, total_error = 2.0))
        @test finite_error(Dc) == 0.5
        @test tail_error(Dc) == 0.375
        @test total_error(Dc) == min(0.5 + 0.375, 0.5 * 2.0)
        @test banachspace(Dc) == Ell1()

        @test finite(X, Taylor(3), 0) == tail(X, Taylor(3), 0) == total(X, Taylor(3), 0) == 1.0

        # Fourier: |ω| sup k ν⁻ᵏ
        @test finite(X, Fourier(3, 1.0), 1) == 0.5
        @test tail(X, Fourier(3, 1.0), 1) == 0.25
        @test total(X, Fourier(3, 1.0), 1) == 0.5
        # order α: |ω|ᵅ sup kᵅ ν⁻ᵏ
        for α ∈ 2:4, N ∈ (0, 3, 12), (ν, ω) ∈ ((2.0, 1.0), (1.1, 0.5))
            col = [(ω * j)^α / ν^j for j ∈ 1:2000]
            Y = Ell1(GeometricWeight(ν))
            @test finite(Y, Fourier(N, ω), α) ≈ maximum(view(col, 1:N); init = 0.0) rtol=1e-12
            @test tail(Y, Fourier(N, ω), α) ≈ maximum(view(col, N+1:2000)) rtol=1e-12
            @test total(Y, Fourier(N, ω), α) ≈ maximum(col) rtol=1e-12
        end
        @test_throws DomainError tail(Ell1(GeometricWeight(1.0)), Fourier(3, 1.0), 2)
        # jᵅ overflows the integers
        @test finite(Ell1(GeometricWeight(1.5)), Fourier(100, 1.0), 10) ≈ maximum(float(j)^10 / 1.5^j for j ∈ 1:100) rtol=1e-12
        @test tail(X, Fourier(10000, 1.0), 5) == 10001.0^5 / 2.0^10001
        @test total(Ell1(GeometricWeight(1.02)), Fourier(3, 1.0), 8) ≈ maximum(float(j)^8 / 1.02^j for j ∈ 1:5000) rtol=1e-12
        D²f = differentiate(InfiniteSequence(Sequence(Fourier(3, 1.0), [0, 0, 0.5im, 0, -0.5im, 0, 0]), X; finite_error = 0.5, tail_error = 0.3, total_error = 0.9), 2)
        @test sequence(D²f) == differentiate(Sequence(Fourier(3, 1.0), [0, 0, 0.5im, 0, -0.5im, 0, 0]), 2)
        @test finite_error(D²f) == 1.125 * 0.5 # 3²/2³
        @test tail_error(D²f) == 1.0 * 0.3     # 4²/2⁴

        f = InfiniteSequence(Sequence(Fourier(3, 1.0), [0, 0, 0.5im, 0, -0.5im, 0, 0]), X; finite_error = 0.5, tail_error = 0.3, total_error = 0.9)
        Df = differentiate(f)
        @test sequence(Df) == differentiate(sequence(f))
        @test finite_error(Df) == 0.5 * 0.5
        @test tail_error(Df) == 0.25 * 0.3
        @test total_error(Df) == min(0.5 * 0.5 + 0.25 * 0.3, 0.5 * 0.9)

        b = InfiniteSequence(Sequence(Fourier(1, 1.0), [0.5im, 0.0, -0.5im]), X)
        @test sequence(differentiate(b)) == differentiate(sequence(b))
        @test iszero(total_error(differentiate(b)))

        # tensor tail: max_i tailᵢ ∏_{l≠i} totalₗ
        s² = Taylor(2) ⊗ Taylor(2)
        @test finite(X², s², (1, 1)) == 0.5 * 0.5
        @test tail(X², s², (1, 1)) == 0.375 * 0.5
        @test total(X², s², (1, 1)) == 0.5 * 0.5
        Da² = differentiate(InfiniteSequence(Sequence(s², ones(9)), X²; finite_error = 0.0, tail_error = 1.0, total_error = 1.0), (1, 1))
        @test tail_error(Da²) == 0.375 * 0.5
        @test sequence(Da²) == Sequence(Taylor(1) ⊗ Taylor(1), [1.0, 2.0, 2.0, 4.0])

        @test cross(X, Taylor(2), 1) == cross(X, Fourier(3, 1.0), 1) == cross(X², s², (1, 1)) == 0.0

        @testset "Chebyshev: triangular propagation" begin
            # (Du)ᵢ = Σ 2j uⱼ over j > i, j - i odd: tail columns reach head rows
            for N ∈ (0, 1, 3, 8)
                cols = _calculus_chebyshev_columns(differentiate, Chebyshev(max(0, N-1)), X, Ell1())
                _calculus_test_chebyshev_factors(factors, X, N, cols)
            end

            a = InfiniteSequence(Sequence(Chebyshev(3), [1.0, 0.5, 0.2, 0.05]), X; finite_error = 0.5, tail_error = 0.25, total_error = 0.75)
            _calculus_test_triangular(differentiate(a), factors, X, Chebyshev(3))
            @test banachspace(differentiate(a)) == Ell1()

            @test cross(X, Chebyshev(2), 0) == 0.0
            @test finite(X, Chebyshev(2), 0) == tail(X, Chebyshev(2), 0) == 1.0
            @test_throws DomainError total(Ell1(GeometricWeight(1.0)), Chebyshev(2), 1)

            # order α ≥ 2: the column norm is Tⱼ⁽ᵅ⁾(1)/νʲ
            for α ∈ 2:4, N ∈ (0, 1, 3, 8)
                cols = _calculus_chebyshev_columns(u -> differentiate(u, α), Chebyshev(max(0, N-α)), X, Ell1())
                _calculus_test_chebyshev_factors(factors, X, N, cols, α)
            end
            @test total(X, Chebyshev(2), 2) == 420/2.0^6 # Tⱼ″(1) = j²(j²-1)/3, sup at j = 6
            @test RadiiPolynomial._cheb_derivative_column(1.0, 3, 5) == 5^2 * (5^2-1) * (5^2-4) / 15
            _calculus_test_triangular(differentiate(a, 2), factors, X, Chebyshev(3), 2)
            @test_throws DomainError total(Ell1(GeometricWeight(1.0)), Chebyshev(2), 2)
            # near ν = 1 the scan returns a bound, not the supremum
            for α ∈ 1:3, N ∈ (2, 50)
                Y = Ell1(GeometricWeight(1.01))
                h = max(0, N-α)
                cols = [RadiiPolynomial._cheb_derivative_column(1.01, α, j, r) for j ∈ N+1:4000, r ∈ (0:h, h+1:4000)]
                @test cross(Y, Chebyshev(N), α) ≥ maximum(view(cols, :, 1))
                @test tail(Y, Chebyshev(N), α) ≥ maximum(view(cols, :, 2))
                @test total(Y, Chebyshev(N), α) ≈ maximum(RadiiPolynomial._cheb_derivative_column(1.01, α, j) for j ∈ α:4000) rtol=1e-12
            end
            @test in_interval(total(X, Chebyshev(2), 3), total(Ell1(GeometricWeight(interval(2.0))), Chebyshev(2), 3))

            # κ_cross = max_i κ_crossⁱ ∏_{l≠i} max(κ_finˡ, κ_crossˡ)
            for N ∈ (2, 4)
                h = first.(_calculus_chebyshev_columns(differentiate, Chebyshev(max(0, N-1)), X, Ell1(); J = 42))
                measured = maximum(h[j₁+1] * h[j₂+1] for j₁ ∈ 0:40, j₂ ∈ 0:40 if j₁ > N || j₂ > N)
                @test cross(X², Chebyshev(N) ⊗ Chebyshev(N), (1, 1)) ≈ measured rtol=1e-12
            end

            # κ_tail = max_i (κ_tailⁱ + κ_crossⁱ) ∏_{l≠i} κ_totalˡ
            let s = Chebyshev(3) ⊗ Chebyshev(3), S = Chebyshev(10) ⊗ Chebyshev(10)
                measured = maximum((j₁, j₂) for j₁ ∈ 0:9, j₂ ∈ 0:9 if j₁ > 3 || j₂ > 3) do j
                    e = zeros(S)
                    e[j] = 1.0
                    img = differentiate(e, (1, 1))
                    (norm(img, Ell1()) - norm(project(img, Chebyshev(2) ⊗ Chebyshev(2)), Ell1())) / norm(e, X²)
                end
                @test measured == 0.75 # at (4, 4): (4²/2⁴)² - (8/2⁴)²
                @test tail(X², s, (1, 1)) == (0.5 + 0.5) * 1.125 # tail and cross at j = 4, total 3²/2³
                @test measured ≤ tail(X², s, (1, 1)) ≤ 2measured
                Da = differentiate(InfiniteSequence(ones(s), X²; finite_error = 0.0, tail_error = 1.0, total_error = 1.0), (1, 1))
                @test tail_error(Da) == 1.125
            end
        end

        # ν > 1 is required
        @test_throws DomainError RadiiPolynomial._geom_kfact_sup(1.0, 1, 3)
        # k!/(k-α)! ν⁻ᵏ peaks at k = 8
        @test RadiiPolynomial._geom_kfact_sup(1.5, 3, 0) == (8*7*6)/1.5^8
    end

end
