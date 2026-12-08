_infseq_errors(a) = (finite_error(a), tail_error(a), total_error(a))

@testset "InfiniteSequence" begin

    𝒯 = Taylor(2)
    a = Sequence(𝒯, [1.0, 2.0, 1.0])

    @testset "construction" begin
        ia = InfiniteSequence(a, Ell1(); finite_error = 0.0, tail_error = 0.1, total_error = 0.1)
        @test sequence(ia) === a
        @test sequence_norm(ia) == 4.0
        @test _infseq_errors(ia) == (0.0, 0.1, 0.1)

        @test _infseq_errors(InfiniteSequence(a, Ell1())) == (0.0, 0.0, 0.0)
        @test _infseq_errors(InfiniteSequence(a, Ell1(); tail_error = 0.2)) == (0.0, 0.2, 0.2)
        @test _infseq_errors(InfiniteSequence(a, Ell1(); finite_error = 0.3)) == (0.3, 0.0, 0.3)
        @test _infseq_errors(InfiniteSequence(a, Ell1(); total_error = 0.5)) == (0.5, 0.5, 0.5)

        # total = min(finite + tail, total), capping each part
        @test _infseq_errors(InfiniteSequence(a, Ell1(); finite_error = 0.1, tail_error = 0.2, total_error = 0.0)) == (0.0, 0.0, 0.0)
        @test _infseq_errors(InfiniteSequence(a, Ell1(); finite_error = 0.1, tail_error = 0.2, total_error = 0.15)) == (0.1, 0.15, 0.15)
        @test _infseq_errors(InfiniteSequence(a, Ell1(); finite_error = 0.3, tail_error = 0.2, total_error = 0.15)) == (0.15, 0.15, 0.15)
        @test _infseq_errors(InfiniteSequence(a, Ell1(); finite_error = 0.1, tail_error = 0.2, total_error = 0.5)) == (0.1, 0.2, 0.1 + 0.2)

        @test sequence(a) === a
        @test _infseq_errors(a) == (0.0, 0.0, 0.0)

        @test_throws ArgumentError InfiniteSequence(a, Ell1(); finite_error = 0.0, tail_error = -0.1, total_error = 0.0)

        @test_throws ArgumentError InfiniteSequence(a, NormedCartesianSpace(Ell1(), Ell1()); finite_error = 0.0, tail_error = 0.0, total_error = 0.0)

        # one weight per factor
        d = Sequence(Taylor(1) ⊗ Fourier(1, 1.0), zeros(6))
        @test_throws ArgumentError InfiniteSequence(d, Ell1((GeometricWeight(1.0),)); finite_error = 0.0, tail_error = 0.0, total_error = 0.0)
        se = Chebyshev(2) ⊗ evensym(Fourier(3, 1.0))
        @test InfiniteSequence(Sequence(se, collect(1.0:dimension(se))), Ell1((GeometricWeight(1.1), IdentityWeight())); total_error = 0.1) isa InfiniteSequence
        # BesselWeight: Fourier factors only
        @test_throws ArgumentError InfiniteSequence(d, Ell1(BesselWeight(1.0)); finite_error = 0.0, tail_error = 0.0, total_error = 0.0)
        @test InfiniteSequence(Sequence(Fourier(1, 1.0) ⊗ Fourier(1, 1.0), zeros(9)), Ell1(BesselWeight(1.0)); finite_error = 0.0, tail_error = 0.0, total_error = 0.0) isa InfiniteSequence

        @testset "only ℓ¹ norms are accepted, ℓ² and ℓ^∞ not being Banach algebras" begin
            for X ∈ (Ell2, EllInf)
                @test_throws ArgumentError InfiniteSequence(a, X(); finite_error = 0.0, tail_error = 0.0, total_error = 0.0)
            end
        end
    end

    @testset "==" begin
        ia = InfiniteSequence(a, Ell1(); finite_error = 0.0, tail_error = 0.0, total_error = 0.0)
        @test ia == InfiniteSequence(a, Ell1(); finite_error = 0.0, tail_error = 0.0, total_error = 0.0)

        # equal only without error
        ic = InfiniteSequence(a, Ell1(); finite_error = 0.0, tail_error = 0.1, total_error = 0.1)
        @test !(ic == ic)
        @test !(ia == ic)
    end

    @testset "zero, one, copy" begin
        ia = InfiniteSequence(a, Ell1(); finite_error = 0.0, tail_error = 0.1, total_error = 0.1)
        z = zero(ia)
        @test sequence(z) == zeros(𝒯)
        @test _infseq_errors(z) == (0.0, 0.0, 0.0)
        @test banachspace(z) == banachspace(ia)

        o = one(ia)
        @test sequence(o) == Sequence(𝒯, [1.0, 0.0, 0.0])
        @test _infseq_errors(o) == (0.0, 0.0, 0.0)

        ib = copy(ia)
        @test sequence(ib) == a
        @test coefficients(ib) !== coefficients(ia)
        @test _infseq_errors(ib) == _infseq_errors(ia)
    end

    @testset "conj!" begin
        z = Sequence(𝒯, [1 + 1im, 2 - 1im, 1 + 0im])
        iz = InfiniteSequence(z, Ell1(); finite_error = 0.0, tail_error = 0.1, total_error = 0.1)
        ic = conj!(iz)
        @test sequence(ic) == Sequence(𝒯, [1 - 1im, 2 + 1im, 1 - 0im])
        @test _infseq_errors(ic) == (0.0, 0.1, 0.1)
    end

    @testset "interval" begin
        ia = InfiniteSequence(a, Ell1(GeometricWeight(2.0)); finite_error = 0.1, tail_error = 0.2, total_error = 0.25)
        iia = interval(ia)
        @test eltype(iia) == Interval{Float64}
        @test all(isequal_interval.(coefficients(iia), interval.([1.0, 2.0, 1.0])))
        @test all(isequal_interval.(_infseq_errors(iia), interval.((0.1, 0.2, 0.25))))
        @test banachspace(iia) == Ell1(GeometricWeight(interval(2.0)))
        @test in_interval(sequence_norm(ia), sequence_norm(iia))
        @test isguaranteed(sequence_norm(iia)) && isguaranteed(finite_error(iia))

        ib = interval(BigFloat, ia)
        @test eltype(ib) == Interval{BigFloat}
        @test in_interval(0.1, finite_error(ib))
        @test in_interval(sequence_norm(ia), sequence_norm(ib))

        ic = interval(InfiniteSequence(Fourier(1, 1.0), [0.5, 0.0, 0.5], Ell1(); finite_error = 0.0, tail_error = 0.1, total_error = 0.1))
        @test space(ic) == Fourier(1, interval(1.0))

        @test isequal_interval(sequence_norm(interval(iia)), sequence_norm(iia))
    end

    @testset "permutedims" begin
        s = Taylor(1) ⊗ Fourier(1, 1.0)
        d = Sequence(s, collect(1.0:6.0))
        id_ = InfiniteSequence(d, Ell1((GeometricWeight(2.0), GeometricWeight(3.0))); finite_error = 0.0, tail_error = 0.05, total_error = 0.05)
        idp = permutedims(id_, [2, 1])
        @test space(idp) == Fourier(1, 1.0) ⊗ Taylor(1)
        @test sequence(idp) == permutedims(d, [2, 1])
        @test banachspace(idp) == Ell1((GeometricWeight(3.0), GeometricWeight(2.0)))
        @test sequence_norm(idp) == sequence_norm(id_) == norm(sequence(idp), banachspace(idp))
        @test _infseq_errors(idp) == (0.0, 0.05, 0.05)
    end

    @testset "norm" begin
        # ‖a‖ + total error
        ia = InfiniteSequence(a, Ell1(); finite_error = 0.0, tail_error = 0.1, total_error = 0.1)
        @test norm(a, Ell1()) == 4.0
        @test norm(ia) == norm(ia, banachspace(ia)) == 4.1
        @test norm(ia, Ell1(GeometricWeight(1.0))) == 4.1

        @test norm(a, Ell2()) == sqrt(6.0)
        @test norm(a, EllInf()) == 2.0

        # no known embedding into X
        for X ∈ (Ell1(GeometricWeight(2.0)), EllInf(), Ell2())
            @test_throws DomainError norm(ia, X)
        end
    end

    @testset "getindex, view, iterate" begin
        X = Ell1(GeometricWeight(interval(2.0)))
        c = Sequence(𝒯, interval.([1.0, 2.0, 3.0]))
        ia = InfiniteSequence(c, X; finite_error = interval(0.5), tail_error = interval(0.1), total_error = interval(0.6))

        # finite error over the weight: 0.5 / 2ᵏ
        enclosures = [interval(0.5, 1.5), interval(1.75, 2.25), interval(2.875, 3.125)]
        @test all(isequal_interval.([ia[k] for k ∈ 0:2], enclosures))
        @test all(isequal_interval.(ia[0:1], enclosures[1:2]))
        @test all(isequal_interval.(ia[:], enclosures))
        @test all(isequal_interval.(coefficients(project(ia, 𝒯)), enclosures))
        @test isequal_interval(ia[end], enclosures[3])
        @test isguaranteed(ia[1])
        @test isequal_interval(sequence(ia)[1], interval(2.0))
        @test_throws BoundsError ia[3]
        @test_throws ArgumentError view(ia, 1)

        ib = InfiniteSequence(c, X; tail_error = interval(0.1))
        @test ib[1] === c[1]
        @test all(ib[:] .=== coefficients(c))

        # the sup of the error is used
        ic = InfiniteSequence(c, X; finite_error = interval(0.0, 0.5))
        @test isequal_interval(project(ic, 𝒯)[1], interval(1.75, 2.25))
        @test isequal_interval(ic[1], interval(1.75, 2.25))

        # floats cannot enclose an error
        i_f = InfiniteSequence(a, Ell1(); finite_error = 0.5, tail_error = 0.1, total_error = 0.6)
        @test i_f[1] == 2.0

        s = 𝒯 ⊗ Fourier(1, 1.0)
        it = InfiniteSequence(Sequence(s, interval.(collect(1.0:dimension(s)))),
            Ell1((GeometricWeight(interval(2.0)), IdentityWeight())); finite_error = interval(0.5))
        @test isequal_interval(it[(1,-1)], interval(1.75, 2.25))
        @test all(isequal_interval.(it[(0:2,0)], project(it, s)[(0:2,0)]))
        s = evensym(Fourier(2, 1.0))
        ie = InfiniteSequence(Sequence(s, interval.([1.0, 2.0, 3.0])), X; finite_error = interval(0.5))
        @test isequal_interval(ie[1], interval(1.875, 2.125)) # orbit {-1, 1}: weight 2 + 2
        @test all(isequal_interval.(ie[:], coefficients(project(ie, s))))
    end

    @testset "recenter" begin
        b = InfiniteSequence(Sequence(Taylor(2), [1.0, 2.0, 0.5]), Ell1(); finite_error = 0.125, tail_error = 0.25)

        @test sequence(recenter(b, Taylor(2))) == sequence(b)
        @test _infseq_errors(recenter(b, Taylor(2))) == _infseq_errors(b)

        # dropped coefficients and finite error join the tail
        c = recenter(b, Taylor(1))
        @test sequence(c) == Sequence(Taylor(1), [1.0, 2.0])
        @test _infseq_errors(c) == (0.125, 0.125 + 0.25 + 0.5, 0.375 + 0.5)

        # the tail error may sit on the new indices
        c = recenter(b, Taylor(4))
        @test sequence(c) == Sequence(Taylor(4), [1.0, 2.0, 0.5, 0.0, 0.0])
        @test _infseq_errors(c) == (0.375, 0.25, 0.375)

        # the width of kept coefficients is not an error
        bi = InfiniteSequence(Sequence(Taylor(2), [interval(1.0, 1.5), interval(2.0, 2.5), interval(0.5, 0.75)]), Ell1(); total_error = interval(0.125))
        c = recenter(bi, Taylor(1))
        @test all(isequal_interval.(coefficients(c), [interval(1.0, 1.5), interval(2.0, 2.5)]))
        @test all(isequal_interval.(_infseq_errors(c), (interval(0.125), interval(0.125) + interval(0.5, 0.75), interval(0.125) + interval(0.5, 0.75))))

        s = Taylor(2) ⊗ Fourier(1, 1.0)
        bt = InfiniteSequence(Sequence(s, collect(1.0:9.0)), Ell1(); finite_error = 0.125, tail_error = 0.25)
        c = recenter(bt, Taylor(1) ⊗ Fourier(2, 1.0))
        @test sequence(c) == project(sequence(bt), Taylor(1) ⊗ Fourier(2, 1.0))
        @test _infseq_errors(c) == (0.375, 0.375 + 18.0, 0.375 + 18.0)

        # the non-symmetric part (norm 2) joins the finite error
        ℱ = Fourier(1, 1.0)
        bf = InfiniteSequence(Sequence(ℱ, [3.0, 1.0, 5.0]), Ell1(); finite_error = 0.125, tail_error = 0.25)
        c = recenter(bf, evensym(ℱ))
        @test sequence(c) == Sequence(evensym(ℱ), [1.0, 4.0])
        @test _infseq_errors(c) == (0.125 + 2.0, 0.25, 0.375 + 2.0)
        d = recenter(c, ℱ)
        @test sequence(d) == Sequence(ℱ, [4.0, 1.0, 4.0])
        @test _infseq_errors(d) == _infseq_errors(c)
        ei = InfiniteSequence(Sequence(evensym(ℱ), [interval(1.0, 1.5), interval(4.0, 4.5)]), Ell1(); finite_error = interval(0.125), tail_error = interval(0.25))
        @test all(isequal_interval.(_infseq_errors(recenter(ei, ℱ)), _infseq_errors(ei)))
        @test all(isequal_interval.(coefficients(recenter(ei, ℱ)), [interval(4.0, 4.5), interval(1.0, 1.5), interval(4.0, 4.5)]))
        c = recenter(bf, evensym(Fourier(0, 1.0)))
        @test sequence(c) == Sequence(evensym(Fourier(0, 1.0)), [1.0])
        @test _infseq_errors(c) == (0.125, 0.375 + 8.0, 0.375 + 8.0)

        # x in the ball of bf stays in the ball of the output
        x = Sequence(Fourier(2, 1.0), [0.01, 3.05, 1.0, 4.95, -0.02])
        @test norm(x - sequence(bf), Ell1()) ≤ total_error(bf)
        for s_dest ∈ (evensym(ℱ), oddsym(ℱ), Fourier(0, 1.0), Fourier(3, 1.0), evensym(Fourier(3, 1.0)))
            c = recenter(bf, s_dest)
            Π = Projection(desymmetrize(s_dest))
            e = x - project(sequence(c), desymmetrize(s_dest) ∪ space(x))
            @test norm(e, Ell1()) ≤ total_error(c)
            @test norm(Π * e, Ell1()) ≤ finite_error(c)
            @test norm(e - project(Π * e, space(e)), Ell1()) ≤ tail_error(c)
        end

        @test recenter(a, Taylor(1)) == project(a, Taylor(1))
        @test_throws ArgumentError recenter(b, Fourier(1, 1.0))
    end
end
