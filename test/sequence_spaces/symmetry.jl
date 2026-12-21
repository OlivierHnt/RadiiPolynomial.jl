@testset "Symmetry" begin

    @testset "LatticeAut" begin
        A1 = LatticeAut([1;;])
        B1 = LatticeAut([-1;;])
        @test A1(5) == 5
        @test B1(5) == -5

        # (k₁, k₂) ↦ (-k₂, k₁)
        R = LatticeAut([0 -1 ; 1 0])
        @test R((1, 0)) == (0, 1)
        @test R((0, 1)) == (-1, 0)
        @test R * R == LatticeAut([-1 0 ; 0 -1])
        @test (R * R)((1, 0)) == (-1, 0)

        @test A1 == LatticeAut([1;;])
        @test A1 != B1
        @test hash(A1) == hash(LatticeAut([1;;]))

        P3 = LatticeAut([0 1 0 ; 1 0 0 ; 0 0 1])
        P4 = LatticeAut([0 1 0 0 ; 1 0 0 0 ; 0 0 0 1 ; 0 0 1 0])
        @test isconcretetype(typeof(R))
        @test isconcretetype(fieldtype(typeof(R), :matrix))
        @test @inferred(R((2, 3))) == (-3, 2)
        @test @inferred(P3((1, 2, 3))) == (2, 1, 3)
        @test @inferred(P4((1, 2, 3, 4))) == (2, 1, 4, 3)
    end

    @testset "Cocycle" begin
        # angle and phase in units of π, reduced mod 2
        @test Cocycle(5//2, Rational{Int}[0//1]).angle == 1//2
        @test Cocycle(0//1, Rational{Int}[3//1]).phase == [1//1]
        @test Cocycle(0//1, Rational{Int}[5//2]).phase == [1//2]
        @test_throws MethodError Cocycle(0//1, [0.5]) # the phase must be rational
        @test_throws MethodError Cocycle(1, Rational{Int}[0//1]) # the amplitude is given by its rational angle

        # factor at k: cispi(angle + phase ⋅ k)
        v = Cocycle(1//2, Rational{Int}[1//2])
        @test RadiiPolynomial._angle(v, 0) == 1//2
        @test RadiiPolynomial._angle(v, 1) == 1//1
        @test RadiiPolynomial._angle(v, 3) == 0//1

        # interval factor: exact at quarter turns
        w = RadiiPolynomial._cispi(Interval{Float64}, 1//1)
        @test isequal_interval(real(w), interval(-1.0)) && isequal_interval(imag(w), interval(0.0))
        @test isguaranteed(real(w)) && isguaranteed(imag(w))

        a = Cocycle(1//2, Rational{Int}[1//2])
        b = Cocycle(3//2, Rational{Int}[1//2])

        # composing needs the index action of a `GroupElement`
        @test_throws MethodError a * b

        @test a == Cocycle(1//2, Rational{Int}[1//2])
        @test a != b
        @test hash(a) == hash(Cocycle(1//2, Rational{Int}[1//2]))
    end

    @testset "GroupElement" begin
        g1 = GroupElement(LatticeAut([-1;;]), Cocycle(0//1, Rational{Int}[0//1]))
        g2 = GroupElement(LatticeAut([-1;;]), Cocycle(1//1, Rational{Int}[0//1]))

        @test g1 ∘ g1 == GroupElement(LatticeAut([1;;]), Cocycle(0//1, Rational{Int}[0//1]))

        @test g1 == g1
        @test g1 != g2
        @test hash(g1) == hash(GroupElement(LatticeAut([-1;;]), Cocycle(0//1, Rational{Int}[0//1])))

        @testset "∘ reproduces the induced action on coefficients" begin
            # (g·a)_k = α_g(k) a_{β_g(k)}, α_g(k) = e^{iπ(θ_g + ⟨φ_g,k⟩)}
            s = Fourier(2, 1.0) ⊗ Fourier(2, 1.0)
            act(β, θ, φ, a) = Sequence(s, [cispi(θ + φ[1] * k[1] + φ[2] * k[2]) * a[(β[1,1] * k[1] + β[1,2] * k[2], β[2,1] * k[1] + β[2,2] * k[2])] for k ∈ indices(s)])
            act(g, a) = act(g.lattice_aut.matrix, g.cocycle.angle, g.cocycle.phase, a)

            β_g, θ_g, φ_g = [0  1 ; 1 0], 1//2, Rational{Int}[1//2, 0//1]
            β_h, θ_h, φ_h = [0 -1 ; 1 0], 1//3, Rational{Int}[0//1, 1//2]
            g = GroupElement(LatticeAut(β_g), Cocycle(θ_g, φ_g))
            h = GroupElement(LatticeAut(β_h), Cocycle(θ_h, φ_h))

            # a has no symmetry
            a = Sequence(s, ComplexF64[(1 + 0.4im) / (1 + sum(abs, k))^2 + 0.1 * k[1] - 0.05im * k[2] for k ∈ indices(s)])
            @test coefficients(act(g ∘ h, a)) ≈ coefficients(act(β_h, θ_h, φ_h, act(β_g, θ_g, φ_g, a)))
        end
    end

    @testset "Group" begin
        g = GroupElement(LatticeAut([-1;;]), Cocycle(0//1, Rational{Int}[0//1]))
        G = Group(g)
        @test length(elements(G)) == 2
        @test GroupElement(LatticeAut([1;;]), Cocycle(0//1, Rational{Int}[0//1])) ∈ elements(G)

        @test_throws ArgumentError Group(GroupElement(LatticeAut([1 1 ; 1 1]), Cocycle(0//1, Rational{Int}[0//1, 0//1])))
        @test_throws ArgumentError Group(g, GroupElement(LatticeAut([2;;]), Cocycle(0//1, Rational{Int}[0//1])))

        # closure: {I, R, R², R³}
        R = GroupElement(LatticeAut([0 -1 ; 1 0]), Cocycle(0//1, Rational{Int}[0//1, 0//1]))
        CG = Group(R)
        @test length(elements(CG)) == 4
        @test Set(h.lattice_aut((1, 0)) for h ∈ elements(CG)) == Set([(1, 0), (0, 1), (-1, 0), (0, -1)])
        @test isconcretetype(eltype(elements(CG)))
        @test isconcretetype(fieldtype(eltype(elements(CG)), :lattice_aut))

        g2 = GroupElement(LatticeAut([-1;;]), Cocycle(1//1, Rational{Int}[0//1]))
        G2 = Group(g2)
        @test G == Group(g)
        @test hash(G) == hash(Group(g))
        @test issubset(G, G)
        @test !issubset(G, G2) # the amplitudes differ

        Gu = union(G, G2)
        @test length(elements(Gu)) == 4 # closure adds g ∘ g2 = (k ↦ k, amplitude -1)

        Gi = intersect(G, G2)
        @test length(elements(Gi)) == 1
        @test Gi == Group(GroupElement(LatticeAut([1;;]), Cocycle(0//1, Rational{Int}[0//1])))

        @test intersect(G, G) === G
        @test union(G, G) === G
        G′ = Group(g) # equal value, distinct object
        @test intersect(G, G′) === G
        @test union(G, G′) === G

        # indices of different length
        h2 = GroupElement(LatticeAut([1 0 ; 0 1]), Cocycle(0//1, Rational{Int}[0//1, 0//1]))
        @test_throws MethodError Group(g, h2)
    end

    @testset "symmetry / desymmetrize on non-symmetric spaces" begin
        for s ∈ (Taylor(2), Fourier(2, 1.0), Chebyshev(2), Taylor(1) ⊗ Fourier(1, 1.0))
            @test length(elements(symmetry(s))) == 1
            @test desymmetrize(s) == s
        end

        @test desymmetrize(ScalarSpace()) == ScalarSpace()
        @test desymmetrize(CartesianPower(evensym(Fourier(2, 1.0)), 3)) == CartesianPower(Fourier(2, 1.0), 3)
        @test desymmetrize(evensym(Fourier(2, 1.0)) × Taylor(1)) == Fourier(2, 1.0) × Taylor(1)
    end

    @testset "evensym / oddsym: Taylor and Chebyshev" begin
        # aₖ ↦ ±(-1)ᵏ aₖ, index untouched
        for s ∈ (Taylor(4), Chebyshev(4))
            @test indices(evensym(s)) == 0:2:4
            @test dimension(evensym(s)) == 3
            @test indices(oddsym(s)) == 1:2:3
            @test dimension(oddsym(s)) == 2
            a = Sequence(evensym(s), [1.0, 2.0, 3.0])
            @test coefficients(project(a, s)) == [1.0, 0.0, 2.0, 0.0, 3.0]
            b = Sequence(oddsym(s), [7.0, 9.0])
            @test coefficients(project(b, s)) == [0.0, 7.0, 0.0, 9.0, 0.0]
        end

        @test_throws MethodError evensym(Taylor(2) ⊗ Fourier(1, 1.0))
        @test_throws MethodError oddsym(Taylor(2) ⊗ Fourier(1, 1.0))
        @test_throws MethodError evensym(Fourier(1, 1.0) ⊗ Fourier(1, 1.0))
        @test_throws MethodError d4sym(Chebyshev(2))
    end

    @testset "evensym / oddsym: Fourier" begin
        # aₖ ↦ a₋ₖ (evensym), aₖ ↦ -a₋ₖ (oddsym)
        @test indices(evensym(Fourier(2, 1.0))) == 0:2
        @test dimension(evensym(Fourier(2, 1.0))) == 3
        @test indices(oddsym(Fourier(2, 1.0))) == 1:2  # -a₀ = a₀ forces a₀ = 0
        @test dimension(oddsym(Fourier(2, 1.0))) == 2

        a = Sequence(evensym(Fourier(2, 1.0)), [1.0, 2.0, 3.0])
        @test coefficients(project(a, desymmetrize(space(a)))) == [3.0, 2.0, 1.0, 2.0, 3.0]

        b = Sequence(oddsym(Fourier(2, 1.0)), [10.0, 20.0])
        @test coefficients(project(b, desymmetrize(space(b)))) == [-20.0, -10.0, 0.0, 10.0, 20.0]

        c = Sequence(evensym(Fourier(2, 1.0)), ComplexF64[1.0 + 0im, 2.0 + 1im, 3.0 - 2im])
        @test coefficients(project(c, desymmetrize(space(c)))) ==
            ComplexF64[3.0 - 2.0im, 2.0 + 1.0im, 1.0 + 0.0im, 2.0 + 1.0im, 3.0 - 2.0im]

        si = interval(evensym(Fourier(2, 1.0)))
        ai = Sequence(si, interval.([1.0, 2.0, 3.0]))
        @test all(in_interval.(coefficients(project(a, desymmetrize(space(a)))), coefficients(project(ai, desymmetrize(si)))))

        @test_throws BoundsError b[0]
    end

    @testset "d4sym: TensorSpace{Fourier,Fourier}" begin
        s = d4sym(Fourier(1, 1.0) ⊗ Fourier(1, 1.0))
        G = symmetry(s)
        @test length(elements(G)) == 8 # dihedral group of the square

        # orbits: centre, 4 edge midpoints, 4 corners
        @test indices(s) == [(0, 0), (1, 0), (1, 1)]
        @test dimension(s) == 3

        a = Sequence(s, [1.0, 2.0, 3.0])
        full = project(a, desymmetrize(s))
        @test all(full[k] == 1.0 + sum(abs, k) for k ∈ indices(desymmetrize(s)))

        @test_throws MethodError d4sym(Fourier(1, 1.0))
        @test_throws MethodError d4sym(Taylor(1) ⊗ Taylor(1))
        @test_throws MethodError d4sym(Taylor(1) ⊗ Fourier(1, 1.0))

        @test_throws ArgumentError d4sym(Fourier(1, 1.0) ⊗ Fourier(2, 1.0)) # (0, 2) ↦ (-2, 0)
        @test_throws ArgumentError d4sym(Fourier(2, 1.0) ⊗ Fourier(1, 1.0)) # (2, 0) ↦ (0, 2)
    end

    @testset "SymmetricSpace construction / equality / subset / intersect / union" begin
        s = Fourier(4, 1.0)

        @test SymmetricSpace(s) == SymmetricSpace(s, symmetry(s))
        @test indices(SymmetricSpace(s)) == indices(s)

        seven = evensym(s)
        @test oforder(seven, 6) == evensym(Fourier(6, 1.0))
        sodd = oddsym(s)
        @test SymmetricSpace(seven) === seven
        @test issubset(seven, SymmetricSpace(s))

        # even ∪ odd: no constraint left
        u = union(seven, sodd)
        @test indices(u) == -4:4
        @test dimension(u) == 9

        # even ∩ odd: aₖ = a₋ₖ = -a₋ₖ = 0
        i = intersect(seven, sodd)
        @test dimension(i) == 0

        @test intersect(seven, Fourier(2, 1.0)) == intersect(Fourier(2, 1.0), seven) == evensym(Fourier(2, 1.0))
        @test union(evensym(Fourier(2, 1.0)), s) == union(s, evensym(Fourier(2, 1.0))) == s

        # closure adds (k ↦ k, amplitude -1), forcing aₖ = 0
        merged = SymmetricSpace(seven, symmetry(sodd))
        @test merged isa SymmetricSpace
        @test length(elements(symmetry(merged))) == 4
        @test dimension(merged) == 0
        @test merged == i

        @test_throws MethodError SymmetricSpace(ScalarSpace(), symmetry(Fourier(1, 1.0)))

        # the indices must be invariant under the group
        swap = Group(GroupElement(LatticeAut([0 1 ; 1 0]), Cocycle(0//1, Rational{Int}[0//1, 0//1])))
        @test SymmetricSpace(Taylor(2) ⊗ Taylor(2), swap) isa SymmetricSpace
        @test_throws ArgumentError SymmetricSpace(Taylor(1) ⊗ Taylor(2), swap) # (0, 2) ↦ (2, 0)
        Gd = symmetry(d4sym(Fourier(1, 1.0) ⊗ Fourier(1, 1.0)))
        @test_throws ArgumentError SymmetricSpace(Taylor(1) ⊗ Taylor(1), Gd) # (0, 1) ↦ (-1, 0)
        # the order (2, 1) box is not invariant under D₄
        t = d4sym(Fourier(2, 1.0) ⊗ Fourier(2, 1.0))
        @test_throws ArgumentError intersect(t, SymmetricSpace(Fourier(3, 1.0) ⊗ Fourier(1, 1.0)))
    end

    @testset "Chebyshev: the phase is an integer" begin
        g(φ...) = GroupElement(LatticeAut(Matrix{Int}(I, length(φ), length(φ))), Cocycle(0//1, Rational{Int}[φ...]))
        @test_throws ArgumentError SymmetricSpace(Chebyshev(8), Group(g(1//2)))
        @test_throws ArgumentError SymmetricSpace(Fourier(2, 1.0) ⊗ Chebyshev(8), Group(g(0, 1//2)))
        @test indices(SymmetricSpace(Taylor(8), Group(g(1//2)))) == 0:4:8
        @test SymmetricSpace(Fourier(2, 1.0) ⊗ Chebyshev(2), Group(g(1//2, 1))) isa SymmetricSpace
    end

    @testset "orbit cache" begin
        # cache key (indices, symmetry): the frequency does not enter
        s = evensym(Fourier(4, 1.0))
        @test s.rep_pos_cocycle === evensym(Fourier(4, 2.0)).rep_pos_cocycle

        t = d4sym(Fourier(2, 1.0) ⊗ Fourier(2, 1.0))
        t′ = d4sym(Fourier(2, 3.0) ⊗ Fourier(2, 3.0))
        @test t.rep_pos_cocycle === t′.rep_pos_cocycle
        @test indices(t) === indices(t′)

        @test s.rep_pos_cocycle !== oddsym(Fourier(4, 1.0)).rep_pos_cocycle

        # `interval` leaves the group unchanged
        si = interval(s)
        @test si.rep_pos_cocycle === s.rep_pos_cocycle
    end

    @testset "order / frequency / dimension / indices" begin
        s = d4sym(Fourier(3, 2.0) ⊗ Fourier(3, 2.0))
        @test order(s) == (3, 3)
        @test frequency(s) == (2.0, 2.0)
        @test dimension(s) == length(indices(s))
    end

    @testset "tensor product of symmetric spaces" begin
        sE = evensym(Fourier(2, 1.0))
        sO = oddsym(Fourier(2, 1.0))

        tEE = sE ⊗ sE
        @test tEE isa SymmetricSpace
        @test desymmetrize(tEE) == Fourier(2, 1.0) ⊗ Fourier(2, 1.0)
        @test length(elements(symmetry(tEE))) == 4
        @test indices(tEE) == [(k, l) for l ∈ 0:2 for k ∈ 0:2] # column-major
        a = Sequence(tEE, sin.(1:dimension(tEE)))
        A = Projection(desymmetrize(tEE)) * a
        @test A[(1, 2)] == A[(-1, 2)] == A[(1, -2)] == A[(-1, -2)]

        tOO = sO ⊗ sO
        @test indices(tOO) == [(1, 1), (2, 1), (1, 2), (2, 2)]
        b = Sequence(tOO, sin.(1:dimension(tOO)))
        B = Projection(desymmetrize(tOO)) * b
        @test B[(1, 2)] == -B[(-1, 2)]
        @test B[(1, 2)] == B[(-1, -2)]
        @test B[(0, 1)] == 0

        tEF = sE ⊗ Fourier(2, 1.0)
        @test dimension(tEF) == 3 * 5
        c = Sequence(tEF, sin.(1:dimension(tEF)))
        C = Projection(desymmetrize(tEF)) * c
        @test C[(1, 2)] == C[(-1, 2)]
        @test C[(1, -2)] != C[(1, 2)]
        tFE = Fourier(2, 1.0) ⊗ sE
        @test dimension(tFE) == 5 * 3

        t3 = sE ⊗ sE ⊗ Fourier(1, 1.0)
        @test desymmetrize(t3) isa TensorSpace{<:NTuple{3,Fourier}}
        @test dimension(t3) == 3 * 3 * 3

        # group order 8 × 2 = 16
        t4 = d4sym(Fourier(1, 1.0) ⊗ Fourier(1, 1.0)) ⊗ sE
        @test length(elements(symmetry(t4))) == 16
        @test dimension(t4) == 3 * 3

        @test symmetry(interval(sE) ⊗ interval(sE)) == symmetry(sE ⊗ sE)
    end

    @testset "_restrict: inverse of lifting through ⊗ with a NoSymSpace" begin
        sE = evensym(Fourier(2, 1.0))
        sO = oddsym(Fourier(2, 1.0))

        lifted = symmetry(Chebyshev(2) ⊗ sE) # trivial ⊗ G
        @test RadiiPolynomial._restrict(lifted, Val(1)) == symmetry(sE)
        lifted2 = symmetry(Chebyshev(1) ⊗ (sE ⊗ sO)) # trivial ⊗ (G₁ ⊗ G₂)
        @test RadiiPolynomial._restrict(lifted2, Val(1)) == symmetry(sE ⊗ sO)
        lifted3 = symmetry((Chebyshev(1) ⊗ Chebyshev(1)) ⊗ sE)
        @test RadiiPolynomial._restrict(lifted3, Val(2)) == symmetry(sE)

        d4 = symmetry(d4sym(Fourier(1, 1.0) ⊗ Fourier(1, 1.0))) # swaps the two factors
        @test_throws ArgumentError RadiiPolynomial._restrict(d4, Val(1))
    end

    @testset "_reps_indices" begin
        @test RadiiPolynomial._reps_indices(Int[]) === 1:1:0
        @test RadiiPolynomial._reps_indices([5]) === 5:1:5
        @test RadiiPolynomial._reps_indices([1, 2, 3]) === 1:1:3
        @test RadiiPolynomial._reps_indices([2, 4, 6]) === 2:2:6
        # not an arithmetic progression
        @test_throws ArgumentError RadiiPolynomial._reps_indices([0, 1, 3])
        @test RadiiPolynomial._reps_indices([(0, 0), (1, 0)]) == [(0, 0), (1, 0)]
    end

    @testset "canonical construction types" begin
        GE = symmetry(evensym(Fourier(4, 1.0)))
        sE = SymmetricSpace(Fourier(4, 1.0), GE)
        @test indices(sE) isa StepRange{Int,Int}
        @test sE == evensym(Fourier(4, 1.0))

        Gd = symmetry(d4sym(Fourier(1, 1.0) ⊗ Fourier(1, 1.0)))
        t = SymmetricSpace(Fourier(1, 1.0) ⊗ Fourier(1, 1.0), Gd)
        @test indices(t) isa Vector{NTuple{2,Int}}
        @test t == d4sym(Fourier(1, 1.0) ⊗ Fourier(1, 1.0))
    end

    @testset "_orbit_length / _stabilizer_length" begin
        # |Orb(k)| = |G| / |Stab(k)|
        G = symmetry(evensym(Fourier(2, 1.0)))
        @test RadiiPolynomial._stabilizer_length(G, 1) == 1
        @test RadiiPolynomial._orbit_length(G, 1) == 2 # {1, -1}
        @test RadiiPolynomial._stabilizer_length(G, 0) == 2
        @test RadiiPolynomial._orbit_length(G, 0) == 1 # {0}

        Gd = symmetry(d4sym(Fourier(2, 1.0) ⊗ Fourier(2, 1.0)))
        @test RadiiPolynomial._orbit_length(Gd, (1, 0)) == 4 # {(1, 0), (0, 1), (-1, 0), (0, -1)}
        @test RadiiPolynomial._orbit_length(Gd, (1, 1)) == 4 # the diagonal reflection fixes (1, 1)
        @test RadiiPolynomial._orbit_length(Gd, (2, 1)) == 8 # trivial stabilizer
        @test RadiiPolynomial._orbit_length(Gd, (0, 0)) == 1
        for k ∈ indices(Fourier(2, 1.0) ⊗ Fourier(2, 1.0))
            @test RadiiPolynomial._orbit_length(Gd, k) == length(Set(g.lattice_aut(k) for g ∈ elements(Gd)))
        end
    end

    @testset "_checkbounds_indices / _findposition / rep_pos_cocycle" begin
        s = d4sym(Fourier(2, 1.0) ⊗ Fourier(2, 1.0))
        @test all(k -> RadiiPolynomial._checkbounds_indices(k, s), indices(s))
        @test !RadiiPolynomial._checkbounds_indices((0, 1), s) # in the orbit of (1, 0), not a representative
        @test !RadiiPolynomial._checkbounds_indices((3, 0), s) # outside the truncation
        @test RadiiPolynomial._findposition((1, 0), s) == 2
        @test RadiiPolynomial._findposition((0, 1), s) === nothing
        @test RadiiPolynomial._findposition((3, 0), s) === nothing
        a = Sequence(s, zeros(dimension(s)))
        @test_throws BoundsError a[(0, 1)]
        @test_throws BoundsError a[(3, 0)]
        @test a[(1, 0)] == 0.0
        # k ↦ (position q of its representative or 0, angle θ): a_k = e^{iπθ} a[q]
        e = evensym(Fourier(2, 1.0)) # indices -2:2, representatives 0:2
        @test first.(e.rep_pos_cocycle) == [3, 2, 1, 2, 3]
        @test all(iszero, last.(e.rep_pos_cocycle))
        o = oddsym(Fourier(2, 1.0)) # representatives 1:2, orbit {0} invalid
        @test first.(o.rep_pos_cocycle) == [2, 1, 0, 1, 2]
        @test last.(o.rep_pos_cocycle)[[1, 2, 4, 5]] == [1, 1, 0, 0] # a₋ₖ = e^{iπ} aₖ
        @test first(RadiiPolynomial._unsafe_rep_pos_cocycle(s, (0, -1))) == 2 # representative (1, 0)
    end

    @testset "_findindex_constant / _iscompatible" begin
        @test RadiiPolynomial._findindex_constant(evensym(Fourier(4, 1.0))) == 0
        @test RadiiPolynomial._findindex_constant(oddsym(Fourier(4, 1.0))) === nothing # 0 is not a valid index

        # only the underlying space matters
        @test RadiiPolynomial._iscompatible(evensym(Fourier(4, 1.0)), Fourier(4, 1.0))
        @test RadiiPolynomial._iscompatible(Fourier(4, 1.0), evensym(Fourier(4, 1.0)))
        @test RadiiPolynomial._iscompatible(evensym(Fourier(4, 1.0)), oddsym(Fourier(4, 1.0)))
    end

    @testset "interval" begin
        s = evensym(Fourier(2, 1.0))
        si = interval(s)
        @test desymmetrize(si) == Fourier(2, interval(1.0))
        @test symmetry(si) === symmetry(s) # the group is exact data
        @test interval(Float64, s) == si
    end

end
