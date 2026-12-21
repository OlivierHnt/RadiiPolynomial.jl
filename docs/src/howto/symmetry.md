```@meta
Draft = false
```

```@setup symmetry
using RadiiPolynomial
```

# Impose a symmetry

Restrict the unknown to the sequences invariant under a group, and store only the coefficients that are free.

## Recipe

The common symmetries have a name: [`evensym`](@ref), [`oddsym`](@ref) and [`d4sym`](@ref).

```@repl symmetry
s = evensym(Fourier(3, 1.0)) # u(-t) = u(t): cosine series
indices(s)
indices(oddsym(Fourier(3, 1.0))) # u(-t) = -u(t): sine series
indices(evensym(Taylor(4)))
indices(d4sym(Fourier(2, 1.0) ⊗ Fourier(2, 1.0))) # symmetries of the square
```

A [`Sequence`](@ref) in a [`SymmetricSpace`](@ref) holds one coefficient per index above, and stands for the full sequence.

```@repl symmetry
a = Sequence(s, [1.0, 0.5, 0.25, 0.125]);
Projection(desymmetrize(s)) * a
X = Ell1(GeometricWeight(2.0));
norm(a, X), norm(Projection(desymmetrize(s)) * a, X)
```

Operations return the symmetry of their result.

```@repl symmetry
b = Sequence(oddsym(Fourier(3, 1.0)), [1.0, 0.5, 0.25]);
space(a * b) == oddsym(Fourier(6, 1.0))
space(b * b) == evensym(Fourier(6, 1.0))
space(differentiate(a)) == oddsym(Fourier(3, 1.0))
space(differentiate(Sequence(evensym(Taylor(4)), [1.0, 0.5, 0.25]))) == oddsym(Taylor(3))
symmetry(space(sin(b))) == symmetry(oddsym(Fourier(3, 1.0)))
symmetry(space(cos(b))) == symmetry(s)
symmetry(space(b / exp(a))) == symmetry(oddsym(Fourier(3, 1.0)))
```

For a function whose parity is not known to the library, only the symmetries valid for any function are kept. The keyword `symmetry` of a [`Nonlinearity`](@ref) gives the group of the result instead:

```@repl symmetry
f = Nonlinearity(z -> z^3, Complex{Interval{Float64}}[], emptyinterval(Float64));
symmetry(space(f(b))) == symmetry(oddsym(Fourier(3, 1.0)))
symmetry(space(f(b; symmetry = symmetry(space(b))))) == symmetry(oddsym(Fourier(3, 1.0)))
```

The same holds for operators: `codomain` gives the symmetry of the image, and an operator between symmetric spaces is stored on the free coefficients only.

```@repl symmetry
codomain(Derivative(1), s) == oddsym(Fourier(3, 1.0))
codomain(Multiplication(b), s) == oddsym(Fourier(6, 1.0))
indices(codomain(Evaluation(0.0, nothing), d4sym(Fourier(2, 1.0) ⊗ Fourier(2, 1.0))))
project(Derivative(1), s, oddsym(Fourier(3, 1.0)), ComplexF64)
```

Any other symmetry is given by the generators of its [`Group`](@ref). A [`GroupElement`](@ref) pairs a [`LatticeAut`](@ref), acting on the indices, with a [`Cocycle`](@ref), acting on the coefficients. Symmetries combine: adding a group to a symmetric space imposes both.

```@repl symmetry
g = GroupElement(LatticeAut([-1;;]), Cocycle(1//1, [0//1])); # a_{-k} = -a_k
SymmetricSpace(Fourier(3, 1.0), Group(g)) == oddsym(Fourier(3, 1.0))
h = GroupElement(LatticeAut([1;;]), Cocycle(0//1, [1//1])); # a_k = (-1)^k a_k: half-period shift
indices(SymmetricSpace(Fourier(4, 1.0), Group(h)))
indices(SymmetricSpace(evensym(Fourier(4, 1.0)), Group(h)))
```

### What can go wrong

- The indices of the space must be invariant under the group, so that no orbit is cut by the truncation; otherwise an `ArgumentError` is thrown. For instance [`d4sym`](@ref) exchanges the two indices and needs the same order in both directions.
- Only the indices returned by `indices` can be accessed: `a[-2]` throws a `BoundsError` for a cosine series.
- An operation drops the symmetries that its result does not have: `exp` of a sine series has no symmetry left.
- A symmetry that holds for a whole expression but not for its parts is lost: on [`d4sym`](@ref), `differentiate(u, (2, 0)) + differentiate(u, (0, 2))` keeps 4 of the 8 elements, while the [`Laplacian`](@ref) keeps all of them.
- A product or a quotient where only one of the two sequences is on a symmetric space returns the full space.
- The matrix of a generator of a [`Group`](@ref) must have determinant ``\pm 1``; otherwise an `ArgumentError` is thrown.
- In a Chebyshev direction the phase ``\varphi`` must be an integer; otherwise an `ArgumentError` is thrown.

## Mathematical design

### The action

A symmetry ``g`` acts on a function ``u`` by a constant factor times a change of variable, ``g \cdot u = e^{i \pi \theta_g} \, u \circ \sigma_g``, with

```math
\begin{aligned}
\sigma_g(x) &= \beta_g^{-T} (x + \pi \varphi_g), && \text{(Fourier, } x \text{ the angles)} \\
\sigma_g(x) &= e^{i \pi \varphi_g} x, && \text{(Taylor)} \\
\sigma_g(x) &= (-1)^{\varphi_g} x. && \text{(Chebyshev, } \varphi_g \in \{0, 1\} \text{)}
\end{aligned}
```

In several variables, ``\sigma_g`` acts direction by direction.

On the sequence ``a`` of the coefficients of ``u``, this is

```math
(g \cdot a)_k \bydef \alpha_g(k) \, a_{\beta_g(k)}, \qquad \alpha_g(k) \bydef e^{i \pi (\theta_g + \langle \varphi_g, k \rangle)},
```

where

- ``\beta_g`` is an integer matrix acting on the indices ([`LatticeAut`](@ref)),
- ``\theta_g \in \mathbb{Q}`` is the angle and ``\varphi_g \in \mathbb{Q}^d`` the phase of the factor ``\alpha_g`` ([`Cocycle`](@ref)), both in units of ``\pi``.

The composition ``g h``, defined by ``(g h) \cdot a = h \cdot (g \cdot a)``, is

```math
\beta_{g h} = \beta_g \beta_h, \qquad \alpha_{g h}(k) = \alpha_g(\beta_h(k)) \, \alpha_h(k), \qquad \text{that is} \quad
\theta_{g h} = \theta_g + \theta_h, \quad \varphi_{g h} = \beta_h^T \varphi_g + \varphi_h .
```

A sequence is symmetric when ``g \cdot a = a`` for all ``g`` in the group ``G``. The named symmetries are

```math
\begin{aligned}
\beta &= -1, & \alpha(k) &= 1, && \text{(even, Fourier)} \\
\beta &= -1, & \alpha(k) &= -1, && \text{(odd, Fourier)} \\
\beta &= 1, & \alpha(k) &= (-1)^k, && \text{(even, Taylor and Chebyshev)} \\
\beta &= 1, & \alpha(k) &= -(-1)^k, && \text{(odd, Taylor and Chebyshev)}
\end{aligned}
```

and [`d4sym`](@ref) is generated by ``\beta = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}`` and ``\beta = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}``, both with ``\alpha = 1``.

### One coefficient per orbit

The orbit of ``k`` is ``\mathrm{Orb}(k) \bydef \{ \beta_g(k) : g \in G \}`` and its stabilizer is ``\mathrm{Stab}(k) \bydef \{ g \in G : \beta_g(k) = k \}``.

- **Representative.** The largest index of each orbit is stored. If ``l = \beta_g(k)`` is the representative of the orbit of ``k``, invariance gives ``a_k = \alpha_g(k) \, a_l``.
- **Forced zeros.** If some ``g \in \mathrm{Stab}(k)`` has ``\alpha_g(k) \ne 1``, then ``a_k = \alpha_g(k) \, a_k`` forces ``a_k = 0`` on the whole orbit. Such an orbit is not stored. This is why the index ``0`` is absent from a sine series, and the odd indices from an even Taylor series.
- **Orbit sums.** Summing over the group, each point of the orbit is reached ``|\mathrm{Stab}(k)|`` times:

```math
|\mathrm{Orb}(k)| = \frac{|G|}{|\mathrm{Stab}(k)|}, \qquad \sum_{l \in \mathrm{Orb}(k)} x_l = \frac{1}{|\mathrm{Stab}(k)|} \sum_{g \in G} x_{\beta_g(k)} .
```

- **Projection.** [`Projection`](@ref) onto a symmetric space is the orbit average ``a \mapsto \frac{1}{|G|} \sum_{g \in G} g \cdot a``, read on the representatives.
- **Operators.** An operator between symmetric spaces is stored as the matrix ``\tilde{A}`` acting on the representatives. With ``a_l = e^{i \pi \theta_l} a_{q}`` for ``l`` in the orbit of the representative ``q``,

```math
\tilde{A}_{p, q} = \sum_{l \in \mathrm{Orb}(q)} A_{p, l} \, e^{i \pi \theta_l} .
```

### Norms

The coefficients of an orbit share their modulus, so the norm of the full sequence is computed on the representatives ``k``:

```math
\begin{aligned}
\|a\| &= \sum_{k} |a_k| \sum_{l \in \mathrm{Orb}(k)} w_l, && (\ell^1) \\
\|a\|^2 &= \sum_{k} |a_k|^2 \sum_{l \in \mathrm{Orb}(k)} w_l, && (\ell^2) \\
\|a\| &= \sup_{k} |a_k| \max_{l \in \mathrm{Orb}(k)} w_l. && (\ell^\infty)
\end{aligned}
```

When the weight is constant on the orbits, the inner sum is ``|\mathrm{Orb}(k)| \, w_k`` and the maximum is ``w_k``.

### Equivariance

A map ``F`` is equivariant when each ``g`` in the group ``G`` of its domain has an element ``g'`` such that

```math
F(g \cdot a) = g' \cdot F(a) .
```

- **Image.** If ``g \cdot a = a``, then ``g' \cdot F(a) = F(a)``: the image of an invariant sequence is invariant under ``G' \bydef \{ g' : g \in G \}``. An element ``g`` without a ``g'`` is dropped.
- **Derivative.** At an invariant ``a``, the derivative satisfies ``DF(a) (g \cdot h) = g' \cdot (DF(a) h)``. A zero of ``F`` restricted to the symmetric space is a zero of ``F``.
- **Composition.** For ``F_2 \circ F_1`` the maps ``g \mapsto g'`` compose. For ``F_1 + F_2`` an element is kept when both give the same ``g'``. For ``F^{-1}`` the map is reversed.

The element ``g'`` of ``g = (\beta, \theta, \varphi)`` is found in one of the following ways.

- **Product.** Since ``(a b) \circ \sigma = (a \circ \sigma)(b \circ \sigma)``, if ``b`` is invariant under ``h = (\beta, \theta_h, \varphi)``, then ``g' = (\beta, \theta + \theta_h, \varphi)`` for ``a \mapsto a * b``.
- **Function.** Since ``f(a) \circ \sigma = f(a \circ \sigma)``, if ``f(e^{i \pi \theta} z) = e^{i \pi \theta'} f(z)``, then ``g' = (\beta, \theta', \varphi)`` for ``a \mapsto f \circ a``.
- **Diagonal operator.** If ``A_{k, l} = \lambda_k \delta_{k, l}`` and ``\lambda_k = e^{i \pi (\theta_0 + \langle \psi, k \rangle)} \lambda_{\beta(k)}`` for all ``k``, then ``g' = (\beta, \theta + \theta_0, \varphi + \psi)``.
- **Change of variable.** If ``A a = a \circ \tau``, then ``g'`` has the angle ``\theta`` and ``\sigma_g \circ \tau = \tau \circ \sigma_{g'}``.
- **Linear operator.** In general, ``g'`` satisfies, for all ``k`` and ``l``,

```math
A_{k, l} \, \alpha_g(l) = \alpha_{g'}(k) \, A_{\beta_{g'}(k), \beta_g(l)} .
```

### Symmetry of the image

Applying the rules of [Equivariance](@ref) to each operation gives the element ``g'`` of ``g = (\beta, \theta, \varphi)``. An element without a ``g'`` is dropped.

**Product.** For ``h = (\beta, \theta_h, \varphi)`` in the group of ``b``,

```math
\begin{aligned}
(\beta, \theta, \varphi) &\mapsto (\beta, \ \theta + \theta_h, \ \varphi), && \text{(product with } b \text{)} \\
(\beta, \theta, \varphi) &\mapsto (\beta, \ \theta - \theta_h, \ \varphi), && \text{(quotient by } b \text{)}
\end{aligned}
```

and the group of the result is generated by the elements obtained.

**Function.**

```math
\begin{aligned}
(\beta, 0, \varphi) &\mapsto (\beta, \ 0, \ \varphi), && \text{(any function } f \text{)} \\
(\beta, 1, \varphi) &\mapsto (\beta, \ 0, \ \varphi), && \text{(} f \text{ even)} \\
(\beta, 1, \varphi) &\mapsto (\beta, \ 1, \ \varphi), && \text{(} f \text{ odd)} \\
(\beta, \theta, \varphi) &\mapsto (\beta, \ m \theta, \ \varphi) \ \text{ if } p \, \theta \in 2 \mathbb{Z}. && \text{(} f(z) = z^m h(z^p) \text{, } m \in \mathbb{Z} \text{)}
\end{aligned}
```

**Diagonal operator.** If ``(\beta k)_j = \pm k_m`` with ``n_m = n_j`` whenever ``n_j \ne 0``, the directions ``j`` and ``m`` having the same basis, then

```math
\begin{aligned}
(\beta, \theta, \varphi) &\mapsto (\beta, \ \theta + \textstyle\sum_j n_j \kappa_j, \ \varphi), && \text{(derivative of order } n \text{)} \\
(\beta, \theta, \varphi) &\mapsto (\beta, \ \theta - \textstyle\sum_j n_j \kappa_j, \ \varphi), && \text{(integral of order } n \text{)}
\end{aligned}
```

where ``\kappa_j = 1`` if ``(\beta k)_j = -k_m`` and ``0`` otherwise in a Fourier direction, and ``\kappa_j = \varphi_j`` in a Taylor or Chebyshev direction. The Laplacian keeps, unchanged, the elements whose ``\beta`` preserves the symbol ``\sum_i \omega_i^2 k_i^2``.

**Change of variable.**

```math
\begin{aligned}
(\beta, \theta, \varphi) &\mapsto (\beta, \ \theta, \ \varphi + 2 (I - \beta^T) r), && \text{(shift by } r \text{ periods, Fourier)} \\
(\beta, \theta, \varphi) &\mapsto (\Gamma \beta \Gamma^{-1}, \ \theta, \ \Gamma^{-1} \varphi), && \text{(scale by } \gamma \text{)}
\end{aligned}
```

where ``\Gamma`` is the diagonal matrix with ``\gamma_i`` in a Fourier direction and ``1`` elsewhere. The scale keeps only the elements with ``\Gamma \beta \Gamma^{-1}`` integer and, in a Taylor direction, those with ``\prod_i \gamma_i^{(\beta k)_i} = \prod_i \gamma_i^{k_i}``.

**Linear operator.**

- An evaluation in every variable keeps the elements of the group with ``\theta = 0``, and gives a number.
- A partial evaluation at ``x_i = c`` keeps the elements whose ``\sigma_g`` maps the slice ``\{ x_i = c \}`` to itself: the result is constant in the evaluated variables. In an odd direction, the space keeps the constant term in that direction.
- An integral with a condition subtracts the integral evaluated at a point. In one variable, an element ``g'`` of the integral is kept if ``\theta' = 0``, or if ``\sigma_g`` fixes the value of the condition, where the integral vanishes. In several variables, it is kept if ``\sigma_g`` maps the slice of the conditions to itself.

**Sum.** If ``a`` is invariant under ``G_1`` and ``b`` under ``G_2``, then ``a + b`` is invariant under ``G_1 \cap G_2``.

For the derivative, the integral, the shift and the scale, `domain` applies the inverse map.

### Design choices

- **Exact group.** For a finite group ``\alpha_g(k)^{|G|} = 1``, so ``\theta_g`` and ``\varphi_g`` are rational. They are stored as `Rational{Int}` modulo ``2``. The factor ``\alpha_g(k)`` is exact when it is ``\pm 1`` or ``\pm i``, and is enclosed otherwise.
- **Closure.** A [`Group`](@ref) is closed under composition when it is built: [`elements`](@ref) returns the whole group, not the generators.
- **No list of orbits.** The orbits are never built in memory: their length and every sum over them are computed from the group, by the identities above.
- **Lookup table.** A [`SymmetricSpace`](@ref) stores, for each index ``k`` of the full space, the position of its representative and the angle ``\theta_k`` such that ``a_k = e^{i \pi \theta_k} a_{\mathrm{rep}(k)}``. The table is computed once per pair of indices and group, and cached.
- **Element type.** Coefficients stay real as long as every ``\theta_g`` and ``\varphi_g`` is an integer, that is every factor is ``\pm 1``. Otherwise an orbit average is complex.
- **Sequences with an error.** An operation on an [`InfiniteSequence`](@ref) returns the same symmetric space as on a [`Sequence`](@ref).
- **Exact parameters.** On a symmetric space, a shift must be a rational number of periods and the scale of a Fourier direction an integer, so that the group stays exact.
- **One rule per operation.** Each operation declares the element ``g'`` of [Equivariance](@ref), or that the element is dropped, and its inverse rule for `domain`. A single routine builds the group of the image from these rules.
- **Known functions.** The rule for a function is applied to `inv` (``m = -1``), to the odd functions `sin`, `sinh`, `tan`, `tanh`, and to the even functions `cos`, `cosh`. For any other function only the elements with ``\theta = 0`` are kept.
- **Fixed points.** A ``\sigma_g`` other than the identity is recognized to fix the point of an evaluation or of a condition only when the point is known exactly: `0` in any basis, or `π` in a Fourier direction of frequency ``1``. Any other value is treated as generic. In a partial evaluation, an element exchanging two evaluated variables is dropped.
- **Several variables.** The tensor product of two symmetric spaces carries the product group, acting blockwise on the indices.
