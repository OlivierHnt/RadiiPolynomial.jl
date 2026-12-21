```@meta
Draft = false
```

```@setup analytic_functions
using RadiiPolynomial
```

# Apply an analytic function

Compute ``f \circ a`` for a sequence ``a``, with a bound on everything that is not computed.

## Recipe

On a [`Sequence`](@ref), the functions `exp`, `cos`, `sin`, `cosh` and `sinh` return an approximation of ``f \circ a``, whose order is chosen automatically.

```@repl analytic_functions
ā = Sequence(Fourier(2, 1.0), interval.([0.0, 0.01, 2.0, 0.01, 0.0])); # 2 + 0.02 cos(t)
space(exp(ā))
```

On an [`InfiniteSequence`](@ref), they return an [`InfiniteSequence`](@ref) whose errors enclose the exact ``f \circ a``. The norm must be [`Ell1`](@ref) with a [`GeometricWeight`](@ref) (or an [`IdentityWeight`](@ref)).

```@repl analytic_functions
X = Ell1(GeometricWeight(interval(1.2)));
a = InfiniteSequence(ā, X);
b = exp(a);
order(b)
finite_error(b), tail_error(b)
total_error(b)
```

An error on the input is propagated:

```@repl analytic_functions
aε = InfiniteSequence(ā, X; total_error = interval(1e-8));
total_error(exp(aε))
```

For a function that is not entire, a [`Nonlinearity`](@ref) states where it fails to be analytic: its poles, and its branch cut as an interval of the real line.

```@repl analytic_functions
f = Nonlinearity(log, Complex{Interval{Float64}}[], interval(-Inf, 0));
total_error(f(a))
g = Nonlinearity(x -> inv(x - interval(5)), [interval(5.0) + interval(0) * im], emptyinterval(Float64));
total_error(g(a))
```

The order of the result is chosen automatically. The keyword `codomain` prescribes its space instead:

```@repl analytic_functions
order(f(a)), order(f(a; codomain = Fourier(20, 1.0)))
```

Functions of several variables work the same way, with one weight per variable.

```@repl analytic_functions
c = Sequence(Taylor(1) ⊗ Fourier(1, 1.0), interval.([0.0, 0.1, 2.0, 0.0, 0.05, 0.0]));
Y = Ell1((GeometricWeight(interval(1.0)), GeometricWeight(interval(1.1))));
total_error(exp(InfiniteSequence(c, Y)))
```

### What can go wrong

An `AnalyticityError` is thrown when the values of ``a`` come too close to a pole or to the branch cut.

- Without input error, ``f`` must be analytic on the image of the domain of the norm, see ``\Omega_\nu`` below. Lower the rate ``\nu``.
- With an input error ``\varepsilon > 0``, ``f`` must moreover be analytic within a distance larger than ``\varepsilon`` of that image: the error must be small against the distance to the singularities. Reduce the error of the input.

```@repl analytic_functions
a₁ = InfiniteSequence(Sequence(Fourier(0, 1.0), [interval(1.0)]), X; total_error = interval(1e-8));
total_error(f(a₁)) # log, at distance 1 from its branch cut
a₂ = InfiniteSequence(Sequence(Fourier(0, 1.0), [interval(1.0)]), X; total_error = interval(0.6));
try f(a₂) catch e; typeof(e) end
```

!!! note
    Division, `inv`, `sqrt`, `cbrt` and `a ^ (1 // q)` do not go through this mechanism: they solve ``b x^p = a`` by a Newton-Kantorovich argument.

## Mathematical design

### Setting

Each series is a Laurent series in a variable ``z``:

```math
\begin{aligned}
a &= \sum_{k \in \mathbb{Z}} a_k z^k, & z &= e^{i \omega t}, && \text{(Fourier)} \\
a &= \sum_{k \in \mathbb{Z}} a_{|k|} z^k, & x &= \tfrac{z + z^{-1}}{2}, && \text{(Chebyshev)} \\
a &= \sum_{k \ge 0} a_k z^k, & x &= z. && \text{(Taylor)}
\end{aligned}
```

In the three cases ``\|a\|_\nu = \sum_k |a_k| \nu^{|k|}`` and ``|a(z)| \le \|a\|_\nu`` for all ``z \in \Omega_\nu``, where

```math
\begin{aligned}
\Omega_\nu &\bydef \{ \nu^{-1} \le |z| \le \nu \}, && \text{(Fourier, Chebyshev)} \\
\Omega_\nu &\bydef \{ |z| \le \nu \}. && \text{(Taylor)}
\end{aligned}
```

- The input is ``a = \bar{a} + h`` with ``\bar{a}`` finite and ``\|h\|_\nu \le \varepsilon``, where ``\varepsilon`` is the `total_error` of the input. Its `finite_error` and `tail_error` are not used: ``f`` mixes the modes, so an error on any coefficient of ``a`` reaches every coefficient of ``f \circ a``.
- The library evaluates ``g \bydef f \circ \bar{a}`` on a grid of ``m`` points, and keeps the coefficients ``c = (\tilde{g}_k)_{|k| \le N}`` of the discrete Fourier transform ``\tilde{g}`` of these values.

### The three estimates

Let ``M_r(g)`` be the mean of ``|g|`` over the circle of radius ``r``, and

```math
\begin{aligned}
C_\mu(g) &\bydef \max\bigl(M_\mu(g), M_{1/\mu}(g)\bigr), && \text{(Fourier)} \\
C_\mu(g) &\bydef M_\mu(g). && \text{(Chebyshev, Taylor)}
\end{aligned}
```

**Cauchy estimate.** If ``g`` is analytic near ``\Omega_\mu``, then ``|g_k| \le C_\mu(g) \, \mu^{-|k|}`` for all ``k``. In several variables, ``\mu`` has one entry per direction and ``|g_k| \le C_\mu(g) \prod_i \mu_i^{-|k_i|}``.

**Aliasing.** The grid of ``m`` points folds the index ``k + l m`` onto ``k``: ``\tilde{g}_k = \sum_{l \in \mathbb{Z}} g_{k + l m}``. With the Cauchy estimate, for ``|k| < m``, the alias satisfies ``|g_k - \tilde{g}_k| \le A_k \bydef C_\mu(g) \, \alpha_{k, \mu, m}``, where

```math
\begin{aligned}
\alpha_{k, \mu, m} &\bydef \frac{\mu^{-|k|} + \mu^{|k|}}{\mu^m - 1}, && \text{(Fourier, Chebyshev)} \\
\alpha_{k, \mu, m} &\bydef \frac{\mu^{-k}}{\mu^m - 1}. && \text{(Taylor)}
\end{aligned}
```

In several variables, with ``m_i`` points and the basis of the direction ``i``,

```math
A_k \bydef C_\mu(g) \Bigl( \prod_i \bigl( \mu_i^{-|k_i|} + \alpha_{k_i, \mu_i, m_i} \bigr) - \prod_i \mu_i^{-|k_i|} \Bigr) .
```

**Input error.** Let ``\rho > \varepsilon`` and let ``M`` bound ``\| f \circ (\bar{a} + w) \|_\nu`` over ``|w| = \rho``. The Taylor coefficient of order ``n`` of ``f`` at ``\bar{a}`` has norm at most ``M \rho^{-n}``. Since ``\ell^1_\nu`` is a Banach algebra,

```math
\| f \circ (\bar{a} + h) - f \circ \bar{a} \|_\nu \le \| f' \circ \bar{a} \|_\nu \, \varepsilon + \frac{M \varepsilon^2}{\rho (\rho - \varepsilon)} \bydef P .
```

### The constants

The three estimates involve the constants ``C_\mu(g)``, ``M`` and ``\| f' \circ \bar{a} \|_\nu``, which are bounded as follows.

**Mean over a circle.** With ``m'`` arcs centred at ``\theta_j = 2 \pi j / m'``,

```math
M_r(g) \le \frac{1}{m'} \sum_{j=0}^{m'-1} \ \sup_{|\theta - \theta_j| \le \pi / m'} |g(r e^{i\theta})| .
```

**Constant ``M``.** By the Cauchy estimate, for any ``\nu < \mu' \le \mu``,

```math
M \le C^\rho_{\mu'} \prod_i \frac{\mu'_i + \nu_i}{\mu'_i - \nu_i}, \qquad
C^\rho_{\mu'} \bydef \max_{|w| = \rho} C_{\mu'}\bigl( f \circ (\bar{a} + w) \bigr) .
```

**Derivative.** Let ``0 < r < \rho``, ``n \ge 2`` and ``\zeta = e^{2 \pi i / n}``. The mean ``D_{r,n}(w) \bydef \frac{1}{n r} \sum_{j=0}^{n-1} f(w + r \zeta^j) \, \zeta^{-j}`` equals ``f'(w)`` plus the Taylor coefficients of ``f`` at ``w`` of order ``1 + l n``, ``l \ge 1``, each times ``r^{l n}``. Hence

```math
\| f' \circ \bar{a} \|_\nu \le \min\Bigl( \| D_{r,n} \circ \bar{a} \|_\nu + \frac{M}{\rho} \, \frac{(r/\rho)^n}{1 - (r/\rho)^n}, \ \frac{M}{\rho} \Bigr) .
```

### The bound returned

Let ``1 \le \nu < \mu`` and ``\rho > \varepsilon``, with ``f`` analytic near ``\{ \bar{a}(z) + w : z \in \Omega_\mu, \ |w| \le \rho \}``. Let ``K \ge N`` be the largest index computed by the grid. The output is ``f \circ a = c + e``, where ``c = (\tilde{g}_k)_{|k| \le N}`` and

```math
\sum_{|k| \le N} |e_k| \, \nu^{|k|} \le \varepsilon_{\mathrm{f}}, \qquad
\sum_{|k| > N} |e_k| \, \nu^{|k|} \le \varepsilon_{\mathrm{t}}, \qquad
\|e\|_\nu \le \varepsilon_{\mathrm{tot}},
```

with

```math
\begin{aligned}
\varepsilon_{\mathrm{f}} &= \sum_{|k| \le N} A_k \, \nu^{|k|} + P, && \text{(finite error)} \\
\varepsilon_{\mathrm{t}} &= \sum_{N < |k| \le K} \min\bigl( |\tilde{g}_k| + A_k, \ C_\mu(g) \, \mu^{-|k|} \bigr) \, \nu^{|k|} + \sum_{|k| > K} C_\mu(g) \, \mu^{-|k|} \nu^{|k|} + P, && \text{(tail error)} \\
\varepsilon_{\mathrm{tot}} &= \varepsilon_{\mathrm{f}} + \varepsilon_{\mathrm{t}} - P. && \text{(total error)}
\end{aligned}
```

Indeed ``e = (f \circ a - g) + (g - c)``. The first term has norm at most ``P``, and the second one is, index by index:

- ``|k| \le N``: ``\tilde{g}_k`` is kept, so ``(g - c)_k = g_k - \tilde{g}_k``, at most ``A_k``.
- ``N < |k| \le K``: ``\tilde{g}_k`` is computed but not kept, so ``(g - c)_k = g_k``, and ``|g_k| \le \min\bigl( |\tilde{g}_k| + A_k, \ C_\mu(g) \, \mu^{-|k|} \bigr)``.
- ``|k| > K``: nothing is computed, so ``(g - c)_k = g_k``, and ``|g_k| \le C_\mu(g) \, \mu^{-|k|}``.

In several variables the same formulas hold, with ``\nu^{|k|}`` read as ``\prod_i \nu_i^{|k_i|}`` and ``|k| \le N`` componentwise.

### Design choices

**Grid ``m`` and orders ``K``, ``N``.** ``f \circ \bar{a}`` is computed on spaces of doubling order ``S``, starting from the larger of the order of ``\bar{a}`` and ``8``, until in each direction the coefficients past half the order are below the rounding level (``64`` ulps of the largest coefficient), or are small and have stopped decreasing. The grid has the smallest power of two of points that resolves the order ``S``, and ``K`` is the largest index which the grid tells from the ones folded onto it:

```math
\begin{aligned}
m &= 2^{\lceil \log_2 (2S+1) \rceil}, & K &= \lfloor (m-1)/2 \rfloor, && \text{(Fourier)} \\
m &= 2 \cdot 2^{\lceil \log_2 S \rceil}, & K &= \max(S, m/2 - 1), && \text{(Chebyshev)} \\
m &= 2^{\lceil \log_2 (S+1) \rceil}, & K &= m - 1. && \text{(Taylor)}
\end{aligned}
```

``N \le S`` is then the order of the smallest box holding every coefficient that is not noise. With the keyword `codomain`, ``S`` is the order of that space, the grid is at least that of ``\bar{a}``, and the result is then recentered in that space (`recenter`).

**Noise.** Let ``E_k \bydef C_\mu(g) \, \mu^{-|k|}`` be the Cauchy estimate of the exact coefficient ``g_k``. In several variables, each of the radii ``\mu`` kept (see below) gives such an estimate, and ``E_k`` is the smallest.

1. A computed coefficient with ``|\tilde{g}_k| > E_k`` is noise: it is larger than the exact coefficient can be, so it carries no information.
2. ``N`` is the order of the smallest box holding every coefficient that is not noise.
3. Noise outside the box is discarded and accounted for by the tail error, where the minimum is then ``E_k``.
4. Noise inside the box is not accounted for by an error: the coefficient itself is replaced by the interval ``[-E_k, E_k]``, which contains ``g_k``. In one variable there is usually none, since the noise is the end of the series. In several variables the coefficients above the noise typically fill a triangle ``\sum_i |k_i| \log \mu_i \le \text{constant}``, and the corners of the box are noise.

**Radius ``\rho``.** Any ``\rho > \varepsilon`` is valid. The library takes ``\rho = \varepsilon + 2^{-j-1}``, where ``j \ge 0`` is the first integer such that ``f`` is analytic within ``\varepsilon + 2^{-j}`` of the image of ``\bar{a}``. The extra halving keeps ``\rho`` away from the singularity, where ``M`` blows up. The integer ``j`` is searched in floating point, and the resulting ``\rho`` is then verified with intervals. The search stops once ``2^{-j} < \varepsilon``: past this point the second-order term of ``P`` is no longer small, and the input is refused. When ``\varepsilon = 0``, ``\rho = 0``.

**Radii ``\mu``.** The radii are not optimized index by index.

- In one variable a single ``\mu`` is used: the one minimizing the total error, without ``P``, on the half-line from ``\nu`` towards the decay rate fitted on the coefficients of ``f \circ \bar{a}``. The input error is left out since, to the first order, it does not depend on ``\mu``.
- In ``d`` variables, ``\mu`` has one entry per direction and ``d + 1`` such tuples are used: the one above, and one per direction ``i``, minimizing the same quantity on a half-line tilted towards the direction ``i`` (twice as far from ``\nu`` in that direction, half as far in the others). Each tuple gives a Cauchy estimate of every ``g_k``, and ``E_k`` is the smallest: a tuple with a large ``\mu_i`` is the best one for the indices with a large ``|k_i|``.
- The search proves nothing. It runs in `Float64` whatever the precision of the input, and falls back to that precision only if it fails.
- Each ``\mu`` is then verified in the precision of the input, by the analyticity check below. If the check fails, the largest verified radius between ``\nu`` and ``\mu`` is taken.

**Analyticity.** The image of ``\Omega_\mu`` under ``\bar{a}``, enlarged by ``\rho``, must not meet the poles or the branch cut. The whole range of radii is enclosed as one box of intervals on a grid of arcs. Where the check fails, the enclosure is refined where ``\bar{a}`` varies the most: the radii of a direction are bisected, or its arcs are halved. For a Taylor direction the range is the whole disc ``[0, \mu]``, which is what justifies folding no index from below.

**Constant ``C_\mu(g)``.** The number of arcs ``m'`` is twice the grid of ``\bar{a}``, and the arcs are halved while this halves the bound.

**Constant ``M``.** The radii ``\mu'`` minimize the bound between ``\nu`` and ``\mu``: the constant ``C^\rho_{\mu'}`` grows with ``\mu'``, and the fraction blows up as ``\mu' \to \nu``. The maximum over ``|w| = \rho`` is enclosed arc by arc, since a single box around the whole circle is too wide near a singularity of ``f``: the arc carrying the largest value is halved, up to ``32`` arcs, while this halves its value.

**Derivative ``\| f' \circ \bar{a} \|_\nu``.** ``r = \rho / 16`` and ``n = 8``. The norm ``\| D_{r,n} \circ \bar{a} \|_\nu`` is bounded as a tail error above, with every computed coefficient counted as discarded.
