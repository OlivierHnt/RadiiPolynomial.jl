```@meta
Draft = false
```

```@setup division_roots
using RadiiPolynomial
```

# Divide and take roots

Compute ``a / b``, ``1 / a`` and ``a^{1/q}`` for sequences, with a proven bound on the distance to the exact quotient or root.

## Recipe

On a [`Sequence`](@ref), `inv`, `/`, `sqrt`, `cbrt` and `^` with a rational exponent return an approximation, whose order is chosen automatically.

```@repl division_roots
ā = Sequence(Fourier(1, interval(1.0)), interval.([0.25, 2.0, 0.25])); # 2 + 0.5 cos(t)
space(inv(ā))
```

On an [`InfiniteSequence`](@ref), they return an [`InfiniteSequence`](@ref) whose error is proven: the exact inverse lies within `total_error` of the sequence returned.

```@repl division_roots
X = Ell1(GeometricWeight(interval(1.2)));
a = InfiniteSequence(ā, X);
x = inv(a);
order(x), total_error(x)
norm(a * x - interval(1.0))
```

The quotient and the roots work the same way:

```@repl division_roots
b = InfiniteSequence(Sequence(Fourier(1, interval(1.0)), interval.([0.5, 0.0, 0.5])), X); # cos(t)
total_error(b / a)
total_error(sqrt(a)), total_error(cbrt(a))
total_error(a ^ (1 // 4)), total_error(a ^ (-2))
```

An error on the input is propagated:

```@repl division_roots
aε = InfiniteSequence(ā, X; total_error = interval(1e-6));
total_error(inv(aε)), total_error(sqrt(aε))
```

The keyword `codomain` prescribes the space of the result:

```@repl division_roots
y = sqrt(a; codomain = Fourier(8, interval(1.0)));
order(y), total_error(y)
```

### What can go wrong

- When the proof fails, a [`ProofError`](@ref) is thrown with the bounds that were obtained. This happens when the denominator, or the argument of a root, is too close to a series vanishing on the domain of ``X``, or when the prescribed `codomain` is too small.
- The result is a root: the one close to the principal root of the stored coefficients. For a real series with negative values, `sqrt` fails.
- An exponent that is neither an integer nor ``1/q`` with ``2 \le q \le 16`` is handled as an analytic function instead: see [Apply an analytic function](@ref).

```@repl division_roots
inv(InfiniteSequence(Sequence(Fourier(1, interval(1.0)), interval.([0.5, 1.01, 0.5])), X)) # 1.01 + cos(t) vanishes for a complex t in the domain
```

## Mathematical design

### One equation

Division and roots are the solution ``x`` of

```math
b * x^p = a ,
```

in the Banach algebra ``X = \ell^1_\nu``, with

```math
\begin{aligned}
p &= 1, & b &= b, & a &= a, && \text{(quotient } a / b \text{)} \\
p &= 1, & b &= a, & a &= 1, && \text{(inverse } 1 / a \text{)} \\
p &= q, & b &= 1, & a &= a. && \text{(root } a^{1/q} \text{)}
\end{aligned}
```

### The fixed point

Let ``\bar{x}`` be an approximation of ``x`` and ``A`` an approximation of ``(p \, b * \bar{x}^{p-1})^{-1}``, both sequences. The solution is a fixed point of

```math
T(x) \bydef x - A * (b * x^p - a) .
```

With ``\| \cdot \|`` the norm of ``X``, let

```math
\begin{aligned}
Y &\bydef \| A * (b * \bar{x}^p - a) \|, \\
Z_1 &\bydef \| p \, A * b * \bar{x}^{p-1} - 1 \|, \\
Z_2 &\bydef \sum_{j=1}^{p-1} \binom{p-1}{j} \, \| p \, A * b * \bar{x}^{p-1-j} \| \, R^{j-1} .
\end{aligned}
```

Then ``\| T(\bar{x}) - \bar{x} \| \le Y``, ``\| DT(\bar{x}) \| \le Z_1`` and, by the binomial expansion of ``(\bar{x} + y)^{p-1}``, ``\| DT(\bar{x} + y) - DT(\bar{x}) \| \le Z_2 \| y \|`` for ``\| y \| \le R``. If ``r \le R`` satisfies

```math
Y + (Z_1 - 1) \, r + \frac{Z_2}{2} \, r^2 \le 0, \qquad Z_1 + Z_2 \, r < 1 ,
```

then ``T`` is a contraction of the ball of radius ``r`` around ``\bar{x}``, and the equation has a unique solution there.

- **Quotient and inverse.** ``p = 1``, so ``Z_2 = 0`` and ``r = Y / (1 - Z_1)``.
- **Square root.** ``p = 2``, so ``Z_2 = 2 \| A \|`` does not depend on ``R``.
- **Other roots.** ``Z_2`` depends on ``R``.

### The bound returned

The output is ``\bar{x}`` with the total error ``r``, the smallest radius satisfying the inequalities. The finite error and the tail error are both ``r``.

Since ``a`` and ``b`` enter ``Y``, ``Z_1`` and ``Z_2`` through norms of sequences with error, their errors are accounted for: the solution is unique for each ``a`` and ``b`` in their sets.

### Design choices

- **Approximation.** ``\bar{x}`` is computed from the midpoints of the coefficients of ``a`` and ``b``, by evaluating the quotient or the root on a grid, as for a [`Sequence`](@ref). Its order is chosen automatically, or by `codomain`.
- **Approximate inverse.** ``A = \bar{x}`` for the inverse, ``A`` is the inverse of the midpoints of ``b`` for the quotient, and ``A`` is ``1 / (q \, \bar{x}^{q-1})`` evaluated on the grid of ``\bar{x}`` for a root.
- **Bounds.** ``Y``, ``Z_1`` and ``Z_2`` are norms of an [`InfiniteSequence`](@ref): the products are computed in full, with intervals, and no coefficient is discarded.
- **Radius ``R``.** ``R = \infty`` for ``p \le 2``. Otherwise ``R = \frac{3}{2} \, Y / (1 - Z_1)``, from the upper bounds of ``Y`` and ``Z_1``.
- **Exponents.** `a ^ n` with an integer ``n`` is a product, or the inverse of one. `a ^ (1 // q)` with ``2 \le q \le 16`` is a root. Any other exponent is the analytic function ``z \mapsto z^p`` with the branch cut ``(-\infty, 0]``.
- **Constants.** For a constant sequence without error, the function is applied to the constant.
