```@meta
Draft = false
```

```@setup special_operators
using RadiiPolynomial
```

# Evaluate, scale, shift

Write the derivative of a map with the operators it is made of, without building a matrix.

## Recipe

Each operator below is an object that acts with `*` on a [`Sequence`](@ref), and whose finite part is obtained with [`project`](@ref).

A sequence is evaluated at a point by calling it. [`Evaluation`](@ref) is the same operation as an operator; it returns a number or, when `nothing` is given for a variable, a sequence in the remaining variables:

```@repl special_operators
c = Sequence(Taylor(2), [1, 1, 1]); # 1 + x + x²
c(0.1)
Evaluation(0.1) * c
d = Sequence(Taylor(1) ⊗ Fourier(1, 1.0), [0.5, 0.5, 0.0, 0.0, 0.5, 0.5]); # (1 + x) cos(y)
Evaluation(0.1, nothing) * d
project(Evaluation(0.1), Taylor(2), ScalarSpace(), Float64)
```

Its finite part is a functional, bounded with [`opnorm`](@ref):

```@repl special_operators
X = Ell1(GeometricWeight(interval(2.0)));
ℓ = project(Evaluation(interval(0.5)), Taylor(3), ScalarSpace(), Interval{Float64});
opnorm(ℓ, X)
```

The value of an [`InfiniteSequence`](@ref) encloses the value of the series:

```@repl special_operators
u = InfiniteSequence(Sequence(Taylor(2), interval.([1.0, 0.5, 0.25])), X; total_error = interval(1e-8));
u(interval(0.5))
```

[`Scale`](@ref) by ``\gamma`` is the operator ``a \mapsto a(\gamma \, \cdot)``:

```@repl special_operators
Scale(2) * c # scale(c, 2)
```

[`Shift`](@ref) by ``\tau`` translates a Fourier series by ``\tau`` periods:

```@repl special_operators
e = Sequence(Fourier(1, 1.0), [0.5, 0.0, 0.5]); # cos(t)
Shift(1//2) * e # shift(e, 1//2)
```

The operators are added and composed without being computed, and the result still acts on a sequence and is projected:

```@repl special_operators
a = Sequence(Taylor(1), [1, 1]); # 1 + x
L = Derivative(1) - Multiplication(a);
L * c
project(L, Taylor(2), Taylor(3), Float64)
```

The norm of a sum or of a composition is bounded by the sum or the product of the norms:

```@repl special_operators
ℳ = Multiplication(Sequence(Taylor(1), interval.([1.0, 1.0])));
opnorm(ℳ + ℳ, X)
```

[`Derivative`](@ref), [`Integral`](@ref) and [`Laplacian`](@ref) are in [Differentiate and integrate](@ref).

### What can go wrong

- The point of an evaluation of an [`InfiniteSequence`](@ref) must lie where the series converges; otherwise a `DomainError` is thrown.

  ```@repl special_operators
  u(interval(3.0))
  ```
- The norm of a sum or of a composition is a bound in which nothing cancels. To bound ``I - A \, DF`` sharply, compute its finite part with [`project`](@ref) and bound the rest separately.
- [`Scale`](@ref) by a factor other than ``1`` is only for [`Taylor`](@ref) and [`Fourier`](@ref) spaces, and [`Shift`](@ref) by a value other than ``0`` only for [`Fourier`](@ref) spaces.

## Mathematical design

Let ``\| a \| = \sum_k |a_k| w_k`` and ``\| a - \bar{a} \| \le \varepsilon``. Then

```math
|a(x) - \bar{a}(x)| \le \varepsilon \quad \text{if } |e_k(x)| \le w_k \text{ for all } k,
```

where ``e_k`` is the ``k``-th function of the basis. For a geometric weight ``w_k = \nu^{|k|}``, the condition on ``x`` is

```math
\begin{aligned}
|x| &\le \nu, && \text{(Taylor)} \\
|\omega \, \mathrm{Im} \, x| &\le \log \nu, && \text{(Fourier)} \\
x &\in \text{the ellipse of foci } \pm 1 \text{ and semi-axes } (\nu \pm \nu^{-1}) / 2. && \text{(Chebyshev)}
\end{aligned}
```
