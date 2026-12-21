```@meta
Draft = false
```

```@setup multiplication
using RadiiPolynomial
```

# Multiply by a sequence

Use the product with a fixed sequence as an operator, without building a matrix.

## Recipe

### Compute

[`Multiplication`](@ref) by a sequence ``a`` is the operator ``b \mapsto a * b``. It acts with `*` on a [`Sequence`](@ref):

```@repl multiplication
a = Sequence(Taylor(1), [1, 1]); # 1 + x
b = Sequence(Taylor(2), [0, 0, 1]); # x²
ℳ = Multiplication(a);
ℳ * b
```

### Truncate

Its finite part is obtained with [`project`](@ref):

```@repl multiplication
project(ℳ, Taylor(2), Taylor(3))
```

### Norm

On [`Ell1`](@ref), the bound of [`opnorm`](@ref) is the norm of the sequence:

```@repl multiplication
X = Ell1(GeometricWeight(interval(2.0)));
ℳ = Multiplication(Sequence(Taylor(1), interval.([1.0, 1.0])));
opnorm(ℳ, X)
```

### With an error

The multiplication by any ``a`` with ``\| a - \bar{a} \| \le 10^{-3}`` is the [`Multiplication`](@ref) by an [`InfiniteSequence`](@ref):

```@repl multiplication
ā = Sequence(Taylor(2), interval.([1.0, 0.5, 0.25]));
a = InfiniteSequence(ā, X; total_error = interval(1e-3));
ℳ = Multiplication(a);
opnorm(ℳ, X)
c = ℳ * Sequence(Taylor(1), interval.([1.0, 1.0]));
order(c), total_error(c)
project(ℳ, Taylor(1), Taylor(2))
total_error(sequence(ℳ + ℳ)), total_error(sequence(ℳ * ℳ))
```

### What can go wrong

- A [`Multiplication`](@ref) into a smaller space than its domain is not bounded: a `DomainError` is thrown.

## Mathematical design

For a multiplication on ``\ell^1_\nu``, ``\| a * b \|_Y \le \| a \|_Y \| b \|_Y \le \| a \|_Y \| b \|_X`` whenever ``X \subset Y``.

For ``\| a - \bar{a} \|_X \le \epsilon`` with ``X = \ell^1_\nu``, the product ``a * b`` is ``\bar{a} * b`` up to ``\epsilon \| b \|_X``, the norm of the operator is at most ``\| \bar{a} \|_X + \epsilon``, and the entry ``(i, j)`` of its finite part, ``i \ge j``, lies in ``\bar{a}_{i-j} + [-\epsilon, \epsilon] / \nu^{i-j}`` (Taylor).
