```@meta
Draft = false
```

```@setup product
using RadiiPolynomial
```

# Multiply sequences

Multiply sequences, in full or cut back to a given order.

## Recipe

### Compute

The product is the discrete convolution of the coefficients. Its space holds every coefficient of the product:

```@repl product
c = Sequence(Taylor(1), [0, 1]);
d = Sequence(Taylor(2), [1, 2, 1]);
c * d
c ^ 3
```

### Truncate

`mul_bar` (`*\bar<tab>`) and `pow_bar` (`^\bar<tab>`) cut the result back to the smallest space of the operands:

```@repl product
mul_bar(c, d) # project(c * d, Taylor(1))
pow_bar(c, 3) # project(c ^ 3, Taylor(1))
```

### Norm

With an [`Ell1`](@ref) norm, the norm of a product is at most the product of the norms:

```@repl product
X = Ell1(GeometricWeight(interval(2.0)));
p = Sequence(Taylor(1), interval.([1.0, -1.0])); # 1 - x
q = Sequence(Taylor(1), interval.([1.0, 1.0])); # 1 + x
norm(p * q, X), norm(p, X) * norm(q, X)
```

### With an error

The product of two [`InfiniteSequence`](@ref)s is the full product of the stored coefficients, so its order is the sum of the orders, and the errors are propagated:

```@repl product
a = InfiniteSequence(Sequence(Taylor(2), interval.([1.0, 0.5, 0.25])), X; finite_error = interval(1e-10), tail_error = interval(1e-8));
e = a * a;
order(e)
finite_error(e), tail_error(e)
```

`recenter` cuts it back to a given order: the coefficients that are cut go to the tail error.

```@repl product
f = recenter(e, Taylor(2));
order(f)
finite_error(f), tail_error(f)
```

### What can go wrong

- `mul_bar` is not associative, since each product is cut.
- With `set_conv_algorithm(:fft)` the products are computed by FFT. This is faster for large orders, but the rounding errors stop the decay of the coefficients; with intervals, the coefficients beyond a prescribed order are then enclosed by a Banach algebra estimate.[^1]

[^1]: J.-P. Lessard, [Computing discrete convolutions with verified accuracy via Banach algebras and the FFT](https://doi.org/10.21136/AM.2018.0082-18), *Applications of Mathematics*, **63** (2018), 219-235.

## Mathematical design

### Banach algebra

The product ``a * b`` is the sequence of the coefficients of the product of the two functions. For a weight ``w`` with ``w_{j+k} \le w_j w_k``, which holds for [`GeometricWeight`](@ref) and [`AlgebraicWeight`](@ref), the norms

```math
\begin{aligned}
\| a \| &= \sum_{k \ge 0} |a_k| \, w_k, && \text{(Taylor)} \\
\| a \| &= \sum_{k \in \mathbb{Z}} |a_k| \, w_{|k|}, && \text{(Fourier)} \\
\| a \| &= |a_0| + 2 \sum_{k \ge 1} |a_k| \, w_k && \text{(Chebyshev)}
\end{aligned}
```

satisfy ``\| a * b \| \le \| a \| \, \| b \|``. The factor ``2`` comes from the normalization ``a_0 + 2 \sum_{k \ge 1} a_k T_k`` of a Chebyshev series: its norm is the Fourier norm of the even sequence ``a_{-k} = a_k``, and its product is the Fourier product of such sequences.

### With an error

Let ``a`` and ``b`` have the errors ``(\varepsilon_f, \varepsilon_t, \varepsilon)`` and ``(\eta_f, \eta_t, \eta)``. Since ``a * b - \bar{a} * \bar{b} = \bar{a} * (b - \bar{b}) + (a - \bar{a}) * \bar{b} + (a - \bar{a}) * (b - \bar{b})``, the three errors of ``a * b`` are

```math
\delta \bydef \| \bar{a} \| \, \eta + \| \bar{b} \| \, \varepsilon + \varepsilon \eta .
```
