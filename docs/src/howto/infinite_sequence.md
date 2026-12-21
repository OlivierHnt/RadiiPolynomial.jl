```@meta
Draft = false
```

```@setup infinite_sequence
using RadiiPolynomial
```

# Carry an error on a sequence

Represent a sequence by finitely many coefficients and a bound on everything else, and compute with it.

## Recipe

### Build with an error

An [`InfiniteSequence`](@ref) pairs a [`Sequence`](@ref) with a Banach space and three errors: on the stored coefficients, on the others, and on the whole.

```@repl infinite_sequence
X = Ell1(GeometricWeight(interval(2.0)));
ā = Sequence(Taylor(2), interval.([1.0, 0.5, 0.25]));
a = InfiniteSequence(ā, X; finite_error = interval(1e-10), tail_error = interval(1e-8))
```

Giving only `total_error` bounds the three errors at once, and giving no error stands for the sequence itself.

```@repl infinite_sequence
b = InfiniteSequence(ā, X; total_error = interval(1e-8));
finite_error(b), tail_error(b), total_error(b)
total_error(InfiniteSequence(ā, X))
```

### Read the parts

Each part is read back by `sequence`, `finite_error`, `tail_error`, `total_error` and `banachspace`. The norm encloses the norm of the sequence, and a coefficient is read with its error:

```@repl infinite_sequence
norm(a)
a[1]
```

### Compute

Arithmetic propagates the errors:

```@repl infinite_sequence
c = a + interval(2.0) * a;
finite_error(c), tail_error(c)
```

### Project

[`project`](@ref) returns enclosures of the coefficients. A coefficient that is not stored is enclosed too:

```@repl infinite_sequence
project(a, Taylor(4))
```

`recenter` changes the order: the coefficients that are cut go to the tail error.

```@repl infinite_sequence
d = recenter(a, Taylor(1));
order(d)
finite_error(d), tail_error(d)
```

### What can go wrong

- The norm must be an [`Ell1`](@ref); otherwise an `ArgumentError` is thrown.
- `a == a` is `false` as soon as the error is not zero: two sequences enclosed by the same data need not be equal.

  ```@repl infinite_sequence
  a == a
  ```
- The norm in a smaller space than `banachspace(a)` is not known: a `DomainError` is thrown.

  ```@repl infinite_sequence
  norm(a, Ell1(GeometricWeight(interval(3.0))))
  ```
- A `view` cannot carry the error; take the view of `sequence(a)`.
- With floating-point coefficients or errors, nothing is rigorous.

## Mathematical design

### The set

Let ``\| a \| = \sum_k |a_k| w_k`` be the norm of ``X``, and let ``\pi_N`` denote the truncation to the order ``N``. An `InfiniteSequence` with the sequence ``\bar{a}`` of order ``N`` and the errors ``\varepsilon_f``, ``\varepsilon_t``, ``\varepsilon`` stands for any ``a \in X`` such that

```math
\begin{aligned}
\| \pi_N (a - \bar{a}) \| &\le \varepsilon_f, && \text{(finite error)} \\
\| (I - \pi_N) a \| &\le \varepsilon_t, && \text{(tail error)} \\
\| a - \bar{a} \| &\le \varepsilon. && \text{(total error)}
\end{aligned}
```

Since ``\| a - \bar{a} \| = \| \pi_N (a - \bar{a}) \| + \| (I - \pi_N) a \|``, the errors can always be taken such that

```math
\max(\varepsilon_f, \varepsilon_t) \le \varepsilon \le \varepsilon_f + \varepsilon_t .
```

### What the errors give

```math
\begin{aligned}
\| a \| &\le \| \bar{a} \| + \varepsilon, && \text{(norm)} \\
|a_k - \bar{a}_k| &\le \varepsilon_f / w_k, \quad |k| \le N, && \text{(stored coefficient)} \\
|a_k| &\le \varepsilon_t / w_k, \quad |k| > N. && \text{(other coefficient)}
\end{aligned}
```

### Operations

Let ``a`` and ``b`` have the errors ``(\varepsilon_f, \varepsilon_t, \varepsilon)`` and ``(\eta_f, \eta_t, \eta)``. The errors of the result are

```math
\begin{aligned}
& |\lambda| \varepsilon_f, && |\lambda| \varepsilon_t, && |\lambda| \varepsilon, && \text{(} \lambda a \text{)} \\
& \varepsilon_f + \eta_f, && \varepsilon_t + \eta_t, && \varepsilon + \eta, && \text{(} a \pm b \text{, same order)} \\
& \varepsilon_f + \varepsilon_t + \eta_f, && \varepsilon_t + \eta_t, && \varepsilon + \eta, && \text{(} a \pm b \text{, } a \text{ of smaller order)} \\
& \| A \| \, \varepsilon, && 0, && \| A \| \, \varepsilon, && \text{(} A a \text{, } A \text{ a matrix)}
\end{aligned}
```

where

- for a sum, the tail of the sequence of smaller order partly lies on the stored coefficients of the result,
- a matrix ``A`` is a [`LinearOperator`](@ref), which vanishes outside its domain.

Changing the order ``N`` to ``N'`` gives the errors

```math
\begin{aligned}
& \varepsilon_f, && \varepsilon_t + \| (I - \pi_{N'}) \bar{a} \|, && \varepsilon + \| (I - \pi_{N'}) \bar{a} \|, && \text{(} N' < N \text{)} \\
& \min(\varepsilon_f + \varepsilon_t, \varepsilon), && \varepsilon_t, && \varepsilon. && \text{(} N' > N \text{)}
\end{aligned}
```

### Design choices

- **Three errors.** The total error is stored besides the two others because an operation may bound it better than their sum. The errors are stored after the reduction ``\varepsilon \leftarrow \min(\varepsilon_f + \varepsilon_t, \varepsilon)``, ``\varepsilon_f \leftarrow \min(\varepsilon_f, \varepsilon)``, ``\varepsilon_t \leftarrow \min(\varepsilon_t, \varepsilon)``.
- **Norms.** ``\| \bar{a} \|`` and a bound on ``\| a \|`` are computed once and stored. For a product, the bound on the norm is ``\| a \| \, \| b \|``.
- **Banach space.** Only [`Ell1`](@ref) is accepted, since the product needs a Banach algebra. An operation on two sequences returns the larger of their two spaces.
- **Product.** The product is not truncated: all its coefficients are computed, and the order grows. The order is reduced with `recenter`.
- **Coefficients.** `a[k]` and [`project`](@ref) return enclosures of the coefficients of the series. `sequence(a)` returns the stored coefficients.
- **Equality.** `==` holds only for two sequences without error.
