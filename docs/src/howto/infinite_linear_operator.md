```@meta
Draft = false
```

```@setup infinite_linear_operator
using RadiiPolynomial
```

# Carry an error on an operator

Represent an operator between two Banach spaces by an operator that is computed and a bound on the rest, and compute with it.

## Recipe

### Build with an error

An [`InfiniteLinearOperator`](@ref) pairs an operator with the Banach spaces of its domain and of its codomain, and an error in the operator norm. For instance, the operator dividing the coefficient of index ``k`` by ``k + 1`` is its matrix up to the order ``2``, and a rest of norm ``1/4``:

```@repl infinite_linear_operator
X = Ell1(GeometricWeight(interval(2.0)));
Ā = LinearOperator(Taylor(2), Taylor(2), [ifelse(i == j, interval(1.0) / interval(j + 1), interval(0.0)) for i ∈ 0:2, j ∈ 0:2]);
K = InfiniteLinearOperator(Ā, X; total_error = interval(0.25))
```

### Read the parts

Each part is read back by `operator`, `total_error`, `domain_banachspace` and `codomain_banachspace`. [`opnorm`](@ref) bounds the norm of the operator:

```@repl infinite_linear_operator
opnorm(K)
```

The two Banach spaces may differ, and the norm can be asked from a smaller space into a larger one:

```@repl infinite_linear_operator
opnorm(K, Ell1(GeometricWeight(interval(3.0))), Ell1())
```

### Compute

Applied to an [`InfiniteSequence`](@ref) or to a [`Sequence`](@ref), it returns an [`InfiniteSequence`](@ref):

```@repl infinite_linear_operator
b = InfiniteSequence(Sequence(Taylor(1), interval.([1.0, 1.0])), X; tail_error = interval(1e-6));
c = K * b;
order(c)
finite_error(c), tail_error(c)
```

Arithmetic propagates the error, between two such operators or with an operator without error:

```@repl infinite_linear_operator
total_error(interval(2.0) * K)
total_error(K + K), total_error(K + Ā)
total_error(K * K)
```

### Project

[`project`](@ref) returns enclosures of the entries:

```@repl infinite_linear_operator
project(K, Taylor(1), Taylor(2))
```

### What can go wrong

- The Banach spaces must match: the space of a sequence with the domain of the operator, and the domain of ``A`` with the codomain of ``B`` in ``A B``; otherwise an `ArgumentError` is thrown.

  ```@repl infinite_linear_operator
  K * InfiniteSequence(Sequence(Taylor(1), interval.([1.0, 1.0])), Ell1())
  ```
- The norm from a larger space, or into a smaller one, is not known: a `DomainError` is thrown.

  ```@repl infinite_linear_operator
  opnorm(K, Ell1(), X)
  ```
- The product with a [`LinearOperator`](@ref) or a [`Projection`](@ref) without error is not computed but kept as a composition. Its norm is bounded by the product of the norms.

## Mathematical design

### The set

Let ``X`` and ``Y`` be the Banach spaces of the domain and of the codomain. An `InfiniteLinearOperator` with the operator ``\bar{A}`` and the error ``\varepsilon`` stands for any bounded operator ``A`` from ``X`` to ``Y`` such that

```math
\| A - \bar{A} \|_{B(X, Y)} \le \varepsilon .
```

### What the error gives

Let ``w_k = \| e_k \|_X`` and ``w'_k = \| e_k \|_Y`` be the norms of the basis.

```math
\begin{aligned}
\| A \|_{B(X, Y)} &\le \| \bar{A} \|_{B(X, Y)} + \varepsilon, && \text{(norm)} \\
\| A \|_{B(X', Y')} &\le \min ( \| \bar{A} \|_{B(X', Y')}, \ \| \bar{A} \|_{B(X, Y)} ) + \varepsilon \ \text{ if } X' \subset X, \ Y \subset Y', && \text{(norm between other spaces)} \\
|A_{i, j} - \bar{A}_{i, j}| &\le \varepsilon \, w_j / w'_i. && \text{(entry)}
\end{aligned}
```

The inclusions are those of two spaces with the same kind of norm, the smaller one having the larger weight.

### Operations

Let ``A`` and ``B`` have the errors ``\varepsilon_A`` and ``\varepsilon_B``. The error of the result is

```math
\begin{aligned}
& |\lambda| \, \varepsilon_A, && \text{(} \lambda A \text{)} \\
& \varepsilon_A + \varepsilon_B, && \text{(} A \pm B \text{)} \\
& \| \bar{A} \| \, \varepsilon_B + \varepsilon_A \| \bar{B} \| + \varepsilon_A \varepsilon_B. && \text{(} A B \text{)}
\end{aligned}
```

The sum is an operator from the intersection of the two domains to the union of the two codomains.

Let ``b = \bar{b} + e`` have the errors ``(\eta_f, \eta_t, \eta)``. Since ``A b - \bar{A} \bar{b} = \bar{A} e + (A - \bar{A}) b``, the errors of ``A b`` are

```math
\begin{aligned}
& \| \bar{A} \| \, \eta + \varepsilon_A \| b \|, && \| \bar{A} \| \, \eta + \varepsilon_A \| b \|, && \| \bar{A} \| \, \eta + \varepsilon_A \| b \|, && \text{(any } \bar{A} \text{)} \\
& \| \bar{A} \| \, \eta + \varepsilon_A \| b \|, && \varepsilon_A \| b \|, && \| \bar{A} \| \, \eta + \varepsilon_A \| b \|. && \text{(} \bar{A} \text{ a matrix)}
\end{aligned}
```

A matrix vanishes outside its domain and its image has no tail, so only ``(A - \bar{A}) b`` enters the tail error.

### Design choices

- **One error.** The error is a single bound in the operator norm: it is not split between the stored entries and the others.
- **Operator without error.** ``\bar{A}`` is any operator of the library with a norm: a [`LinearOperator`](@ref), a [`Multiplication`](@ref), and their sums and compositions. It is kept as it is and never turned into a matrix.
- **Norm of the operator without error.** ``\| \bar{A} \|`` is computed when it is needed, by `opnorm`.
- **Compositions.** The product of two operators with error is computed. The product with a matrix or a projection without error is kept as a composition, whose norm is the product of the norms: nothing cancels. To bound ``I - A \, DF``, project first.
- **Banach spaces.** For a [`LinearOperator`](@ref), whose spaces are known, the Banach spaces are checked when the operator is built, as for an [`InfiniteSequence`](@ref).
