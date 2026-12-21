```@meta
Draft = false
```

```@setup norms
using RadiiPolynomial
```

# Compute the norm of a sequence

Measure a sequence in a weighted ``\ell^1``, ``\ell^2`` or ``\ell^\infty`` space.

## Recipe

### Choose the space

A space has no norm of its own: [`norm`](@ref) takes the [`BanachSpace`](@ref) as an argument, so that the norm can be tuned without changing the sequence. With a weight ``w``,

```math
\begin{aligned}
\| a \| &= \sum_k |a_k| \, w_k, && \text{(} \ell^1 \text{, \texttt{Ell1})} \\
\| a \| &= \Bigl( \sum_k |a_k|^2 \, w_k \Bigr)^{1/2}, && \text{(} \ell^2 \text{, \texttt{Ell2})} \\
\| a \| &= \sup_k |a_k| \, w_k, && \text{(} \ell^\infty \text{, \texttt{EllInf})}
\end{aligned}
```

and the weights are

```math
\begin{aligned}
w_k &= 1, && \text{(\texttt{IdentityWeight}, the default)} \\
w_k &= \nu^{|k|}, \quad \nu \ge 1, && \text{(\texttt{GeometricWeight})} \\
w_k &= (1 + |k|)^s, \quad s \ge 0, && \text{(\texttt{AlgebraicWeight})} \\
w_k &= (1 + k^2)^s, \quad s \ge 0. && \text{(\texttt{BesselWeight})}
\end{aligned}
```

For a [`Chebyshev`](@ref) space, the weight is doubled for ``k \ge 1``, since the series is ``a_0 + 2 \sum_{k \ge 1} a_k T_k``.

### Compute the norm

```@repl norms
a = Sequence(Taylor(2), [1.0, 1.0, 1.0]); # 1 + x + x²
norm(a, Ell1()), norm(a, Ell1(GeometricWeight(2.0)))
norm(a, Ell1(AlgebraicWeight(1.0)))
b = Sequence(Fourier(1, 1.0), [0.5, 0.0, 0.5]); # cos(t)
norm(b, Ell2(BesselWeight(2.0))), norm(b, EllInf())
```

In several variables, give one weight per variable; the weight of an index is the product.

```@repl norms
c = ones(Taylor(2) ⊗ Fourier(2, 1.0) ⊗ Chebyshev(2));
norm(c, Ell1((AlgebraicWeight(1.0), GeometricWeight(2.0), IdentityWeight())))
```

For several components, a [`NormedCartesianSpace`](@ref) states the norm of each component, the same for all or one each, and the norm that combines them:

```@repl norms
d = Sequence(Taylor(1)^2, [1.0, 2.0, 3.0, 4.0]);
norm(d, NormedCartesianSpace(Ell1(), EllInf()))
norm(d, NormedCartesianSpace((Ell1(), Ell2()), EllInf()))
```

Use [`Ell1`](@ref) with a [`GeometricWeight`](@ref) for analytic functions: the rate ``\nu`` is the size of the domain of analyticity.

### What can go wrong

- A [`BesselWeight`](@ref) is only for [`Ell2`](@ref) and [`Fourier`](@ref) spaces, where it gives the Sobolev space ``H^s``. In several variables it is ``(1 + k_1^2 + \dots + k_d^2)^s``, and a single weight is given.
- Sequences with error and analytic functions need [`Ell1`](@ref).
- `ℓ¹`, `ℓ²` and `ℓ∞` are aliases of [`Ell1`](@ref), [`Ell2`](@ref) and [`EllInf`](@ref).
