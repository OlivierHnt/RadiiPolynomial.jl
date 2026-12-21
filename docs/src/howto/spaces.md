```@meta
Draft = false
```

```@setup spaces
using RadiiPolynomial
```

# Choose a basis

Represent a function of one or several variables, or several unknowns, by the coefficients of Taylor, Fourier or Chebyshev series.

## Recipe

A space states the basis and the order of the truncation. The basis functions are

```math
\begin{aligned}
\phi_k(t) &= t^k, \quad k = 0, \dots, K, && \text{(Taylor)} \\
\phi_k(t) &= e^{i \omega k t}, \quad k = -K, \dots, K, && \text{(Fourier)} \\
\phi_0 &= T_0, \quad \phi_k = 2 T_k, \quad k = 1, \dots, K. && \text{(Chebyshev)}
\end{aligned}
```

```@repl spaces
𝒯 = Taylor(2)
order(𝒯), dimension(𝒯)
indices(𝒯)
```

A [`Fourier`](@ref) space also has a frequency ``\omega``:

```@repl spaces
ℱ = Fourier(2, 1.0)
frequency(ℱ)
indices(ℱ)
```

```@repl spaces
𝒞 = Chebyshev(2)
indices(𝒞)
```

A number, such as a parameter, lives in a [`ScalarSpace`](@ref):

```@repl spaces
dimension(ScalarSpace())
```

Use [`Taylor`](@ref) for an analytic function on a disk, [`Fourier`](@ref) for a periodic function, and [`Chebyshev`](@ref) for a function on ``[-1, 1]``.

A function of several variables lives in a [`TensorSpace`](@ref), built with `⊗` (`\otimes<tab>`): one basis per variable.

```@repl spaces
s = Taylor(1) ⊗ Fourier(1, 1.0) ⊗ Chebyshev(1)
nspaces(s)
order(s)
dimensions(s)
indices(s)
```

Several unknowns live in a cartesian space: `^` repeats a space, and `×` (`\times<tab>`) joins different ones, for instance a parameter and a series.

```@repl spaces
Taylor(1) ^ 2
p = ScalarSpace() × Taylor(1) ^ 2
nspaces(p), dimension(p)
```

### What can go wrong

- The coefficients of a [`Chebyshev`](@ref) series are halved for ``k \ge 1``: the series ``a_0 + 2 \sum_{k \ge 1} a_k T_k`` has the coefficients ``a_k``.
- `Taylor(1) ^ 2` and `Taylor(1) × Taylor(1)` are two different spaces, although compatible for [`project`](@ref).
