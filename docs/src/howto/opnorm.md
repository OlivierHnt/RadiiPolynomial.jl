```@meta
Draft = false
```

```@setup opnorm
using RadiiPolynomial
```

# Compute the norm of an operator

Compute the norm of an operator between two Banach spaces.

## Recipe

### Choose the spaces

[`opnorm`](@ref) takes the operator, the [`BanachSpace`](@ref) of its domain and the one of its codomain.

### Compute the norm

For a [`LinearOperator`](@ref), it is the norm of the matrix, extended by zero:

```@repl opnorm
A = LinearOperator(Taylor(1), Taylor(1), interval.([1.0 2.0 ; 3.0 4.0]));
X = Ell1(GeometricWeight(interval(2.0)));
opnorm(A, X, X)
opnorm(A, X) # the same space on both sides
opnorm(A, X, Ell1())
opnorm(A, EllInf())
```

For a functional, with values in a [`ScalarSpace`](@ref), only the space of the domain is given:

```@repl opnorm
ℓ = LinearOperator(Taylor(3), ScalarSpace(), interval.([1.0 0.5 0.25 0.125])); # the evaluation at 0.5
opnorm(ℓ, X)
```

## Mathematical design

With ``w_k = \| e_k \|_X`` the weights of the domain, the norm of ``A`` from ``X = \ell^1_w`` to ``Y`` is the supremum of the norms of its columns,

```math
\| A \| = \sup_k \, \| A e_k \|_Y / w_k .
```
