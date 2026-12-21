```@meta
Draft = false
```

```@setup matrices
using RadiiPolynomial
```

# Build matrices

Store a finite part of an operator between two spaces, compute with it and change its order.

## Recipe

### Build

A [`LinearOperator`](@ref) pairs a domain, a codomain and a matrix, indexed by the indices of the two spaces.

```@repl matrices
A = LinearOperator(Taylor(1), Taylor(1), [1 2 ; 3 4])
zeros(Taylor(1), Taylor(2))
```

### Read the entries

```@repl matrices
domain(A), codomain(A)
A[0, 1]
```

Between cartesian spaces, the operator is read as a block matrix:

```@repl matrices
p = ScalarSpace() × Taylor(1) ^ 2;
B = LinearOperator(p, p, reshape(1:25, 5, 5));
component(B, 1, 1)
component(component(B, 2, 2), 1, 2)
```

### Compute

Operators are added, multiplied and inverted like matrices; the spaces are adjusted when the orders differ.

```@repl matrices
C = LinearOperator(Taylor(1), Taylor(1), [1 2 ; 3 4]);
D = LinearOperator(Taylor(1), Taylor(2), [1 2 ; 3 4 ; 5 6]);
C + D
C - I
D * C
```

An operator acts on a [`Sequence`](@ref) with `*`, and `\` solves a linear system:

```@repl matrices
x = Sequence(Taylor(1), [1, 1]);
C * x
C \ x
```

### Project

[`project`](@ref) changes the order of an operator, by cutting or by padding with zeros:

```@repl matrices
project(C, Taylor(2), Taylor(2))
```

### What can go wrong

- [`component`](@ref) returns a view: writing into it changes the parent.
- A [`LinearOperator`](@ref) vanishes outside its domain: applied to a sequence of larger order, it ignores the coefficients beyond its domain.
