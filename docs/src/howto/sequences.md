```@meta
Draft = false
```

```@setup sequences
using RadiiPolynomial
```

# Build sequences

Store the coefficients of a series, add sequences and change their order.

## Recipe

### Build

A [`Sequence`](@ref) pairs a space with a vector of coefficients, indexed by the indices of the space.

```@repl sequences
a = Sequence(Taylor(1), [1, 2]) # 1 + 2x
zeros(Taylor(1)), ones(Taylor(1))
```

A sequence is also built from the values of a function on a grid with [`to_coef`](@ref), and [`to_grid`](@ref) returns the values:

```@repl sequences
m = grid_size(Chebyshev(2))
g = to_grid(Sequence(Chebyshev(2), [0.0, 0.5, 0.0]), m) # values of x at the nodes
to_coef(g, Chebyshev(2))
```

### Read the entries

```@repl sequences
space(a)
coefficients(a)
a[0], a[0:1]
```

In a cartesian space, the coefficients are those of the components, one after the other. [`component`](@ref) returns a component as a view, and [`unpack`](@ref) the vector of all the components.

```@repl sequences
p = ScalarSpace() × Taylor(1) ^ 2;
b = Sequence(p, [1, 2, 3, 4, 5])
component(b, 1)
component(component(b, 2), 1)
unpack(b)
```

### Compute

The sum of two sequences is in the larger of the two spaces:

```@repl sequences
c = Sequence(Taylor(1), [0, 1]);
d = Sequence(Taylor(2), [1, 2, 1]);
c + d
c - d
```

### Project

[`project`](@ref) changes the order of a sequence, by cutting or by padding with zeros:

```@repl sequences
project(Sequence(Taylor(2), [1, 2, 3]), Taylor(1))
project(Sequence(Taylor(2), [1, 2, 3]), Taylor(3))
```

A [`Projection`](@ref) is the same operation as an operator:

```@repl sequences
Projection(Taylor(1)) * Sequence(Taylor(2), [1, 2, 3])
```

### What can go wrong

- [`component`](@ref) returns a view: writing into it changes the parent.
- Two spaces must be compatible for [`project`](@ref): the same bases, in the same order, and the same number of components. Only the orders may differ.
