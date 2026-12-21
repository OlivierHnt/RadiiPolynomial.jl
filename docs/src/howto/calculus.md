```@meta
Draft = false
```

```@setup calculus
using RadiiPolynomial
```

# Differentiate and integrate

Compute ``\partial^n a`` and ``\int a`` for a sequence ``a``, with a bound on the image of its error.

## Recipe

On a [`Sequence`](@ref), `differentiate` and `integrate` are exact on the coefficients. They are the actions of the operators [`Derivative`](@ref) and [`Integral`](@ref).

```@repl calculus
ā = Sequence(Taylor(3), interval.([1.0, 2.0, 3.0, 4.0])); # 1 + 2x + 3x² + 4x³
differentiate(ā)
differentiate(ā, 2) # Derivative(2) * ā
integrate(ā) # Integral() * ā
```

The integral has no constant coefficient. A condition makes it vanish at a point instead:

```@repl calculus
Integral(Evaluation(interval(1.0))) * ā
```

On an [`InfiniteSequence`](@ref), the errors are multiplied by bounds on the operator. The norm must be [`Ell1`](@ref) with a [`GeometricWeight`](@ref) (or an [`IdentityWeight`](@ref)). The integral stays in the same Banach space:

```@repl calculus
X = Ell1(GeometricWeight(interval(2.0)));
a = InfiniteSequence(ā, X; tail_error = interval(1e-8));
b = integrate(a);
banachspace(b)
finite_error(b), tail_error(b)
```

The derivative is bounded from ``\ell^1_\nu`` with ``\nu > 1`` to ``\ell^1``, the space with the [`IdentityWeight`](@ref):

```@repl calculus
c = differentiate(a);
banachspace(c)
finite_error(c), tail_error(c)
```

In several variables, give one order or one condition per variable; `0` and `nothing` leave a variable untouched.

```@repl calculus
u = Sequence(Taylor(1) ⊗ Fourier(1, interval(1.0)), interval.([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]));
Y = Ell1((GeometricWeight(interval(2.0)), GeometricWeight(interval(1.5))));
v = InfiniteSequence(u, Y; tail_error = interval(1e-8));
tail_error(differentiate(v, (1, 1)))
tail_error(integrate(v, (Evaluation(nothing), nothing)))
```

[`Laplacian`](@ref) is the sum of the second derivatives:

```@repl calculus
Laplacian() * Sequence(Fourier(1, 1.0) ⊗ Fourier(1, 2.0), ones(9))
```

A finite part of each operator is obtained with [`project`](@ref):

```@repl calculus
project(Derivative(1), Taylor(2), Taylor(1), Float64)
```

### What can go wrong

- The derivative of a sequence with a nonzero error needs ``\nu > 1``; otherwise a `DomainError` is thrown. The result is in ``\ell^1``, so it cannot be differentiated again: give the total order at once, `differentiate(a, 2)`.
- For a Fourier series, the integral ignores the coefficient ``a_0``: the mean is not integrated.
- The point of a condition must lie where the series converges; otherwise a `DomainError` is thrown.
- With another norm than [`Ell1`](@ref) with a [`GeometricWeight`](@ref) or an [`IdentityWeight`](@ref), a `MethodError` is thrown.
- [`Laplacian`](@ref) acts on a [`Sequence`](@ref) only.
- `opnorm` is not defined for these operators: their norms enter through the errors only. An [`InfiniteLinearOperator`](@ref) built on them throws a `MethodError`.

```@repl calculus
differentiate(c)
Integral(Evaluation(interval(3.0))) * a
```

## Mathematical design

### The operators

Let ``(e_k)`` be the basis, so that ``a = \sum_k a_k e_k``:

```math
\begin{aligned}
e_k(x) &= x^k, \quad k \ge 0, && \text{(Taylor)} \\
e_k(x) &= e^{i \omega k x}, \quad k \in \mathbb{Z}, && \text{(Fourier)} \\
e_0 &= T_0, \quad e_k = 2 T_k, \quad k \ge 1. && \text{(Chebyshev)}
\end{aligned}
```

For ``n \ge 1``,

```math
\begin{aligned}
(\partial^n a)_k &= \frac{(k+n)!}{k!} \, a_{k+n}, && \text{(Taylor)} \\
(\partial^n a)_k &= (i \omega k)^n \, a_k, && \text{(Fourier)} \\
(\partial^n a)_k &= \frac{2^n}{(n-1)!} \sum_{p \ge 0} (k + n + 2p) \, \frac{(p+n-1)!}{p!} \, \frac{(k+p+n-1)!}{(k+p)!} \, a_{k+n+2p}. && \text{(Chebyshev)}
\end{aligned}
```

The integral ``\mathcal{I}`` has ``(\mathcal{I} a)_0 = 0`` and, for ``k \ne 0``,

```math
\begin{aligned}
(\mathcal{I} a)_k &= \frac{a_{k-1}}{k}, && \text{(Taylor)} \\
(\mathcal{I} a)_k &= \frac{a_k}{i \omega k}, && \text{(Fourier)} \\
(\mathcal{I} a)_k &= \frac{a_{k-1} - a_{k+1}}{2k}. && \text{(Chebyshev)}
\end{aligned}
```

The integral with a condition at ``x`` is ``\mathcal{I}_x a \bydef \mathcal{I} a - (\mathcal{I} a)(x) \, e_0``.

### Column norms

Let ``\| a \|_\nu = \sum_k |a_k| \, \| e_k \|_\nu``, with ``\| e_k \|_\nu = \nu^{|k|}`` (``2 \nu^k`` for Chebyshev series and ``k \ge 1``). The norm of an operator ``A`` from ``\ell^1_\nu`` to ``\ell^1_{\nu'}`` is the supremum of the norms of its columns,

```math
\| A \| = \sup_k \frac{\| A e_k \|_{\nu'}}{\| e_k \|_\nu} .
```

**Derivative.** From ``\ell^1_\nu`` with ``\nu > 1`` to ``\ell^1_1``, the column ``k`` of ``\partial^n`` has norm ``c_k`` for ``k \ge k_0`` and ``0`` otherwise. Moreover ``c_{k+1} < c_k`` for ``k > K``:

```math
\begin{aligned}
c_k &= \frac{k!}{(k-n)!} \, \nu^{-k}, & k_0 &= n, & K &= \frac{n \nu}{\nu - 1} - 1, && \text{(Taylor)} \\
c_k &= (\omega k)^n \, \nu^{-k}, & k_0 &= 1, & K &= \frac{n \nu}{\nu - 1}, && \text{(Fourier)} \\
c_k &= \nu^{-k} \prod_{j=0}^{n-1} \frac{k^2 - j^2}{2j+1}, & k_0 &= n, & K &= \frac{n + \sqrt{\nu} \, (n-1)}{\sqrt{\nu} - 1}. && \text{(Chebyshev)}
\end{aligned}
```

For Fourier series ``k`` stands for ``|k|``.

**Integral.** On ``\ell^1_\nu`` with ``\nu \ge 1``, the column ``k`` of ``\mathcal{I}`` has norm ``d_k``:

```math
\begin{aligned}
d_k &= \frac{\nu}{k+1}, && \text{(Taylor)} \\
d_0 &= 0, \quad d_k = \frac{1}{\omega |k|}, && \text{(Fourier)} \\
d_0 &= \nu, \quad d_1 = \frac{\nu}{4}, \quad d_k = \frac{\nu}{2(k+1)} + \frac{1}{2 \nu (k-1)}, \quad k \ge 2. && \text{(Chebyshev)}
\end{aligned}
```

**Condition.** The column ``k`` of ``\mathcal{I}_x`` has norm ``d_k + r_k`` with ``r_k \bydef |(\mathcal{I} e_k)(x)| / \| e_k \|_\nu``, and ``r_k \le d_k`` when

```math
\begin{aligned}
|x| &\le \nu, && \text{(Taylor)} \\
|\omega \, \mathrm{Im} \, x| &\le \log \nu, && \text{(Fourier)} \\
x &\in \text{the ellipse of foci } \pm 1 \text{ and semi-axes } (\nu \pm \nu^{-1}) / 2. && \text{(Chebyshev)}
\end{aligned}
```

### The bound returned

Let ``a = \bar{a} + e``, where ``\bar{a}`` has order ``N`` and ``\pi_N`` denotes the truncation to the order ``N``, with

```math
\| \pi_N e \| \le \varepsilon_f, \qquad \| (I - \pi_N) e \| \le \varepsilon_t, \qquad \| e \| \le \varepsilon .
```

The output is ``A a = A \bar{a} + A e``, where ``A \bar{a}`` has order ``N'`` and

```math
\begin{aligned}
\| \pi_{N'} A e \| &\le F \varepsilon_f + C \varepsilon_t, && \text{(finite error)} \\
\| (I - \pi_{N'}) A e \| &\le T \varepsilon_t, && \text{(tail error)} \\
\| A e \| &\le \min ( F \varepsilon_f + C \varepsilon_t + T \varepsilon_t, \ \| A \| \, \varepsilon ), && \text{(total error)}
\end{aligned}
```

with the factors

```math
F \bydef \sup_{|k| \le N} \frac{\| A e_k \|}{\| e_k \|}, \qquad
C \bydef \sup_{|k| > N} \frac{\| \pi_{N'} A e_k \|}{\| e_k \|}, \qquad
T \bydef \sup_{|k| > N} \frac{\| (I - \pi_{N'}) A e_k \|}{\| e_k \|} .
```

The order ``N'`` is such that ``A e_k`` has order at most ``N'`` for ``|k| \le N``.

**Derivative.**

```math
\begin{aligned}
N' &= N - n, & F &= \max_{n \le k \le N} c_k, & C &= 0, & T &= \sup_{k > N} c_k, & \| \partial^n \| &= \sup_{k \ge n} c_k, && \text{(Taylor)} \\
N' &= N, & F &= \max_{1 \le k \le N} c_k, & C &= 0, & T &= \sup_{k > N} c_k, & \| \partial^n \| &= \sup_{k \ge 1} c_k, && \text{(Fourier)} \\
N' &= N - n, & F &= \max_{n \le k \le N} c_k, & C &= \sup_{k > N} c_k^{\le N'}, & T &= \sup_{k > N} c_k^{> N'}, & \| \partial^n \| &= \sup_{k \ge n} c_k. && \text{(Chebyshev)}
\end{aligned}
```

For Chebyshev series, a column ``k > N`` reaches the rows of index at most ``N'``, and ``c_k = c_k^{\le N'} + c_k^{> N'}`` splits its norm between these rows and the others. For ``n = 1``,

```math
c_k^{\le N'} = k \, b_k \, \nu^{-k}, \qquad c_k^{> N'} = k \, (k - b_k) \, \nu^{-k}, \qquad b_k \bydef k - 2 \left\lceil \frac{k - \max(1, N)}{2} \right\rceil .
```

**Integral.**

```math
\begin{aligned}
N' &= N + 1, & F &= \nu, & C &= 0, & T &= \frac{\nu}{N+2}, & \| \mathcal{I} \| &= \nu, && \text{(Taylor)} \\
N' &= N, & F &= \frac{1}{\omega}, & C &= 0, & T &= \frac{1}{\omega (N+1)}, & \| \mathcal{I} \| &= \frac{1}{\omega}, && \text{(Fourier)} \\
N' &= N + 1, & F &= \nu, & C &= \frac{1}{2 \nu \max(N, 1)}, & T &= \max \Bigl( \frac{\nu}{2(N+2)}, \ \frac{\nu}{2(N+4)} + \frac{1}{2 \nu (N+2)} \Bigr), & \| \mathcal{I} \| &= \nu. && \text{(Chebyshev)}
\end{aligned}
```

**Condition.** The condition only fills the coefficient of index ``0``. With ``R_f \bydef \sup_{|k| \le N} r_k`` and ``R_t \bydef \sup_{|k| > N} r_k``, the factors of ``\mathcal{I}_x`` are ``F + R_f``, ``C + R_t``, ``T`` and ``\| \mathcal{I} \| + \max(R_f, R_t)``, where

```math
\begin{aligned}
R_f &= |x|, & R_t &= \frac{|x|}{N+2} \Bigl( \frac{|x|}{\nu} \Bigr)^{N+1}, && \text{(Taylor)} \\
R_f &= \frac{e^{\omega |\mathrm{Im} \, x|}}{\omega \nu}, & R_t &= \frac{1}{\omega (N+1)} \Bigl( \frac{e^{\omega |\mathrm{Im} \, x|}}{\nu} \Bigr)^{N+1}. && \text{(Fourier)}
\end{aligned}
```

For Chebyshev series, ``r_k`` is bounded with ``|T_j(x)| \le 1`` on ``[-1, 1]``, with ``T_j(\pm 1) = (\pm 1)^j``, and with ``|T_j(x)| \le \nu^j`` elsewhere in the ellipse.

**Several variables.** The operator is a product of operators ``A_i``, one per variable, with factors ``F_i``, ``C_i``, ``T_i``. A column in the tail is in the tail of at least one variable, hence

```math
F = \prod_i F_i, \qquad
C = \max_i \, C_i \prod_{l \ne i} \max(F_l, C_l), \qquad
T = \max_i \, (T_i + C_i) \prod_{l \ne i} \| A_l \|, \qquad
\| A \| = \prod_i \| A_i \| .
```

### Design choices

- **Space of the derivative.** The derivative of a sequence in ``\ell^1_\nu`` is returned in ``\ell^1_1``: the whole weight is spent, and no intermediate weight is offered.
- **Order of the result.** ``N'`` is the smallest order holding the image of every column ``|k| \le N``. This is why the finite error never enters the tail error.
- **Suprema.** Each supremum is the maximum of finitely many terms, computed with intervals. For Fourier series, all the terms up to ``\lceil K \rceil`` are computed. For Taylor and Chebyshev series, the terms are computed until one past ``K`` is verified to be smaller than the current maximum.
- **Zero error.** A factor multiplying a zero error is not computed. An exact sequence can thus be differentiated in any norm, and the point of a condition is only checked when the error is not zero.
- **Mean of a Fourier series.** ``\mathcal{I} e_0 = 0``: the integral of a Fourier series is the primitive of ``a - a_0``.
