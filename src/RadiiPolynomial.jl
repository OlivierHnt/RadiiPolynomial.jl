"""
    RadiiPolynomial

Library for computer-assisted proofs in dynamical systems.

Learn more: https://olivierhnt.github.io/RadiiPolynomial.jl
"""
module RadiiPolynomial

using Printf, Reexport
import LinearAlgebra, StaticArrays
@reexport using IntervalArithmetic





include("errors.jl")
    export VerificationFailure, AnalyticityError, ProofError

# Sequence spaces

import LinearAlgebra: ×
include("sequence_spaces/vector_spaces.jl")
    export VectorSpace, UndefSpace, ScalarSpace, SequenceSpace, BaseSpace,
        TensorSpace, ⊗, TensorIndices, Taylor, Fourier, Chebyshev,
        CartesianSpace, CartesianPower, CartesianProduct, ×,
        order, oforder, frequency, space, spaces, dimension, dimensions,
        indices, nspaces
include("sequence_spaces/symmetry.jl")
    export LatticeAut, Cocycle, GroupElement, Group, elements, SymmetricSpace, symmetry, desymmetrize,
        evensym, oddsym, d4sym
include("sequence_spaces/banach_spaces.jl")
    export Weight, IdentityWeight, GeometricWeight, AlgebraicWeight, BesselWeight, rate,
        BanachSpace, Ell1, ℓ¹, Ell2, ℓ², EllInf, ℓ∞, NormedCartesianSpace, weight





# Sequences

include("sequence_spaces/sequences/sequence.jl")
    export AbstractSequence, Sequence, coefficients, unpack, eachcomponent, component,
        conjugacy_symmetry!
include("sequence_spaces/sequences/decay.jl")
    export geometricweight, algebraicweight
include("sequence_spaces/sequences/infinite_sequence.jl")
    export InfiniteSequence, sequence_norm, finite_error, tail_error, total_error, banachspace
#- operations
include("sequence_spaces/sequences/fft.jl")
    export fft_size, grid_size, to_grid, to_grid!, to_coef, to_coef!
import LinearAlgebra: rmul!, lmul!, rdiv!, ldiv!
include("sequence_spaces/sequences/arithmetic.jl")
    export codomain, add!, radd!, ladd!, sub!, rsub!, lsub!, rmul!, lmul!,
        rdiv!, ldiv!
include("sequence_spaces/sequences/refinement.jl")
include("sequence_spaces/sequences/noise.jl")
    export polish!
#- nonlinearities
include("sequence_spaces/sequences/nonlinearities/grid.jl")
include("sequence_spaces/sequences/nonlinearities/convolution.jl")
    export set_conv_algorithm, mul_bar, pow_bar
include("sequence_spaces/sequences/nonlinearities/roots.jl")
include("sequence_spaces/sequences/nonlinearities/nonlinearity.jl")
include("sequence_spaces/sequences/nonlinearities/analyticity.jl")
include("sequence_spaces/sequences/nonlinearities/radius_search.jl")
include("sequence_spaces/sequences/nonlinearities/error_bound.jl")





# Linear operators

import LinearAlgebra: UniformScaling, I
include("sequence_spaces/linear_operators/linear_operator.jl")
    export AbstractLinearOperator, AbstractDiagonalOperator, AbstractFunctional,
        LinearOperator, domain, transpose, adjoint,
        Add, Negate, ComposedOperator, UniformScalingOperator
    export UniformScaling, I
include("sequence_spaces/linear_operators/projection.jl")
    export Projection, project, project!, recenter
#- operations
import LinearAlgebra: mul!
include("sequence_spaces/linear_operators/action.jl")
    export mul!
include("sequence_spaces/linear_operators/arithmetic.jl")
include("sequence_spaces/linear_operators/special_operators/special_operators.jl")





# Norms

import LinearAlgebra: norm, opnorm
include("sequence_spaces/norm.jl")
    export norm, opnorm
include("sequence_spaces/linear_operators/infinite_linear_operator.jl")
    export InfiniteLinearOperator, operator, domain_banachspace, codomain_banachspace





# Utilities

include("utilities.jl")





# Radii polynomial approach

include("rpa/interval_existence.jl")
    export interval_of_existence, set_of_radii
include("rpa/newton.jl")
    export newton, newton!
    export ConvergenceCriterion, ResidualTolCriterion, ResidualCriterion, StepCriterion, CombinedCriterion





# Deprecated functions

function EmptySpace()
    Base.depwarn("`EmptySpace()` is deprecated and will be removed in a future version, use `UndefSpace()` instead", :EmptySpace; force=true)
    return UndefSpace()
end
function ParameterSpace()
    Base.depwarn("`ParameterSpace()` is deprecated and will be removed in a future version, use `ScalarSpace()` instead", :ParameterSpace; force=true)
    return ScalarSpace()
end
function CosFourier(s)
    Base.depwarn("`CosFourier(s)` is deprecated and will be removed in a future version, use `evensym(s)` instead", :CosFourier; force=true)
    return evensym(s)
end
function CosFourier(K, freq)
    Base.depwarn("`CosFourier(K, freq)` is deprecated and will be removed in a future version, use `evensym(Fourier(K, freq))` instead", :CosFourier; force=true)
    return evensym(Fourier(K, freq))
end
function SinFourier(s)
    Base.depwarn("`SinFourier(s)` is deprecated and will be removed in a future version, use `oddsym(s)` instead", :SinFourier; force=true)
    return oddsym(s)
end
function SinFourier(K, freq)
    Base.depwarn("`SinFourier(K, freq)` is deprecated and will be removed in a future version, use `oddsym(Fourier(K, freq))` instead", :SinFourier; force=true)
    return oddsym(Fourier(K, freq))
end
function to_seq(args...)
    Base.depwarn("`to_seq` is deprecated and will be removed in a future version, use `to_coef` instead", :to_seq; force=true)
    return to_coef(args...)
end
function to_seq!(args...)
    Base.depwarn("`to_seq!` is deprecated and will be removed in a future version, use `to_coef!` instead", :to_seq!; force=true)
    return to_coef!(args...)
end
function sequence_error(a)
    Base.depwarn("`sequence_error` is deprecated and will be removed in a future version, use `total_error` instead", :sequence_error; force=true)
    return total_error(a)
end
function CoefAction(args...)
    Base.depwarn("`CoefAction` is deprecated and will be removed in a future version, use `Cocycle` instead", :CoefAction; force=true)
    return Cocycle(args...)
end
function IndexAction(args...)
    Base.depwarn("`IndexAction` is deprecated and will be removed in a future version, use `LatticeAut` instead", :IndexAction; force=true)
    return LatticeAut(args...)
end

    export EmptySpace, ParameterSpace, CosFourier, SinFourier, to_seq, to_seq!, sequence_error, CoefAction, IndexAction

end
