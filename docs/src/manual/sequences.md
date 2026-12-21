# Sequences

Sequences, with or without error, and the functions of a sequence. See [Build sequences](@ref), [Carry an error on a sequence](@ref), [Multiply sequences](@ref), [Apply an analytic function](@ref) and [Divide and take roots](@ref).

```@meta
CollapsedDocStrings = true
```

```@autodocs
Modules = [RadiiPolynomial]
Private = false
Pages   = ["sequence_spaces/sequences/sequence.jl",
    "sequence_spaces/sequences/decay.jl",
    "sequence_spaces/sequences/noise.jl",
    "sequence_spaces/sequences/infinite_sequence.jl",
    "sequence_spaces/sequences/nonlinearities/convolution.jl",
    "sequence_spaces/sequences/nonlinearities/nonlinearity.jl",
    "sequence_spaces/sequences/fft.jl",
    "errors.jl"]
```

```@docs
*(::Sequence{<:SequenceSpace}, ::Sequence{<:SequenceSpace})
^(::Sequence{<:SequenceSpace}, ::Integer)
```
