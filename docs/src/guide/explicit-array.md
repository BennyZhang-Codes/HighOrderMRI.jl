# Explicit: Array

`HighOrderExplicitOp(...; implementation=:array)` selects Array evaluation.
This is the default implementation. `arrayType` chooses CPU or CUDA arrays.

A CPU explicit operator can be constructed with:

```julia
op = HighOrderExplicitOp(
    grid,
    kspha,
    times;
    fieldmap,
    csm,
    mask,
    k_nominal=kspha[2:4, :],
    nBlock=32,
    arrayType=Array,
)
```

Array-based CUDA execution is selected with:

```julia
using CUDA

op = HighOrderExplicitOp(
    grid,
    kspha,
    times;
    fieldmap,
    csm,
    mask,
    arrayType=CuArray,
)
```

`nBlock` requests a positive number of phase blocks, capped at the sample
count `N`. The operator makes `b = min(nBlock, N)` blocks of `N ÷ b`
samples each and one extra block for any remainder. When estimating peak
phase storage, use the larger of `N ÷ b` and `N % b`.

Supplying `kspha_dt` changes the forward action to the delay-derivative
product $Bx$ used by [`FindDelay`](/reference/find-delay). Only the
supplied dynamic coefficients are differentiated. The static field phase
uses the original ADC times. Both directions ignore `concomitant` in this
mode. The adjoint remains the ordinary encoding adjoint, so avoid
adjoint-based solves and normal products with this operator.

Array evaluation on CUDA still stages products through host memory.
The CUDA helpers can downcast Float64 input vectors internally.
For a Float64 explicit reference, use `arrayType=Array`.

Array execution does not retain a phase cache or
reuse a generated block across a separately requested forward and adjoint.
For GPU-resident CG with explicit phase reuse, see [GEMM and phase-reuse](/guide/explicit-gemm).

See the [Array API](/reference/explicit-array) for defaults and limitations.
