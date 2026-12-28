# Resource lifecycle

Resident Explicit operators own CUDA workspaces and optional phase caches.
CUDA LowRank operators can own channel, readout or rank workers, or a
batched single-GPU backend. Call `close(op)` after the last use of the
operator and its derived normals.

## `close`

```julia
close(op)
```

For resident `HighOrderExplicitOp`, `close` synchronizes and releases its workspaces, phase caches, and multi-GPU workers. Derived normals share those resources and must no longer be used. Call it explicitly after `recon_HOOp`.

Array execution and the host-vector CUDA backend have no persistent worker
backend to shut down. For both, `close` is a no-op. Their captured model
arrays and any legacy CUDA workspaces remain referenced until the operator
and any derived views are dropped.

For `HighOrderLowRankOp`, this releases the owned execution backend and
the source operator's streaming/regeneration queue when present. Stored
factors and other operator arrays remain owned until their references are
dropped. To release only the owned normal backend, use:

```julia
release_highorder_normal_backend!(op)
```

`recon_HOOp` releases the LowRank owned normal backend by default,
unless `release_backend=false` is requested. Call `close(op)` after the final
use to also close a per-readout source queue. The wrapper does not close
resident explicit operators.

## Backend ownership and reuse

Rank mode and [local coil storage](/guide/multi-gpu#local-coil-storage)
usually initialize on the first forward, adjoint or normal request.
Fixed-rank Weighted CUR with Packed24 and a
[pruned rank schedule](/guide/multi-gpu#pruned-fft-on-rank-workers) can
start workers during construction. Other channel and readout modes and
batched single-GPU execution initialize on the first normal request.
Close the parent even if it was never applied. Closing a derived low-rank
normal view alone does not stop the parent's workers.

With four-coil rank scheduling, `close(op)` releases the batched FFT grids,
interpolation tables and transfer buffers on their owning devices. Closing
the same operator twice is safe. If setup fails, each worker releases its
unfinished uploads. The constructor also closes any unused plans, even if
cleanup on another device fails. It reports the original setup error.

Backend release retains the parent's factor arrays. In rank mode and with local coil storage the complete
factor masters remain in host RAM while referenced. A later use of the parent
can recreate its backend and required streaming/regeneration queue lazily;
obtain a fresh normal view after release.

An owned normal backend (`:channel`, `:readout`, `:rank`, or batched `:single`)
caches its weights. Standard `:single` execution keeps its existing uncached
path. Before requesting different normal weights, release the owned backend
and construct a new normal view. A direct
`normalOperator(op, D)` call expects the already squared, real nonnegative
diagonal of $W^H W$; `recon_HOOp` accepts raw sample weights and applies them
to data and encoding. See [Weighting and cleanup](/guide/multi-gpu#resource-lifecycle).

## Replace an operator

`@rebuild_HOOp` closes the previous value, clears its binding and runs garbage
collection before evaluating the new constructor. Other references to that
operator can still keep arrays alive. If the constructor fails, the old
operator has already been released; the macro is not a rollback mechanism.

<!--@include: ../../.generated/api/rebuild-hoop.md-->

## Release only the owned backend {#release-only-the-distributed-backend}

<!--@include: ../../.generated/api/release-highorder-normal-backend.md-->

CUDA.jl may retain released capacity in reusable memory pools. A high reserved
memory value alone does not prove that an operator still owns live arrays.
Construction-time allocation failures are a separate cleanup boundary: the
current code does not establish complete recovery at every allocation site.
See [multi-GPU lifecycle](/guide/multi-gpu#resource-lifecycle).
