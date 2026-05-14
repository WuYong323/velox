# Velox — Phase 0+ (S1–S6 milestones complete)

Velox is a from-scratch deep-learning library targeting workflows that are
faster, more debuggable, and easier to deploy than PyTorch. This repository
contains a functional, fully-tested CPU prototype with end-to-end training of
the four canonical model families: MLP, CNN, RNN/LSTM, Transformer.

## Status snapshot

- **72 tests, 0 failures** — every differentiable op has a numerical
  gradient-check that runs in CI.
- **4 trained models** in `examples/`, each from scratch in well under a second.
- **Single C++17 codebase**, builds with g++ / clang / MSVC, no third-party
  runtime deps.

## What's in the box

### Core abstractions

| Component | Purpose |
|---|---|
| `LayoutDescriptor` (`layout.h`) | Layout-as-IR; permute/reshape are zero-copy IR rewrites. |
| `Region` + `SlabPool` (`memory.h`) | Per-step bump-arena for activations + size-classed slab pool for params. No fragmentation by construction. |
| `Tensor` (`tensor.h`) | Single value type. No Parameter/Buffer/Variable split. |
| `Var` + `grad()` (`autograd.h`) | Functional VJP. Backward is a graph rewrite, not a tape replay. |
| `optim::Adam` / `SGD` (`optim.h`) | Standard optimizers with persistent state. |
| `io::save_params` / `load_params` (`io.h`) | `.vlx` checkpoint format. |

### Differentiable ops

All ops have analytical VJPs validated by central-difference grad-check.

- **Elementwise (broadcasted)**: add, sub, mul, neg, exp, log, relu, sigmoid, tanh, mul_scalar
- **Reductions**: sum, mean, sum_axis, mean_axis
- **Linear algebra**: matmul (cache-blocked, ~10× over naive), bmm, transpose
- **Conv & pool**: conv2d + backward, max_pool2d + backward, avg_pool2d + backward
- **Normalisation & regularisation**: layer_norm + backward, dropout (train/eval aware)
- **Shape ops**: reshape, flatten, slice_last, broadcast_to, sum_to
- **NN losses**: softmax / log_softmax, nll_loss, cross_entropy (fused VJP), mse_loss

### Trained models (`examples/`)

| Example | Architecture | Task | Steps | Final loss | Final acc | Wall-clock |
|---|---|---|---|---|---|---|
| `train_mlp` | 2-layer MLP, ~0.2k floats | Synthetic regression | 200 | 0.087 | — | <1s |
| `train_lenet` | mini-LeNet, ~9k params | Synthetic MNIST templates | 80 | 0.053 | 100% | 0.7s |
| `train_lstm` | 1-layer LSTM (fused gates + slice_last), ~3k params | Periodic char-LM, T=8 | 200 | 0.027 | 100% | 0.5s |
| `train_transformer` | 1-layer 2-head Transformer (pre-norm + residual + FFN), ~4k params | Periodic char-LM, T=8 | 200 | 0.0004 | 100% | 0.4s |

The LSTM cell and the multi-head attention block are each **about 30 lines** of
plain C++; the autograd traces through them with no special cases — there is
no `LSTMCell` or `MultiHeadAttention` class in the velox core.

### Checkpoint format (`.vlx`)

A tiny binary format that stores a `ParamMap` as `(magic, version, n_tensors)`
followed by `(name, dtype, rank, shape, raw bytes)` per tensor. This is the
prototype seed of the larger ".vlx single-binary deployment" design (training
weights + IR + minimal runtime in one signed file). Phase 0 covers only the
weights portion.

```cpp
velox::io::save_params(params, "model.vlx");
auto loaded = velox::io::load_params("model.vlx");
// inference with `loaded` is bit-exact identical to inference with `params`
```

## Build & run

```sh
cmake -B build -G Ninja        # or: -G "Unix Makefiles"
cmake --build build -j

./build/velox_tests             # 72 tests
./build/bench_matmul            # naive vs cache-blocked matmul (~10×)
./build/train_mlp               # 200-step regression + checkpoint demo
./build/train_lenet             # 80-step CNN on synthetic MNIST
./build/train_lstm              # 200-step LSTM with BPTT
./build/train_transformer       # 200-step 1-layer Transformer
```

Works with MSVC 2022, Clang >= 13, GCC >= 11. C++17. CPU-only in Phase 0.

## Departures from PyTorch worth calling out

| PyTorch | Velox Phase 0+ |
|---|---|
| `Tensor` + `Parameter` + `Buffer` | single `Tensor` |
| Tape on the tensor object | explicit DAG of pure VJP closures |
| Caching allocator with fragmentation | Region-Arena bulk free + persistent slab pool |
| `Tensor.contiguous()` after every permute | LayoutDescriptor IR rewrite |
| `requires_grad` flag on tensors | explicit `Var::leaf(t, true)` |
| `nn.Module` mutable state machine | params are an explicit `ParamMap` PyTree |
| `model.train()` / `model.eval()` | thread-local `set_training()` flag |
| Custom op needs `TORCH_LIBRARY` + Meta kernel + autograd Function + binding | one `Var::make("name", {parents}, value, vjp)` call |
| `nn.LSTMCell` / `nn.MultiheadAttention` are C++ classes with hand-written backward | composed from atomic ops, ~30 lines each, autograd traces through |
| ONNX export → TensorRT → mobile = three rewrites | `.vlx` is the same artifact through training and inference |

## What's *not* here yet (Phase 1+)

- CUDA / Metal backends
- VeloxIR + JIT (MLIR pipeline)
- Python frontend with named-shape types
- SPMD distributed training
- AOT compilation to native binary / WASM
- Full op coverage (e.g., batch norm, conv3d, transposed conv, multinomial, …)
- Half-precision and bf16

## Lifetime note

Region-allocated tensors share lifetime with the enclosing `RegionScope`.
Do not store them outside that scope. Persistent tensors (parameters,
optimizer state, checkpoint-loaded weights) are explicitly allocated via the
slab pool and are unaffected.
