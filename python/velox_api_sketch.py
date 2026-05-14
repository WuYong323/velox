"""Velox API sketch — Phase 0+ Python frontend philosophy.

NOTE: This file is NOT runnable in Phase 0. Phase 0 ships the C++ core only.
It is a *design document in code form* — the canonical reference for what the
Python frontend will look like once the pybind11 layer lands in Phase 1.

The point is to show readers (especially anyone coming from PyTorch) the five
ergonomic shifts Velox makes:

  1. Functional model definition. A model is `forward(params, x)`. Parameters
     are an explicit PyTree the user passes around. No `nn.Module` mutable
     state, no `self.training` global, no `load_state_dict` name-matching.

  2. Named-shape types. `Array[f32, "B C H W"]` is a Python type. Shape
     mismatches raise at trace time, before any cycles run. IDEs can read
     the annotations and provide completion / refactor support.

  3. Single Array type. No Tensor / Parameter / Buffer / Variable split.

  4. Functional autograd. `grad`, `jvp`, `vjp` are graph transformations:
     they take a function, return a function. The same trace runs eager
     or compiled (no torch.compile / Dynamo divergence).

  5. SPMD by annotation. Sharding is declared on shape labels:
     `Array[f32, "B/dp D"]` — the compiler inserts collectives.
"""
from __future__ import annotations
from typing import Callable, Any

# --- 1. Array type with shape and device as part of the type --------------

class Array:
    """velox.Array[f32, "B C H W", cuda:0]

    A single value type. Whether the array participates in autograd is decided
    by the *function* it's passed into (grad/jvp/vjp transform), not by a
    `requires_grad` flag on the value.
    """


def f32(shape: str, device: str = "cpu") -> type: ...
def i32(shape: str, device: str = "cpu") -> type: ...


# --- 2. Functional model: parameters are an explicit PyTree ---------------

def linear_init(in_d: int, out_d: int, key: int) -> dict:
    return {
        "w": Array.randn((in_d, out_d), key=key),
        "b": Array.zeros((out_d,)),
    }


def linear(params: dict, x: f32("B I")) -> f32("B O"):
    return x @ params["w"] + params["b"]


def mlp_init(sizes: list[int], key: int) -> list[dict]:
    return [linear_init(a, b, key + i)
            for i, (a, b) in enumerate(zip(sizes, sizes[1:]))]


def mlp(params: list[dict], x: f32("B I")) -> f32("B O"):
    h = x
    for i, layer in enumerate(params):
        h = linear(layer, h)
        if i < len(params) - 1:
            h = velox.relu(h)
    return h


# --- 3. Functional autograd: grad is a higher-order transform -------------

import velox  # placeholder import — exists in Phase 1

def loss_fn(params, x, y):
    pred = mlp(params, x)
    return velox.mean((pred - y) ** 2)

# `value_and_grad` returns a new function that yields (loss, grads).
# `wrt="params"` selects the leaf PyTree by name, no `requires_grad` flag.
grad_fn = velox.value_and_grad(loss_fn, wrt="params")


# --- 4. JIT: lazy-by-default, eager-by-debug -------------------------------

@velox.jit
def step(params, opt_state, x, y):
    loss, grads = grad_fn(params, x, y)
    new_params, new_opt_state = velox.optim.adam_apply(opt_state, params, grads)
    return loss, new_params, new_opt_state

# Same code runs eagerly when needed (debugger / data-dependent control flow):
#    with velox.eager(): step(...)
# No graph break, no separate code path. Eager just sets the barrier
# frequency to 1 op.


# --- 5. SPMD by annotation -------------------------------------------------

@velox.spmd(mesh={"dp": 4, "tp": 2})
def step_spmd(params, x: f32("B/dp D"), y: f32("B/dp K")):
    """`B/dp` = sharded along the data-parallel axis.
       `D/tp` (on params) = sharded along the tensor-parallel axis.
    The compiler inserts AllReduce / AllGather / ReduceScatter as required;
    one decorator covers DP, TP, PP, EP. Mismatches fail at trace time."""
    return step(params, None, x, y)


# --- 6. Single-binary deployment ------------------------------------------

def export_for_prod(params, example_x) -> None:
    """Write a .vlx file containing weights + VeloxIR + minimal runtime.
    Same IR is used in training; inference framework is NOT a separate
    project. AOT compile via `velox.aot.compile_native('model.vlx')`."""
    velox.aot.save_vlx("model.vlx", mlp, params, example_x,
                       sign_key="ed25519:...")

# Inference is one line:
#     runtime = velox.load_vlx("model.vlx")
#     y = runtime(x)
