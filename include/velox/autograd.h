// velox/autograd.h — functional reverse-mode autograd.
//
// Design philosophy (departure #2 from PyTorch):
//   • Autograd state is OUT of the Tensor type. A Tensor never knows whether
//     it's tracked. Differentiation is a property of the *graph* you build.
//   • Every differentiable op is declared with a pure VJP function. The VJP
//     takes (inputs, output, grad_output) and returns gradients for each
//     input. No mutable state, no hooks, no in-place subtleties.
//   • backward() is a single topological walk over the explicit DAG. There
//     is no per-Tensor tape; the DAG is owned by Var nodes only.
//
// Forward-mode (JVP) lives behind the same OpDef trait in Phase 1: each op
// will register both `vjp` and `jvp`. Forward and reverse share the same
// engine and the same graph — unlike PyTorch where `torch.func.jvp` is a
// separate path.
#pragma once

#include "tensor.h"
#include <functional>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <string>

namespace velox::ag {

struct Node;

// VJP signature: given the original inputs, the forward output, and the
// gradient flowing in from the output side, return one gradient per input.
using VjpFn = std::function<std::vector<Tensor>(
    const std::vector<Tensor>& inputs,
    const Tensor& output,
    const Tensor& grad_out)>;

struct Node {
    std::string op;
    std::vector<std::shared_ptr<Node>> parents;
    std::vector<Tensor> input_values;  // saved for VJP
    Tensor value;                       // forward output
    VjpFn vjp;                          // empty for leaves
    bool is_leaf = false;
    bool requires_grad = false;
    std::uint64_t id = 0;
};

class Var {
public:
    Var() = default;
    static Var leaf(Tensor t, bool requires_grad = true);
    static Var make(std::string op, std::vector<Var> inputs,
                    Tensor value, VjpFn vjp);

    const Tensor& value() const { return node_->value; }
    std::shared_ptr<Node> node() const { return node_; }
    bool requires_grad() const { return node_ && node_->requires_grad; }

    // Operator overloads (build DAG).
    Var operator+(const Var& other) const;
    Var operator-(const Var& other) const;
    Var operator*(const Var& other) const;

private:
    std::shared_ptr<Node> node_;
};

// Differentiable wrappers — these are the "user-facing" ops in autograd land.
Var matmul(const Var& a, const Var& b);
Var add(const Var& a, const Var& b);
Var mul(const Var& a, const Var& b);
Var relu(const Var& a);
Var sum(const Var& a);
Var mse_loss(const Var& pred, const Var& target);
Var log_softmax(const Var& a, int axis = -1);
// Targets are non-differentiable, so they're a plain Tensor (I64).
Var cross_entropy(const Var& logits, const Tensor& targets_i64);

// CNN building blocks.
Var conv2d(const Var& x, const Var& w, int stride = 1, int pad = 0);
Var max_pool2d(const Var& x, int kh, int kw, int sh = -1, int sw = -1);
Var avg_pool2d(const Var& x, int kh, int kw, int sh = -1, int sw = -1);

// Regularisation / normalisation.
// Dropout is a no-op when velox::is_training() == false.
Var dropout(const Var& x, float p, std::uint64_t seed);
Var layer_norm(const Var& x, const Var& gamma, const Var& beta, float eps = 1e-5f);

// Shape ops as differentiable identities.
Var reshape(const Var& x, const Shape& new_shape);
Var flatten(const Var& x, int start_dim = 1);

// Recurrent-network building blocks.
Var sigmoid(const Var& a);
Var tanh(const Var& a);
Var bmm(const Var& a, const Var& b);                       // [B,M,K] @ [B,K,N]
Var slice_last(const Var& x, i64 start, i64 end);          // x[..., start:end]

// Attention building blocks.
Var softmax(const Var& a, int axis = -1);   // last axis only in P0
Var transpose(const Var& x, int dim_a, int dim_b);
Var mul_scalar(const Var& a, float s);

// Walk the DAG rooted at `loss` (must be scalar), accumulate gradients
// w.r.t. each Var in `wrt`. Returns one Tensor per requested wrt, in order.
std::vector<Tensor> grad(const Var& loss, const std::vector<Var>& wrt);

// Higher-order: turn a scalar-valued function into its gradient function.
using ScalarFn = std::function<Var(const std::vector<Var>&)>;
std::function<std::vector<Tensor>(const std::vector<Tensor>&)>
grad_of(ScalarFn f, std::vector<bool> wrt_mask);

// Numerical gradient verification (central differences). Returns the
// maximum absolute element-wise error between analytical and numerical
// gradients across all inputs. A clean op should return < 1e-2 at eps=1e-3.
double check_grad(ScalarFn f, const std::vector<Tensor>& inputs,
                  double eps = 1e-3);

}  // namespace velox::ag
