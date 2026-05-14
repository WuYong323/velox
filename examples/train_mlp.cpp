// examples/train_mlp.cpp — Phase 0 end-to-end training milestone.
//
// Trains a 2-layer MLP to regress a fixed linear teacher
//     y = x @ T     (T is random fixed,  x ~ N(0,1),  shapes [B,8]→[B,4])
// using Adam. Loss should drop from O(few) to under 1e-3 in ~200 steps.
//
// The point of this file is to demonstrate three things working together:
//   1. Region-Arena per-step lifetime (each iteration is its own RegionScope)
//   2. Persistent params + Adam state surviving across steps
//   3. The functional autograd handles a real training graph including
//      broadcasted bias-add.
#include "velox/autograd.h"
#include "velox/io.h"
#include "velox/memory.h"
#include "velox/optim.h"
#include "velox/ops.h"
#include "velox/tensor.h"

#include <cmath>
#include <iostream>
#include <vector>

using namespace velox;
using velox::ag::Var;

// Forward pass — pure function of (params, x).
static Var mlp_forward(const optim::ParamMap& p, const Var& x) {
    Var W1 = Var::leaf(p.at("W1"), true);
    Var b1 = Var::leaf(p.at("b1"), true);
    Var W2 = Var::leaf(p.at("W2"), true);
    Var b2 = Var::leaf(p.at("b2"), true);
    Var h  = ag::relu(ag::matmul(x, W1) + b1);
    return ag::matmul(h, W2) + b2;
}

int main() {
    constexpr int B = 32, D_IN = 8, D_HID = 16, D_OUT = 4;
    constexpr int STEPS = 200;

    // ---- persistent state: params + teacher + optimizer ----
    optim::ParamMap params;
    params["W1"] = optim::xavier_uniform({D_IN,  D_HID}, 1);
    params["b1"] = Tensor::zeros({D_HID}, DType::F32, /*persistent=*/true);
    params["W2"] = optim::xavier_uniform({D_HID, D_OUT}, 2);
    params["b2"] = Tensor::zeros({D_OUT}, DType::F32, /*persistent=*/true);

    Tensor T = Tensor::randn({D_IN, D_OUT}, 999, DType::F32, /*persistent=*/true);
    optim::Adam opt(1e-2f);

    std::cout << "step,loss\n";
    for (int step = 0; step < STEPS; ++step) {
        RegionScope region;  // per-step arena: transient tensors freed at end

        Tensor x      = Tensor::randn({B, D_IN}, static_cast<std::uint64_t>(step) + 1000);
        Tensor y_true = ops::matmul(x, T);

        // --- forward + autograd backward ---
        Var x_v  = Var::leaf(x, false);
        Var y_v  = Var::leaf(y_true, false);
        Var pred = mlp_forward(params, x_v);
        Var loss = ag::mse_loss(pred, y_v);

        // Capture leaf Vars for the params to extract gradients by id.
        Var W1 = Var::leaf(params.at("W1"), true);
        Var b1 = Var::leaf(params.at("b1"), true);
        Var W2 = Var::leaf(params.at("W2"), true);
        Var b2 = Var::leaf(params.at("b2"), true);
        // Recompute with these leaves so grad() can target them. (Phase 0
        // doesn't expose grad-by-name; we rebuild the small graph.)
        Var pred2 = ag::matmul(ag::relu(ag::matmul(x_v, W1) + b1), W2) + b2;
        Var loss2 = ag::mse_loss(pred2, y_v);
        auto gs = ag::grad(loss2, {W1, b1, W2, b2});

        optim::GradMap grads;
        grads["W1"] = gs[0];
        grads["b1"] = gs[1];
        grads["W2"] = gs[2];
        grads["b2"] = gs[3];

        float loss_val = loss.value().data<float>()[0];
        opt.step(params, grads);  // params updated (persistent), grads released with region

        if (step % 10 == 0 || step == STEPS - 1) {
            std::cout << step << "," << loss_val << "\n";
        }
    }

    // ---- S6: checkpoint save -> reload -> verify identical inference ----
    velox::io::save_params(params, "mlp.vlx");
    std::cout << "\nsaved checkpoint to mlp.vlx (";
    {
        // crude byte-count for the reader's sake
        std::int64_t total_floats = 0;
        for (auto& kv : params) total_floats += kv.second.numel();
        std::cout << total_floats << " floats)\n";
    }

    auto loaded = velox::io::load_params("mlp.vlx");

    auto eval_loss = [&](const optim::ParamMap& pp) -> float {
        RegionScope rs;
        Tensor xs = Tensor::randn({4, D_IN}, 0xDEADBEEFu);
        Tensor ys = ops::matmul(xs, T);
        Var x  = Var::leaf(xs, false);
        Var y  = Var::leaf(ys, false);
        Var W1 = Var::leaf(pp.at("W1"), false);
        Var b1 = Var::leaf(pp.at("b1"), false);
        Var W2 = Var::leaf(pp.at("W2"), false);
        Var b2 = Var::leaf(pp.at("b2"), false);
        Var h    = ag::relu(ag::matmul(x, W1) + b1);
        Var pred = ag::matmul(h, W2) + b2;
        return ag::mse_loss(pred, y).value().data<float>()[0];
    };
    float l_orig = eval_loss(params);
    float l_load = eval_loss(loaded);
    std::cout << "test loss [original params]: " << l_orig << "\n";
    std::cout << "test loss [loaded   params]: " << l_load << "\n";
    std::cout << "match: " << (std::abs(l_orig - l_load) < 1e-6 ? "YES" : "NO")
              << "\n";
    return 0;
}
