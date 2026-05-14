// examples/train_lenet.cpp — S3 milestone: train a CNN end-to-end.
//
// Architecture (mini-LeNet, ~9k params total):
//   conv1: 1 -> 4, 5x5 (no pad)          [N,1,28,28] -> [N,4,24,24]
//   max_pool 2x2                                       -> [N,4,12,12]
//   conv2: 4 -> 8, 5x5                                 -> [N,8,8,8]
//   max_pool 2x2                                       -> [N,8,4,4]
//   flatten                                            -> [N,128]
//   fc1: 128 -> 32  + ReLU
//   fc2: 32  -> 10  (logits)
//   cross-entropy
//
// Synthetic data: 10 fixed Gaussian "templates" (one per class). Each
// training sample = template[class] + N(0, sigma). The CNN should be able
// to drive accuracy well above 90% within ~50 steps.
#include "velox/autograd.h"
#include "velox/memory.h"
#include "velox/optim.h"
#include "velox/ops.h"
#include "velox/tensor.h"

#include <cmath>
#include <iostream>
#include <random>
#include <vector>

using namespace velox;
using Var = velox::ag::Var;

int main() {
    constexpr int B = 16;        // batch size
    constexpr int STEPS = 80;
    constexpr int N_CLASS = 10;

    // ---- persistent params ----
    optim::ParamMap params;
    params["conv1.w"] = optim::kaiming_normal({4, 1, 5, 5}, 1);
    params["conv2.w"] = optim::kaiming_normal({8, 4, 5, 5}, 2);
    params["fc1.w"]   = optim::xavier_uniform({128, 32}, 3);
    params["fc1.b"]   = Tensor::zeros({32}, DType::F32, /*persistent=*/true);
    params["fc2.w"]   = optim::xavier_uniform({32, 10}, 4);
    params["fc2.b"]   = Tensor::zeros({10}, DType::F32, /*persistent=*/true);

    // ---- fixed teacher templates ----
    std::vector<Tensor> templates;
    templates.reserve(N_CLASS);
    for (int c = 0; c < N_CLASS; ++c) {
        templates.push_back(Tensor::randn({1, 28, 28},
                            static_cast<std::uint64_t>(9000 + c),
                            DType::F32, /*persistent=*/true));
    }

    optim::Adam opt(1e-3f);
    std::mt19937_64 rng(42);
    std::uniform_int_distribution<int> class_dist(0, N_CLASS - 1);
    std::normal_distribution<float> noise(0.0f, 0.3f);

    set_training(true);
    std::cout << "step,loss,acc\n";

    for (int step = 0; step < STEPS; ++step) {
        RegionScope region;

        // --- build a minibatch on the heap region ---
        Tensor x(Shape{B, 1, 28, 28}, DType::F32);
        Tensor t(Shape{B}, DType::I64);
        std::int64_t* tdata = t.data<std::int64_t>();
        float* xdata = x.data<float>();
        for (int i = 0; i < B; ++i) {
            int c = class_dist(rng);
            tdata[i] = c;
            const float* tpl = templates[c].data<float>();
            float* dst = xdata + i * 28 * 28;
            for (int k = 0; k < 28 * 28; ++k) dst[k] = tpl[k] + noise(rng);
        }

        // --- fresh leaf Vars for this step's DAG ---
        Var W1   = Var::leaf(params.at("conv1.w"), true);
        Var W2   = Var::leaf(params.at("conv2.w"), true);
        Var fcW1 = Var::leaf(params.at("fc1.w"),   true);
        Var fcb1 = Var::leaf(params.at("fc1.b"),   true);
        Var fcW2 = Var::leaf(params.at("fc2.w"),   true);
        Var fcb2 = Var::leaf(params.at("fc2.b"),   true);
        Var xv   = Var::leaf(x, /*requires_grad=*/false);

        // --- forward ---
        Var h = ag::relu(ag::conv2d(xv, W1, 1, 0));
        h = ag::max_pool2d(h, 2, 2);
        h = ag::relu(ag::conv2d(h, W2, 1, 0));
        h = ag::max_pool2d(h, 2, 2);
        h = ag::flatten(h, 1);
        h = ag::relu(ag::matmul(h, fcW1) + fcb1);
        Var logits = ag::matmul(h, fcW2) + fcb2;
        Var loss = ag::cross_entropy(logits, t);

        // --- accuracy ---
        int correct = 0;
        const float* L = logits.value().data<float>();
        for (int i = 0; i < B; ++i) {
            int pred = 0;
            float best = L[i * 10];
            for (int c = 1; c < 10; ++c) {
                if (L[i * 10 + c] > best) { best = L[i * 10 + c]; pred = c; }
            }
            if (pred == tdata[i]) ++correct;
        }
        float acc = static_cast<float>(correct) / B;

        // --- backward + update ---
        auto gs = ag::grad(loss, {W1, W2, fcW1, fcb1, fcW2, fcb2});
        optim::GradMap grads;
        grads["conv1.w"] = gs[0];
        grads["conv2.w"] = gs[1];
        grads["fc1.w"]   = gs[2];
        grads["fc1.b"]   = gs[3];
        grads["fc2.w"]   = gs[4];
        grads["fc2.b"]   = gs[5];

        float loss_val = loss.value().data<float>()[0];
        opt.step(params, grads);

        if (step % 5 == 0 || step == STEPS - 1) {
            std::cout << step << "," << loss_val << "," << acc << "\n";
        }
    }
    return 0;
}
