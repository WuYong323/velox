// examples/train_lstm.cpp — S4 milestone: character LM via BPTT.
//
// We train a single-layer LSTM (~3k parameters) to predict the next character
// in a periodic sequence over a 5-symbol vocabulary. Inputs are one-hot
// vectors; the model emits logits and is trained with cross-entropy summed
// over T=8 time steps.
//
// The LSTM cell is composed from atomic differentiable ops — there is NO
// custom `LSTMCell` C++ class. The functional autograd traces through the 8
// unrolled time steps and BPTT pops out for free. Compared to PyTorch's
// `nn.LSTM` (which lives in C++ as `LSTMCellImpl` with hand-written backward),
// this code is ~30 lines.
#include "velox/autograd.h"
#include "velox/memory.h"
#include "velox/optim.h"
#include "velox/ops.h"
#include "velox/tensor.h"

#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace velox;
using Var = velox::ag::Var;

struct LSTMParams { Var Wx, Wh, b, Wout, bout; };
struct LSTMState  { Var h, c; };

// One time-step. All gates share a single fused matmul; slice_last carves the
// pre-activations into the four [B,H] gate slabs. This is the same primitive
// kernel pattern used by cuDNN LSTM.
static LSTMState lstm_cell(const Var& x, const LSTMState& prev,
                            const LSTMParams& p, int H) {
    Var pre = ag::matmul(x, p.Wx) + ag::matmul(prev.h, p.Wh) + p.b;     // [B, 4H]
    Var i_g = ag::sigmoid(ag::slice_last(pre, 0 * H, 1 * H));
    Var f_g = ag::sigmoid(ag::slice_last(pre, 1 * H, 2 * H));
    Var g_g = ag::tanh(   ag::slice_last(pre, 2 * H, 3 * H));
    Var o_g = ag::sigmoid(ag::slice_last(pre, 3 * H, 4 * H));
    Var c   = f_g * prev.c + i_g * g_g;
    Var h   = o_g * ag::tanh(c);
    return {h, c};
}

int main() {
    constexpr int B = 16;
    constexpr int T = 8;
    constexpr int V = 5;          // vocab size
    constexpr int H = 16;         // hidden size
    constexpr int STEPS = 200;

    // --- persistent parameters ---
    optim::ParamMap params;
    params["Wx"]   = optim::xavier_uniform({V, 4 * H}, 1);
    params["Wh"]   = optim::xavier_uniform({H, 4 * H}, 2);
    params["b"]    = Tensor::zeros({4 * H}, DType::F32, /*persistent=*/true);
    params["Wout"] = optim::xavier_uniform({H, V}, 3);
    params["bout"] = Tensor::zeros({V}, DType::F32, /*persistent=*/true);
    // Forget-gate bias initialised to 1 — a tiny but standard trick that
    // keeps the cell from forgetting too aggressively early in training.
    {
        float* bptr = params["b"].data<float>();
        for (int i = 1 * H; i < 2 * H; ++i) bptr[i] = 1.0f;
    }

    optim::Adam opt(5e-3f);
    set_training(true);

    std::mt19937_64 rng(42);
    std::uniform_int_distribution<int> off_dist(0, V - 1);

    std::cout << "step,loss,acc\n";
    for (int step = 0; step < STEPS; ++step) {
        RegionScope region;

        // Generate a batch of periodic sequences with random phase.
        // Input at time t  : one-hot of  (offset + t)     mod V
        // Target at time t : the index   (offset + t + 1) mod V
        Tensor x_seq(Shape{T, B, V}, DType::F32);
        Tensor y_seq(Shape{T, B}, DType::I64);
        std::memset(x_seq.data<float>(), 0, x_seq.numel() * sizeof(float));
        for (int b = 0; b < B; ++b) {
            int off = off_dist(rng);
            for (int t = 0; t < T; ++t) {
                int ch_in  = (off + t)     % V;
                int ch_out = (off + t + 1) % V;
                x_seq.data<float>()[(t * B + b) * V + ch_in] = 1.0f;
                y_seq.data<std::int64_t>()[t * B + b] = ch_out;
            }
        }

        // Build leaf Vars once per step (each is reused across all T time steps).
        LSTMParams P{
            Var::leaf(params.at("Wx"),   true),
            Var::leaf(params.at("Wh"),   true),
            Var::leaf(params.at("b"),    true),
            Var::leaf(params.at("Wout"), true),
            Var::leaf(params.at("bout"), true),
        };
        LSTMState S{
            Var::leaf(Tensor::zeros({B, H}), false),
            Var::leaf(Tensor::zeros({B, H}), false),
        };

        // Unroll forward through time. The DAG depth is O(T) but the same leaf
        // Vars appear T times — grad() accumulates gradients across all uses.
        std::vector<Var> step_losses;
        int correct = 0;
        for (int t = 0; t < T; ++t) {
            Tensor x_t(Shape{B, V}, DType::F32);
            Tensor y_t(Shape{B},    DType::I64);
            std::memcpy(x_t.data<float>(),
                        x_seq.data<float>() + t * B * V,
                        B * V * sizeof(float));
            std::memcpy(y_t.data<std::int64_t>(),
                        y_seq.data<std::int64_t>() + t * B,
                        B * sizeof(std::int64_t));

            Var xv = Var::leaf(x_t, false);
            S = lstm_cell(xv, S, P, H);
            Var logits = ag::matmul(S.h, P.Wout) + P.bout;

            // Tally accuracy from logits.
            const float* L = logits.value().data<float>();
            const std::int64_t* Y = y_t.data<std::int64_t>();
            for (int b = 0; b < B; ++b) {
                int pred = 0; float best = L[b * V];
                for (int c = 1; c < V; ++c) {
                    if (L[b * V + c] > best) { best = L[b * V + c]; pred = c; }
                }
                if (pred == Y[b]) ++correct;
            }

            step_losses.push_back(ag::cross_entropy(logits, y_t));
        }

        // Sum per-step losses (DAG: left-leaning add chain — fine for T=8).
        Var total_loss = step_losses[0];
        for (int t = 1; t < T; ++t) total_loss = total_loss + step_losses[t];

        // Backprop through the entire unrolled DAG, in one topo walk.
        auto gs = ag::grad(total_loss, {P.Wx, P.Wh, P.b, P.Wout, P.bout});
        optim::GradMap grads;
        grads["Wx"]   = gs[0];
        grads["Wh"]   = gs[1];
        grads["b"]    = gs[2];
        grads["Wout"] = gs[3];
        grads["bout"] = gs[4];

        float loss_val = total_loss.value().data<float>()[0] / static_cast<float>(T);
        float acc      = static_cast<float>(correct) / static_cast<float>(T * B);
        opt.step(params, grads);

        if (step % 10 == 0 || step == STEPS - 1) {
            std::cout << step << "," << loss_val << "," << acc << "\n";
        }
    }
    return 0;
}
