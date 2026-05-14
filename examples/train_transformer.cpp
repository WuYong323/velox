// examples/train_transformer.cpp — S5 milestone: 1-layer Transformer block.
//
// A complete Transformer block (multi-head causal self-attention + FFN with
// pre-norm and residuals) composed purely from atomic differentiable ops.
// There is no MultiHeadAttention or TransformerBlock class anywhere in the
// velox core — it's all in this file, ~150 lines, fully traced through the
// functional autograd.
//
// Architecture:
//   embed:  one-hot[V] -> linear[V→D]  +  sinusoidal-PE[T, D]
//   block:  LN -> MHA(causal) -> +residual -> LN -> FFN -> +residual
//   head:   linear[D→V]
//   loss:   cross_entropy across all positions
//
// Dimensions used:  D = 16, H = 2 heads, D_h = 8, T = 8, V = 5.
#include "velox/autograd.h"
#include "velox/memory.h"
#include "velox/optim.h"
#include "velox/ops.h"
#include "velox/tensor.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace velox;
using Var = velox::ag::Var;

// Linear over [B, T, D_in] with broadcasted bias.
// Reshape collapses (B, T) into a single matmul row dimension.
static Var linear_3d(const Var& x, const Var& W, const Var& b) {
    const auto& xs = x.value().shape();
    i64 B = xs[0], T = xs[1], Din = xs[2];
    i64 Dout = W.value().shape()[1];
    Var x2 = ag::reshape(x, {B * T, Din});
    Var y2 = ag::matmul(x2, W) + b;
    return ag::reshape(y2, {B, T, Dout});
}
static Var linear_3d_nobias(const Var& x, const Var& W) {
    const auto& xs = x.value().shape();
    i64 B = xs[0], T = xs[1], Din = xs[2];
    i64 Dout = W.value().shape()[1];
    Var x2 = ag::reshape(x, {B * T, Din});
    Var y2 = ag::matmul(x2, W);
    return ag::reshape(y2, {B, T, Dout});
}

// Multi-head self-attention. x : [B, T, D]. Returns [B, T, D].
static Var multi_head_attention(
    const Var& x, const Var& Wq, const Var& Wk, const Var& Wv, const Var& Wo,
    const Var& mask, int H, int D_h) {

    const auto& xs = x.value().shape();
    i64 B = xs[0], T = xs[1], D = xs[2];

    Var Q = linear_3d_nobias(x, Wq);
    Var K = linear_3d_nobias(x, Wk);
    Var V = linear_3d_nobias(x, Wv);

    // [B, T, D] -> [B, T, H, D_h] -> transpose -> [B, H, T, D_h] -> [B*H, T, D_h]
    auto split_heads = [&](const Var& v) -> Var {
        Var r = ag::reshape(v, {B, T, (i64)H, (i64)D_h});
        Var t = ag::transpose(r, 1, 2);
        return ag::reshape(t, {B * H, T, (i64)D_h});
    };
    Q = split_heads(Q);
    K = split_heads(K);
    V = split_heads(V);

    float scale = 1.0f / std::sqrt(static_cast<float>(D_h));
    Var Kt     = ag::transpose(K, 1, 2);             // [B*H, D_h, T]
    Var scores = ag::mul_scalar(ag::bmm(Q, Kt), scale);   // [B*H, T, T]
    Var masked = scores + mask;                            // broadcast over leading
    Var w      = ag::softmax(masked, -1);
    Var ah     = ag::bmm(w, V);                            // [B*H, T, D_h]

    // Merge heads: [B*H, T, D_h] -> [B, H, T, D_h] -> transpose -> [B, T, D]
    Var m1 = ag::reshape(ah, {B, (i64)H, T, (i64)D_h});
    Var m2 = ag::transpose(m1, 1, 2);                       // [B, T, H, D_h]
    Var m3 = ag::reshape(m2, {B, T, D});

    return linear_3d_nobias(m3, Wo);
}

// Sinusoidal positional encoding (persistent — no params).
static Tensor sinusoidal_pe(int T, int D) {
    Tensor pe({T, D}, DType::F32, /*persistent=*/true);
    float* p = pe.data<float>();
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < D; ++i) {
            int pair = i / 2;
            float freq = std::pow(10000.0f, -2.0f * pair / static_cast<float>(D));
            float arg  = t * freq;
            p[t * D + i] = (i % 2 == 0) ? std::sin(arg) : std::cos(arg);
        }
    }
    return pe;
}

static Tensor causal_mask(int T) {
    Tensor m = Tensor::zeros({T, T}, DType::F32, /*persistent=*/true);
    float* p = m.data<float>();
    for (int i = 0; i < T; ++i)
        for (int j = 0; j < T; ++j)
            if (j > i) p[i * T + j] = -1e9f;
    return m;
}

int main() {
    constexpr int B = 8;
    constexpr int T = 8;
    constexpr int V = 5;
    constexpr int H = 2;
    constexpr int D_h = 8;
    constexpr int D = H * D_h;       // 16
    constexpr int D_ff = 4 * D;
    constexpr int STEPS = 200;

    // --- params ---
    optim::ParamMap p;
    p["emb.W"]    = optim::xavier_uniform({V, D}, 1);
    p["attn.Wq"]  = optim::xavier_uniform({D, D}, 10);
    p["attn.Wk"]  = optim::xavier_uniform({D, D}, 11);
    p["attn.Wv"]  = optim::xavier_uniform({D, D}, 12);
    p["attn.Wo"]  = optim::xavier_uniform({D, D}, 13);
    p["ln1.g"]    = Tensor::full({D}, 1.0, DType::F32, true);
    p["ln1.b"]    = Tensor::zeros({D}, DType::F32, true);
    p["ln2.g"]    = Tensor::full({D}, 1.0, DType::F32, true);
    p["ln2.b"]    = Tensor::zeros({D}, DType::F32, true);
    p["ff.W1"]    = optim::xavier_uniform({D, D_ff}, 20);
    p["ff.b1"]    = Tensor::zeros({D_ff}, DType::F32, true);
    p["ff.W2"]    = optim::xavier_uniform({D_ff, D}, 21);
    p["ff.b2"]    = Tensor::zeros({D}, DType::F32, true);
    p["out.W"]    = optim::xavier_uniform({D, V}, 30);
    p["out.b"]    = Tensor::zeros({V}, DType::F32, true);

    Tensor pe   = sinusoidal_pe(T, D);
    Tensor mask = causal_mask(T);

    optim::Adam opt(3e-3f);
    set_training(true);

    std::mt19937_64 rng(42);
    std::uniform_int_distribution<int> off_dist(0, V - 1);

    const std::vector<std::string> names = {
        "emb.W", "attn.Wq", "attn.Wk", "attn.Wv", "attn.Wo",
        "ln1.g", "ln1.b", "ln2.g", "ln2.b",
        "ff.W1", "ff.b1", "ff.W2", "ff.b2",
        "out.W", "out.b"
    };

    std::cout << "step,loss,acc\n";
    for (int step = 0; step < STEPS; ++step) {
        RegionScope region;

        // Periodic next-char task (same as LSTM example so curves are comparable).
        Tensor x_onehot(Shape{B, T, V}, DType::F32);
        Tensor y_flat(Shape{B * T}, DType::I64);
        std::memset(x_onehot.data<float>(), 0, x_onehot.numel() * sizeof(float));
        for (int b = 0; b < B; ++b) {
            int off = off_dist(rng);
            for (int t = 0; t < T; ++t) {
                int in  = (off + t)     % V;
                int out_= (off + t + 1) % V;
                x_onehot.data<float>()[(b * T + t) * V + in] = 1.0f;
                y_flat.data<std::int64_t>()[b * T + t] = out_;
            }
        }

        auto leaf  = [&](const char* n) { return Var::leaf(p.at(n), true); };
        Var EmbW   = leaf("emb.W");
        Var Wq     = leaf("attn.Wq");
        Var Wk     = leaf("attn.Wk");
        Var Wv     = leaf("attn.Wv");
        Var Wo     = leaf("attn.Wo");
        Var ln1g   = leaf("ln1.g");
        Var ln1b   = leaf("ln1.b");
        Var ln2g   = leaf("ln2.g");
        Var ln2b   = leaf("ln2.b");
        Var ffW1   = leaf("ff.W1");
        Var ffb1   = leaf("ff.b1");
        Var ffW2   = leaf("ff.W2");
        Var ffb2   = leaf("ff.b2");
        Var outW   = leaf("out.W");
        Var outb   = leaf("out.b");

        Var x_v    = Var::leaf(x_onehot, false);
        Var pe_v   = Var::leaf(pe, false);
        Var mask_v = Var::leaf(mask, false);

        // --- forward ---
        Var embed = linear_3d_nobias(x_v, EmbW) + pe_v;     // [B,T,D]
        Var h0    = ag::layer_norm(embed, ln1g, ln1b);
        Var attn  = multi_head_attention(h0, Wq, Wk, Wv, Wo, mask_v, H, D_h);
        Var x1    = embed + attn;                           // residual
        Var h1    = ag::layer_norm(x1, ln2g, ln2b);
        Var ff_h  = ag::relu(linear_3d(h1, ffW1, ffb1));
        Var ff    = linear_3d(ff_h, ffW2, ffb2);
        Var x2    = x1 + ff;                                // residual
        Var logits3 = linear_3d(x2, outW, outb);            // [B, T, V]
        Var logits  = ag::reshape(logits3, {B * T, V});
        Var loss    = ag::cross_entropy(logits, y_flat);

        // Accuracy
        int correct = 0;
        const float* L = logits.value().data<float>();
        const std::int64_t* Y = y_flat.data<std::int64_t>();
        for (int i = 0; i < B * T; ++i) {
            int pred = 0; float best = L[i * V];
            for (int c = 1; c < V; ++c)
                if (L[i * V + c] > best) { best = L[i * V + c]; pred = c; }
            if (pred == Y[i]) ++correct;
        }
        float acc = static_cast<float>(correct) / (B * T);

        // --- backward ---
        std::vector<Var> wrt = {EmbW, Wq, Wk, Wv, Wo, ln1g, ln1b, ln2g, ln2b,
                                ffW1, ffb1, ffW2, ffb2, outW, outb};
        auto gs = ag::grad(loss, wrt);
        optim::GradMap grads;
        for (size_t i = 0; i < names.size(); ++i) grads[names[i]] = gs[i];

        float loss_val = loss.value().data<float>()[0];
        opt.step(p, grads);

        if (step % 10 == 0 || step == STEPS - 1) {
            std::cout << step << "," << loss_val << "," << acc << "\n";
        }
    }
    return 0;
}
