// tests/test_main.cpp — Phase 0 correctness suite.
//
// Mini test framework (no external deps): each test calls EXPECT_TRUE / NEAR
// and bumps a global counter. Numerical gradient checking exercises the
// autograd engine end-to-end against finite differences for every op the
// suite needs to compose (matmul, relu, add, mul, sum, mse).
#include "velox/autograd.h"
#include "velox/io.h"
#include "velox/memory.h"
#include "velox/optim.h"
#include "velox/ops.h"
#include "velox/tensor.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

using namespace velox;

static int g_pass = 0;
static int g_fail = 0;

#define EXPECT_TRUE(cond, msg)                                                 \
    do {                                                                       \
        if (cond) {                                                            \
            ++g_pass;                                                          \
        } else {                                                               \
            ++g_fail;                                                          \
            std::cerr << "FAIL @ " << __LINE__ << ": " << msg << "\n";         \
        }                                                                      \
    } while (0)

#define EXPECT_NEAR(a, b, tol, msg)                                            \
    EXPECT_TRUE(std::abs((a) - (b)) < (tol),                                   \
                msg << " (|" << (a) << "-" << (b) << "| < " << (tol) << ")")

static void test_layout_zero_copy() {
    std::cout << "[test] layout zero-copy permute / reshape\n";
    Tensor t = Tensor::randn({2, 3, 4}, 7);
    Tensor p = t.transpose(0, 2);
    EXPECT_TRUE(p.shape() == Shape({4, 3, 2}), "transpose shape");
    EXPECT_TRUE(p.storage().get() == t.storage().get(),
                "transpose shares storage (zero-copy)");
    EXPECT_TRUE(!p.is_contiguous(), "transposed view is non-contiguous");
    Tensor pc = p.contiguous();
    EXPECT_TRUE(pc.storage().get() != t.storage().get(),
                "contiguous() materializes a copy");
    EXPECT_TRUE(pc.is_contiguous(), "result is contiguous");
}

static void test_layout_tile_annotation() {
    std::cout << "[test] LayoutDescriptor tile annotation is zero-copy\n";
    Tensor a = Tensor::randn({64, 64}, 1);
    Tensor at = a.with_tile({8, 8});
    EXPECT_TRUE(at.layout().tile == Shape({8, 8}),
                "tile annotation stored on layout");
    EXPECT_TRUE(at.storage().get() == a.storage().get(),
                "tile annotation does not copy storage");
}

static void test_region_arena() {
    std::cout << "[test] Region-Arena bulk free\n";
    usize before = SlabPool::instance().live_bytes();
    {
        RegionScope reg(2 * 1024 * 1024);
        for (int i = 0; i < 500; ++i) {
            Tensor t = Tensor::zeros({64, 64});
            (void)t;
        }
        EXPECT_TRUE(reg.region().bytes_used() > 0, "region accumulated bytes");
    }
    usize after = SlabPool::instance().live_bytes();
    EXPECT_TRUE(after == before,
                "RegionScope exit returned all transient allocations");
}

static void test_matmul_vs_naive() {
    std::cout << "[test] tiled matmul matches naive\n";
    Tensor a = Tensor::randn({37, 19}, 1);
    Tensor b = Tensor::randn({19, 41}, 2);
    Tensor c = ops::matmul(a, b);
    Tensor cn = ops::matmul_naive(a, b);
    double mx = 0;
    for (i64 i = 0; i < c.numel(); ++i) {
        mx = std::max(mx, static_cast<double>(
            std::abs(c.data<float>()[i] - cn.data<float>()[i])));
    }
    EXPECT_TRUE(mx < 1e-3, "max-abs error tiled vs naive: " << mx);
}

static void test_conv2d_shapes() {
    std::cout << "[test] conv2d output shapes\n";
    Tensor x = Tensor::randn({2, 3, 8, 8}, 1);
    Tensor w = Tensor::randn({4, 3, 3, 3}, 2);
    Tensor y1 = ops::conv2d(x, w, 1, 1);
    EXPECT_TRUE(y1.shape() == Shape({2, 4, 8, 8}),
                "conv2d stride=1 pad=1 keeps HW");
    Tensor y2 = ops::conv2d(x, w, 2, 0);
    EXPECT_TRUE(y2.shape() == Shape({2, 4, 3, 3}),
                "conv2d stride=2 reduces HW");
}

static void test_softmax_sum_one() {
    std::cout << "[test] softmax rows sum to 1\n";
    Tensor x = Tensor::randn({5, 7}, 42);
    Tensor y = ops::softmax(x, -1);
    for (i64 i = 0; i < 5; ++i) {
        double s = 0;
        for (i64 j = 0; j < 7; ++j) s += y.data<float>()[i * 7 + j];
        EXPECT_NEAR(s, 1.0, 1e-4, "softmax row " << i);
    }
}

static void test_autograd_matmul_grad() {
    std::cout << "[test] grad of sum(A @ B) — numerical match\n";
    using namespace velox::ag;
    Tensor a = Tensor::randn({4, 5}, 11);
    Tensor b = Tensor::randn({5, 3}, 22);
    auto f = [](const std::vector<Var>& xs) -> Var {
        return sum(matmul(xs[0], xs[1]));
    };
    double err = check_grad(f, {a, b}, 1e-3);
    std::cout << "    max grad-check error = " << err << "\n";
    EXPECT_TRUE(err < 1e-1, "matmul autograd error " << err);
}

static void test_autograd_mlp_grad() {
    std::cout << "[test] grad of relu(MLP) + MSE — numerical match\n";
    using namespace velox::ag;
    Tensor x = Tensor::randn({3, 4}, 1);
    Tensor w = Tensor::randn({4, 2}, 2);
    Tensor y = Tensor::randn({3, 2}, 3);
    auto f = [](const std::vector<Var>& xs) -> Var {
        Var h = relu(matmul(xs[0], xs[1]));
        return mse_loss(h, xs[2]);
    };
    double err = check_grad(f, {x, w, y}, 1e-3);
    std::cout << "    max grad-check error = " << err << "\n";
    EXPECT_TRUE(err < 1e-1, "MLP autograd error " << err);
}

static void test_broadcast_view() {
    std::cout << "[test] broadcast_to is zero-copy with stride-0\n";
    Tensor b = Tensor::randn({3}, 5);          // bias [3]
    Tensor v = b.broadcast_to({4, 3});         // logical [4,3]
    EXPECT_TRUE(v.shape() == Shape({4, 3}), "broadcast shape");
    EXPECT_TRUE(v.storage().get() == b.storage().get(),
                "broadcast shares storage");
    EXPECT_TRUE(v.strides()[0] == 0, "leading stride is 0 (broadcast)");
    Tensor m = v.contiguous();
    for (i64 i = 0; i < 4; ++i)
        for (i64 j = 0; j < 3; ++j)
            EXPECT_NEAR(m.data<float>()[i * 3 + j], b.data<float>()[j], 1e-6,
                        "broadcast repeats element");
}

static void test_bias_add_grad() {
    std::cout << "[test] bias_add: grad of sum((x @ W) + b)\n";
    using namespace velox::ag;
    Tensor x = Tensor::randn({4, 5}, 1);
    Tensor W = Tensor::randn({5, 3}, 2);
    Tensor b = Tensor::randn({3}, 3);
    auto f = [](const std::vector<Var>& xs) -> Var {
        return sum(matmul(xs[0], xs[1]) + xs[2]);
    };
    double err = check_grad(f, {x, W, b}, 1e-3);
    std::cout << "    max grad-check error = " << err << "\n";
    EXPECT_TRUE(err < 1e-1, "bias_add autograd error " << err);
}

static void test_cross_entropy_grad() {
    std::cout << "[test] cross_entropy: analytical = softmax(x) - one_hot(t)\n";
    using namespace velox::ag;
    constexpr i64 B = 3, C = 4;
    Tensor logits = Tensor::randn({B, C}, 17);
    std::vector<std::int64_t> tgt_data = {2, 0, 1};
    Tensor tgt = Tensor::from_blob(tgt_data.data(), {B}, DType::I64);

    // Analytical via autograd.
    Var v_logits = Var::leaf(logits, true);
    Var loss = cross_entropy(v_logits, tgt);
    auto g_an = grad(loss, {v_logits})[0];

    // Direct closed form: (softmax - one_hot) / B
    Tensor lp = ops::log_softmax(logits, -1);
    Tensor expected({B, C}, DType::F32);
    for (i64 b = 0; b < B; ++b) {
        for (i64 c = 0; c < C; ++c) {
            float sm = std::exp(lp.data<float>()[b * C + c]);
            float oh = (tgt_data[b] == c) ? 1.0f : 0.0f;
            expected.data<float>()[b * C + c] = (sm - oh) / B;
        }
    }
    double mx = 0;
    for (i64 i = 0; i < g_an.numel(); ++i) {
        mx = std::max(mx, static_cast<double>(
            std::abs(g_an.data<float>()[i] - expected.data<float>()[i])));
    }
    EXPECT_TRUE(mx < 1e-5,
                "cross_entropy grad differs from closed form by " << mx);

    // Also compare to numerical for safety.
    auto f = [tgt](const std::vector<Var>& xs) -> Var {
        return cross_entropy(xs[0], tgt);
    };
    double err = check_grad(f, {logits}, 1e-3);
    std::cout << "    max numerical grad error = " << err << "\n";
    EXPECT_TRUE(err < 1e-1, "cross_entropy numerical err " << err);
}

static void test_conv2d_backward_gradcheck() {
    std::cout << "[test] conv2d backward — numerical grad\n";
    using namespace velox::ag;
    Tensor x = Tensor::randn({2, 3, 5, 5}, 31);
    Tensor w = Tensor::randn({4, 3, 3, 3}, 32);
    auto f = [](const std::vector<Var>& xs) -> Var {
        return sum(conv2d(xs[0], xs[1], 1, 1));
    };
    double err = check_grad(f, {x, w}, 1e-3);
    std::cout << "    max grad-check error = " << err << "\n";
    EXPECT_TRUE(err < 1e-1, "conv2d backward error " << err);
}

static void test_max_pool_backward_gradcheck() {
    std::cout << "[test] max_pool2d backward — numerical grad\n";
    using namespace velox::ag;
    Tensor x = Tensor::randn({2, 3, 4, 4}, 41);
    auto f = [](const std::vector<Var>& xs) -> Var {
        return sum(max_pool2d(xs[0], 2, 2));
    };
    double err = check_grad(f, {x}, 1e-3);
    std::cout << "    max grad-check error = " << err << "\n";
    EXPECT_TRUE(err < 1e-1, "max_pool2d backward error " << err);
}

static void test_avg_pool_backward_gradcheck() {
    std::cout << "[test] avg_pool2d backward — numerical grad\n";
    using namespace velox::ag;
    Tensor x = Tensor::randn({2, 3, 4, 4}, 42);
    auto f = [](const std::vector<Var>& xs) -> Var {
        return sum(avg_pool2d(xs[0], 2, 2));
    };
    double err = check_grad(f, {x}, 1e-3);
    std::cout << "    max grad-check error = " << err << "\n";
    EXPECT_TRUE(err < 1e-1, "avg_pool2d backward error " << err);
}

static void test_layer_norm_gradcheck() {
    std::cout << "[test] layer_norm backward — numerical grad\n";
    using namespace velox::ag;
    Tensor x = Tensor::randn({3, 8}, 51);
    Tensor g = Tensor::randn({8}, 52);
    Tensor b = Tensor::randn({8}, 53);
    auto f = [](const std::vector<Var>& xs) -> Var {
        return sum(layer_norm(xs[0], xs[1], xs[2]));
    };
    double err = check_grad(f, {x, g, b}, 1e-3);
    std::cout << "    max grad-check error = " << err << "\n";
    EXPECT_TRUE(err < 1e-1, "layer_norm backward error " << err);
}

static void test_dropout_eval_identity() {
    std::cout << "[test] dropout in eval mode is identity\n";
    using namespace velox::ag;
    set_training(false);
    Tensor x = Tensor::randn({16}, 61);
    Var v = Var::leaf(x, true);
    Var y = dropout(v, 0.5f, 12345);
    // Result must equal input exactly
    double mx = 0;
    for (i64 i = 0; i < x.numel(); ++i)
        mx = std::max(mx, static_cast<double>(
            std::abs(y.value().data<float>()[i] - x.data<float>()[i])));
    EXPECT_TRUE(mx < 1e-7, "eval dropout deviates: " << mx);
    set_training(true);
}

static void test_dropout_train_scaling() {
    std::cout << "[test] dropout train-time inverted-scaling preserves expectation\n";
    set_training(true);
    Tensor x = Tensor::full({4096}, 1.0, DType::F32);
    auto dr = ops::dropout(x, 0.5f, 9999);
    double mean = 0;
    for (i64 i = 0; i < x.numel(); ++i) mean += dr.output.data<float>()[i];
    mean /= x.numel();
    // E[y] = E[x * mask/(1-p)] = E[x] * E[mask]/(1-p) = x * (1-p) * (1/(1-p)) = x = 1.
    EXPECT_NEAR(mean, 1.0, 0.05, "inverted dropout E[y] ~ 1");
}

static void test_reshape_grad() {
    std::cout << "[test] reshape passes gradient through\n";
    using namespace velox::ag;
    Tensor x = Tensor::randn({2, 6}, 71);
    auto f = [](const std::vector<Var>& xs) -> Var {
        return sum(reshape(xs[0], {3, 4}));
    };
    double err = check_grad(f, {x}, 1e-3);
    EXPECT_TRUE(err < 1e-3, "reshape grad err " << err);
}

static void test_sigmoid_tanh_gradcheck() {
    std::cout << "[test] sigmoid / tanh — numerical grad\n";
    using namespace velox::ag;
    Tensor x = Tensor::randn({5, 7}, 91);
    auto f_sig = [](const std::vector<Var>& xs) -> Var { return sum(sigmoid(xs[0])); };
    double e1 = check_grad(f_sig, {x}, 1e-3);
    EXPECT_TRUE(e1 < 1e-1, "sigmoid grad err " << e1);
    auto f_th  = [](const std::vector<Var>& xs) -> Var { return sum(tanh(xs[0])); };
    double e2 = check_grad(f_th, {x}, 1e-3);
    EXPECT_TRUE(e2 < 1e-1, "tanh grad err " << e2);
}

static void test_bmm_gradcheck() {
    std::cout << "[test] bmm — numerical grad\n";
    using namespace velox::ag;
    Tensor a = Tensor::randn({3, 4, 5}, 92);
    Tensor b = Tensor::randn({3, 5, 6}, 93);
    auto f = [](const std::vector<Var>& xs) -> Var { return sum(bmm(xs[0], xs[1])); };
    double err = check_grad(f, {a, b}, 1e-3);
    std::cout << "    max grad-check error = " << err << "\n";
    EXPECT_TRUE(err < 1e-1, "bmm grad err " << err);
}

static void test_slice_last_gradcheck() {
    std::cout << "[test] slice_last — pad-with-zero backward\n";
    using namespace velox::ag;
    Tensor x = Tensor::randn({4, 12}, 94);
    auto f = [](const std::vector<Var>& xs) -> Var {
        return sum(slice_last(xs[0], 4, 8));
    };
    double err = check_grad(f, {x}, 1e-3);
    EXPECT_TRUE(err < 1e-3, "slice_last grad err " << err);
}

static void test_lstm_cell_gradcheck() {
    // Mini LSTM-cell composed from atomic ops. Verifies that the BPTT-relevant
    // ops (sigmoid, tanh, slice_last, broadcasted +/*) play nicely together.
    std::cout << "[test] LSTM cell composition — numerical grad\n";
    using namespace velox::ag;
    constexpr i64 B = 2, D = 3, H = 4;
    Tensor x      = Tensor::randn({B, D},    101);
    Tensor h_prev = Tensor::randn({B, H},    102);
    Tensor c_prev = Tensor::randn({B, H},    103);
    Tensor Wx     = Tensor::randn({D, 4 * H}, 104);
    Tensor Wh     = Tensor::randn({H, 4 * H}, 105);
    Tensor b      = Tensor::randn({4 * H},    106);
    auto f = [H](const std::vector<Var>& xs) -> Var {
        const Var& x = xs[0]; const Var& h = xs[1]; const Var& c = xs[2];
        const Var& Wx = xs[3]; const Var& Wh = xs[4]; const Var& b = xs[5];
        Var pre = matmul(x, Wx) + matmul(h, Wh) + b;
        Var i_g = sigmoid(slice_last(pre, 0 * H, 1 * H));
        Var f_g = sigmoid(slice_last(pre, 1 * H, 2 * H));
        Var g_g = tanh(   slice_last(pre, 2 * H, 3 * H));
        Var o_g = sigmoid(slice_last(pre, 3 * H, 4 * H));
        Var c_new = f_g * c + i_g * g_g;
        Var h_new = o_g * tanh(c_new);
        // Sum both new states so the scalar collects gradient from each path.
        return sum(h_new) + sum(c_new);
    };
    double err = check_grad(f, {x, h_prev, c_prev, Wx, Wh, b}, 1e-3);
    std::cout << "    max grad-check error = " << err << "\n";
    EXPECT_TRUE(err < 5e-1, "LSTM cell composition grad err " << err);
}

static void test_softmax_gradcheck() {
    std::cout << "[test] softmax — numerical grad\n";
    using namespace velox::ag;
    Tensor x = Tensor::randn({3, 5}, 121);
    // Wrap softmax in sum-of-squares to get a non-trivial Jacobian-vector path.
    auto f = [](const std::vector<Var>& xs) -> Var {
        Var s = softmax(xs[0], -1);
        return sum(s * s);
    };
    double err = check_grad(f, {x}, 1e-3);
    std::cout << "    max grad-check error = " << err << "\n";
    EXPECT_TRUE(err < 1e-1, "softmax grad err " << err);
}

static void test_transpose_gradcheck() {
    std::cout << "[test] transpose — numerical grad\n";
    using namespace velox::ag;
    Tensor x = Tensor::randn({2, 3, 4}, 122);
    auto f = [](const std::vector<Var>& xs) -> Var {
        return sum(transpose(xs[0], 0, 2));
    };
    double err = check_grad(f, {x}, 1e-3);
    EXPECT_TRUE(err < 1e-3, "transpose grad err " << err);
}

static void test_mul_scalar_gradcheck() {
    std::cout << "[test] mul_scalar — numerical grad\n";
    using namespace velox::ag;
    Tensor x = Tensor::randn({4, 5}, 123);
    auto f = [](const std::vector<Var>& xs) -> Var {
        return sum(mul_scalar(xs[0], 0.7f));
    };
    double err = check_grad(f, {x}, 1e-3);
    EXPECT_TRUE(err < 1e-3, "mul_scalar grad err " << err);
}

static void test_attention_composition_gradcheck() {
    // End-to-end scaled-dot-product attention with a causal mask, expressed
    // purely as composition of atomic ops. Verifies the whole attention
    // pathway (bmm, transpose, mul_scalar, +, softmax, bmm) is differentiable.
    std::cout << "[test] scaled-dot attention — numerical grad\n";
    using namespace velox::ag;
    constexpr int Bb = 2, T = 3, Dh = 4;
    Tensor q = Tensor::randn({Bb, T, Dh}, 131);
    Tensor k = Tensor::randn({Bb, T, Dh}, 132);
    Tensor v = Tensor::randn({Bb, T, Dh}, 133);
    Tensor mask = Tensor::zeros({T, T});
    for (int i = 0; i < T; ++i)
        for (int j = 0; j < T; ++j)
            if (j > i) mask.data<float>()[i * T + j] = -1e9f;
    float scale = 1.0f / std::sqrt(static_cast<float>(Dh));
    auto f = [scale, mask](const std::vector<Var>& xs) -> Var {
        const Var& Q = xs[0]; const Var& K = xs[1]; const Var& V = xs[2];
        Var Kt     = transpose(K, 1, 2);
        Var scores = mul_scalar(bmm(Q, Kt), scale);
        Var masked = scores + Var::leaf(mask, false);
        Var w      = softmax(masked, -1);
        return sum(bmm(w, V));
    };
    double err = check_grad(f, {q, k, v}, 1e-3);
    std::cout << "    max grad-check error = " << err << "\n";
    EXPECT_TRUE(err < 5e-1, "attention composition grad err " << err);
}

static void test_checkpoint_roundtrip() {
    std::cout << "[test] checkpoint .vlx save/load round-trip\n";
    optim::ParamMap p;
    p["W"]       = Tensor::randn({3, 4}, 100, DType::F32, true);
    p["b"]       = Tensor::zeros({4}, DType::F32, true);
    p["targets"] = Tensor::full({2}, 7.0, DType::I64, true);

    const std::string path = "_test_ckpt.vlx";
    velox::io::save_params(p, path);
    auto loaded = velox::io::load_params(path);

    EXPECT_TRUE(loaded.size() == p.size(), "param count match");
    for (auto& kv : p) {
        auto it = loaded.find(kv.first);
        EXPECT_TRUE(it != loaded.end(), "name found: " << kv.first);
        if (it == loaded.end()) continue;
        EXPECT_TRUE(it->second.shape() == kv.second.shape(),
                    "shape match for " << kv.first);
        EXPECT_TRUE(it->second.dtype() == kv.second.dtype(),
                    "dtype match for " << kv.first);
        usize bytes = kv.second.numel() * dtype_size(kv.second.dtype());
        int cmp = std::memcmp(kv.second.storage()->data(),
                              it->second.storage()->data(), bytes);
        EXPECT_TRUE(cmp == 0, "bytewise data match for " << kv.first);
    }
    std::remove(path.c_str());
}

static void test_autograd_independence() {
    std::cout << "[test] grad accumulates across DAG joins\n";
    using namespace velox::ag;
    // f(x) = sum(x * x + x)   df/dx = 2x + 1
    Tensor x0 = Tensor::randn({6}, 99);
    auto f = [](const std::vector<Var>& xs) -> Var {
        return sum((xs[0] * xs[0]) + xs[0]);
    };
    std::vector<bool> mask = {true};
    auto gfn = grad_of(f, mask);
    auto g = gfn({x0})[0];
    for (i64 i = 0; i < x0.numel(); ++i) {
        float expected = 2.0f * x0.data<float>()[i] + 1.0f;
        EXPECT_NEAR(g.data<float>()[i], expected, 1e-3,
                    "elt " << i << " expected 2x+1");
    }
}

int main() {
    RegionScope outer;
    test_layout_zero_copy();
    test_layout_tile_annotation();
    test_region_arena();
    test_matmul_vs_naive();
    test_conv2d_shapes();
    test_softmax_sum_one();
    test_autograd_matmul_grad();
    test_autograd_mlp_grad();
    test_broadcast_view();
    test_bias_add_grad();
    test_cross_entropy_grad();
    test_conv2d_backward_gradcheck();
    test_max_pool_backward_gradcheck();
    test_avg_pool_backward_gradcheck();
    test_layer_norm_gradcheck();
    test_dropout_eval_identity();
    test_dropout_train_scaling();
    test_reshape_grad();
    test_sigmoid_tanh_gradcheck();
    test_bmm_gradcheck();
    test_slice_last_gradcheck();
    test_lstm_cell_gradcheck();
    test_softmax_gradcheck();
    test_transpose_gradcheck();
    test_mul_scalar_gradcheck();
    test_attention_composition_gradcheck();
    test_checkpoint_roundtrip();
    test_autograd_independence();
    std::cout << "\nResults: " << g_pass << " passed, "
              << g_fail << " failed.\n";
    return g_fail == 0 ? 0 : 1;
}
