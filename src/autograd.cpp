#include "velox/autograd.h"
#include "velox/ops.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

namespace velox::ag {

namespace {
std::atomic<std::uint64_t> g_id{1};
}

Var Var::leaf(Tensor t, bool requires_grad) {
    Var v;
    v.node_ = std::make_shared<Node>();
    v.node_->op = "leaf";
    v.node_->value = std::move(t);
    v.node_->is_leaf = true;
    v.node_->requires_grad = requires_grad;
    v.node_->id = g_id++;
    return v;
}

Var Var::make(std::string op, std::vector<Var> inputs, Tensor value, VjpFn vjp) {
    Var v;
    v.node_ = std::make_shared<Node>();
    v.node_->op = std::move(op);
    v.node_->value = std::move(value);
    v.node_->vjp = std::move(vjp);
    v.node_->id = g_id++;
    v.node_->parents.reserve(inputs.size());
    v.node_->input_values.reserve(inputs.size());
    for (auto& in : inputs) {
        v.node_->parents.push_back(in.node_);
        v.node_->input_values.push_back(in.node_->value);
        if (in.requires_grad()) v.node_->requires_grad = true;
    }
    return v;
}

// ---- Differentiable wrappers ----
//
// Each op is one closure that captures the math of its VJP. No registry
// indirection, no dispatch table — the function pointer travels with the
// graph node. This is what makes Phase 0 autograd ~150 lines instead of
// the ~10k that PyTorch's autograd_generated.cpp ships with.

Var matmul(const Var& a, const Var& b) {
    Tensor y = ops::matmul(a.value(), b.value());
    return Var::make("matmul", {a, b}, std::move(y),
        [](const std::vector<Tensor>& ins, const Tensor&, const Tensor& gy) {
            // a: [M,K], b: [K,N], gy: [M,N]
            // d/da = gy @ b^T   d/db = a^T @ gy
            Tensor bT = ins[1].transpose(0, 1).contiguous();
            Tensor aT = ins[0].transpose(0, 1).contiguous();
            return std::vector<Tensor>{ ops::matmul(gy, bT),
                                        ops::matmul(aT, gy) };
        });
}

Var add(const Var& a, const Var& b) {
    Shape sa = a.value().shape();
    Shape sb = b.value().shape();
    Tensor y = ops::add(a.value(), b.value());
    return Var::make("add", {a, b}, std::move(y),
        [sa, sb](const std::vector<Tensor>&, const Tensor&, const Tensor& gy) {
            // Broadcasted add: reduce gradient back to each operand's shape.
            return std::vector<Tensor>{ ops::sum_to(gy, sa),
                                        ops::sum_to(gy, sb) };
        });
}

Var mul(const Var& a, const Var& b) {
    Shape sa = a.value().shape();
    Shape sb = b.value().shape();
    Tensor y = ops::mul(a.value(), b.value());
    return Var::make("mul", {a, b}, std::move(y),
        [sa, sb](const std::vector<Tensor>& ins, const Tensor&, const Tensor& gy) {
            return std::vector<Tensor>{
                ops::sum_to(ops::mul(gy, ins[1]), sa),
                ops::sum_to(ops::mul(gy, ins[0]), sb)
            };
        });
}

Var relu(const Var& a) {
    Tensor y = ops::relu(a.value());
    return Var::make("relu", {a}, std::move(y),
        [](const std::vector<Tensor>& ins, const Tensor&, const Tensor& gy) {
            Tensor m(ins[0].shape(), DType::F32);
            const float* x = ins[0].data<float>();
            const float* g = gy.data<float>();
            float* mo = m.data<float>();
            for (i64 i = 0; i < ins[0].numel(); ++i) {
                mo[i] = (x[i] > 0.0f) ? g[i] : 0.0f;
            }
            return std::vector<Tensor>{ m };
        });
}

Var sum(const Var& a) {
    Tensor y = ops::sum(a.value());
    return Var::make("sum", {a}, std::move(y),
        [](const std::vector<Tensor>& ins, const Tensor&, const Tensor& gy) {
            // d sum(x)/dx_i = 1; gradient is a constant tensor of gy_scalar.
            Tensor g(ins[0].shape(), DType::F32);
            float v = gy.data<float>()[0];
            float* p = g.data<float>();
            for (i64 i = 0; i < g.numel(); ++i) p[i] = v;
            return std::vector<Tensor>{ g };
        });
}

Var mse_loss(const Var& pred, const Var& target) {
    Tensor y = ops::mse_loss(pred.value(), target.value());
    return Var::make("mse_loss", {pred, target}, std::move(y),
        [](const std::vector<Tensor>& ins, const Tensor&, const Tensor& gy) {
            // L = mean((p-t)^2)
            // dL/dp =  2(p-t)/N * gy   dL/dt = -2(p-t)/N * gy
            Tensor dp(ins[0].shape(), DType::F32);
            Tensor dt(ins[0].shape(), DType::F32);
            const float* a = ins[0].data<float>();
            const float* b = ins[1].data<float>();
            float* da = dp.data<float>();
            float* db = dt.data<float>();
            float scale = 2.0f * gy.data<float>()[0] /
                          static_cast<float>(ins[0].numel());
            for (i64 i = 0; i < ins[0].numel(); ++i) {
                float diff = a[i] - b[i];
                da[i] =  scale * diff;
                db[i] = -scale * diff;
            }
            return std::vector<Tensor>{ dp, dt };
        });
}

Var Var::operator+(const Var& other) const { return ag::add(*this, other); }
Var Var::operator*(const Var& other) const { return ag::mul(*this, other); }
Var Var::operator-(const Var& other) const {
    // a - b implemented as a + neg(b); neg preserves shape so its VJP needs
    // no sum_to — the broadcasting reduction happens in add's VJP.
    Tensor nv = ops::neg(other.value());
    Var nb = Var::make("neg", {other}, std::move(nv),
        [](const std::vector<Tensor>&, const Tensor&, const Tensor& gy) {
            return std::vector<Tensor>{ ops::neg(gy) };
        });
    return ag::add(*this, nb);
}

// ---- log_softmax / cross_entropy ----

Var log_softmax(const Var& a, int axis) {
    Tensor y = ops::log_softmax(a.value(), axis);
    return Var::make("log_softmax", {a}, y,
        [](const std::vector<Tensor>&, const Tensor& yv, const Tensor& gy) {
            // For y = log_softmax(x):  dL/dx_i = gy_i - exp(y_i) * sum_j gy_j
            i64 D = yv.shape().back();
            i64 OUTER = yv.numel() / D;
            const float* y = yv.data<float>();
            const float* g = gy.data<float>();
            Tensor out(yv.shape(), DType::F32);
            float* go = out.data<float>();
            for (i64 i = 0; i < OUTER; ++i) {
                double s = 0;
                for (i64 j = 0; j < D; ++j) s += g[i * D + j];
                for (i64 j = 0; j < D; ++j) {
                    go[i * D + j] = g[i * D + j] -
                                    static_cast<float>(std::exp(y[i * D + j]) * s);
                }
            }
            return std::vector<Tensor>{ out };
        });
}

// Cross-entropy fuses log_softmax + nll_loss for numerical stability AND for
// the clean closed-form gradient: dL/dlogits = (softmax(logits) - one_hot(t)) / B.
// This is one of the canonical examples of why graph-level autograd ("fold the
// VJP at op level") wins over tape ("compose tiny VJPs blindly"): we avoid the
// intermediate gradient through log_softmax entirely.
Var cross_entropy(const Var& logits, const Tensor& targets) {
    Tensor lp = ops::log_softmax(logits.value(), -1);
    Tensor loss = ops::nll_loss(lp, targets);
    Tensor tg = targets.contiguous();
    return Var::make("cross_entropy", {logits}, loss,
        [tg, lp](const std::vector<Tensor>& ins, const Tensor&, const Tensor& gy) {
            i64 B = ins[0].shape()[0];
            i64 C = ins[0].shape()[1];
            const float* lpx = lp.data<float>();
            const std::int64_t* t = tg.data<std::int64_t>();
            Tensor g(ins[0].shape(), DType::F32);
            float* gx = g.data<float>();
            float scale = gy.data<float>()[0] / static_cast<float>(B);
            for (i64 b = 0; b < B; ++b) {
                for (i64 c = 0; c < C; ++c) {
                    float sm = std::exp(lpx[b * C + c]);
                    float oh = (t[b] == c) ? 1.0f : 0.0f;
                    gx[b * C + c] = (sm - oh) * scale;
                }
            }
            return std::vector<Tensor>{ g };
        });
}

// ---- CNN building blocks ----

Var conv2d(const Var& x, const Var& w, int stride, int pad) {
    Tensor y = ops::conv2d(x.value(), w.value(), stride, pad);
    return Var::make("conv2d", {x, w}, y,
        [stride, pad](const std::vector<Tensor>& ins, const Tensor&, const Tensor& gy) {
            auto g = ops::conv2d_backward(ins[0], ins[1], gy, stride, pad);
            return std::vector<Tensor>{ g.dx, g.dw };
        });
}

Var max_pool2d(const Var& x, int kh, int kw, int sh, int sw) {
    if (sh < 0) sh = kh;
    if (sw < 0) sw = kw;
    auto pr = ops::max_pool2d_with_indices(x.value(), kh, kw, sh, sw);
    Tensor y = pr.first;
    Tensor idx = pr.second;       // captured below
    Shape xshape = x.value().shape();
    return Var::make("max_pool2d", {x}, y,
        [idx, xshape](const std::vector<Tensor>&, const Tensor&, const Tensor& gy) {
            return std::vector<Tensor>{ ops::max_pool2d_backward(xshape, idx, gy) };
        });
}

Var avg_pool2d(const Var& x, int kh, int kw, int sh, int sw) {
    if (sh < 0) sh = kh;
    if (sw < 0) sw = kw;
    Tensor y = ops::avg_pool2d(x.value(), kh, kw, sh, sw);
    Shape xshape = x.value().shape();
    return Var::make("avg_pool2d", {x}, y,
        [xshape, kh, kw, sh, sw](const std::vector<Tensor>&, const Tensor&, const Tensor& gy) {
            return std::vector<Tensor>{
                ops::avg_pool2d_backward(xshape, gy, kh, kw, sh, sw) };
        });
}

Var dropout(const Var& x, float p, std::uint64_t seed) {
    if (!is_training() || p <= 0.0f) return x;  // identity in eval / no-drop
    auto dr = ops::dropout(x.value(), p, seed);
    Tensor mask = dr.mask;
    return Var::make("dropout", {x}, dr.output,
        [mask](const std::vector<Tensor>&, const Tensor&, const Tensor& gy) {
            return std::vector<Tensor>{ ops::mul(gy, mask) };
        });
}

Var layer_norm(const Var& x, const Var& gamma, const Var& beta, float eps) {
    Tensor y = ops::layer_norm(x.value(), gamma.value(), beta.value(), eps);
    return Var::make("layer_norm", {x, gamma, beta}, y,
        [eps](const std::vector<Tensor>& ins, const Tensor&, const Tensor& gy) {
            auto g = ops::layer_norm_backward(ins[0], ins[1], gy, eps);
            return std::vector<Tensor>{ g.dx, g.dgamma, g.dbeta };
        });
}

Var reshape(const Var& x, const Shape& new_shape) {
    Tensor y = x.value().contiguous().reshape(new_shape);
    Shape orig = x.value().shape();
    return Var::make("reshape", {x}, y,
        [orig](const std::vector<Tensor>&, const Tensor&, const Tensor& gy) {
            return std::vector<Tensor>{ gy.contiguous().reshape(orig) };
        });
}

Var flatten(const Var& x, int start_dim) {
    Shape s = x.value().shape();
    Shape out;
    for (int i = 0; i < start_dim; ++i) out.push_back(s[i]);
    i64 prod = 1;
    for (int i = start_dim; i < static_cast<int>(s.size()); ++i) prod *= s[i];
    out.push_back(prod);
    return reshape(x, out);
}

// ---- Recurrent building blocks ----

Var sigmoid(const Var& a) {
    Tensor y = ops::sigmoid(a.value());
    return Var::make("sigmoid", {a}, y,
        [](const std::vector<Tensor>&, const Tensor& yv, const Tensor& gy) {
            // d/dx sigmoid = y * (1 - y)
            Tensor out(yv.shape(), DType::F32);
            const float* y = yv.data<float>();
            const float* g = gy.data<float>();
            float* o = out.data<float>();
            for (i64 i = 0; i < yv.numel(); ++i) o[i] = g[i] * y[i] * (1.0f - y[i]);
            return std::vector<Tensor>{ out };
        });
}

Var tanh(const Var& a) {
    Tensor y = ops::tanh(a.value());
    return Var::make("tanh", {a}, y,
        [](const std::vector<Tensor>&, const Tensor& yv, const Tensor& gy) {
            // d/dx tanh = 1 - y^2
            Tensor out(yv.shape(), DType::F32);
            const float* y = yv.data<float>();
            const float* g = gy.data<float>();
            float* o = out.data<float>();
            for (i64 i = 0; i < yv.numel(); ++i) o[i] = g[i] * (1.0f - y[i] * y[i]);
            return std::vector<Tensor>{ out };
        });
}

Var bmm(const Var& a, const Var& b) {
    Tensor y = ops::bmm(a.value(), b.value());
    return Var::make("bmm", {a, b}, y,
        [](const std::vector<Tensor>& ins, const Tensor&, const Tensor& gy) {
            auto g = ops::bmm_backward(ins[0], ins[1], gy);
            return std::vector<Tensor>{ g.da, g.db };
        });
}

Var slice_last(const Var& x, i64 start, i64 end) {
    Tensor y = ops::slice_last(x.value(), start, end);
    Shape orig = x.value().shape();
    return Var::make("slice_last", {x}, y,
        [orig, start, end](const std::vector<Tensor>&, const Tensor&, const Tensor& gy) {
            return std::vector<Tensor>{
                ops::slice_last_backward(orig, gy, start, end) };
        });
}

// ---- Attention building blocks ----

Var softmax(const Var& a, int axis) {
    Tensor y = ops::softmax(a.value(), axis);
    return Var::make("softmax", {a}, y,
        [](const std::vector<Tensor>&, const Tensor& yv, const Tensor& gy) {
            // For y = softmax(x):  dx_i = y_i * (gy_i - sum_j(y_j * gy_j))
            // Last-axis only in P0 — matches ops::softmax.
            i64 D = yv.shape().back();
            i64 OUTER = yv.numel() / D;
            const float* y = yv.data<float>();
            const float* g = gy.data<float>();
            Tensor out(yv.shape(), DType::F32);
            float* o = out.data<float>();
            for (i64 i = 0; i < OUTER; ++i) {
                double s = 0;
                for (i64 j = 0; j < D; ++j) s += y[i * D + j] * g[i * D + j];
                for (i64 j = 0; j < D; ++j)
                    o[i * D + j] = y[i * D + j] *
                                   (g[i * D + j] - static_cast<float>(s));
            }
            return std::vector<Tensor>{ out };
        });
}

Var transpose(const Var& x, int dim_a, int dim_b) {
    // Forward materialises (P0: keeps downstream reshapes simple).
    Tensor y = x.value().transpose(dim_a, dim_b).contiguous();
    return Var::make("transpose", {x}, y,
        [dim_a, dim_b](const std::vector<Tensor>&, const Tensor&, const Tensor& gy) {
            // Gradient = transpose of upstream with the same swap.
            return std::vector<Tensor>{ gy.transpose(dim_a, dim_b).contiguous() };
        });
}

Var mul_scalar(const Var& a, float s) {
    Tensor y = ops::mul_scalar(a.value(), s);
    return Var::make("mul_scalar", {a}, y,
        [s](const std::vector<Tensor>&, const Tensor&, const Tensor& gy) {
            return std::vector<Tensor>{ ops::mul_scalar(gy, s) };
        });
}

// ---- DAG walk ----

static void topo_visit(const std::shared_ptr<Node>& n,
                       std::unordered_set<std::uint64_t>& seen,
                       std::vector<std::shared_ptr<Node>>& out) {
    if (seen.count(n->id)) return;
    seen.insert(n->id);
    for (auto& p : n->parents) topo_visit(p, seen, out);
    out.push_back(n);
}

std::vector<Tensor> grad(const Var& loss, const std::vector<Var>& wrt) {
    VLX_CHECK(loss.value().numel() == 1, "grad: loss must be scalar");
    std::vector<std::shared_ptr<Node>> order;
    std::unordered_set<std::uint64_t> seen;
    topo_visit(loss.node(), seen, order);

    std::unordered_map<std::uint64_t, Tensor> grads;
    Tensor seed({1}, DType::F32);
    seed.data<float>()[0] = 1.0f;
    grads[loss.node()->id] = seed;

    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        auto& n = *it;
        auto git = grads.find(n->id);
        if (git == grads.end()) continue;
        if (n->is_leaf || !n->vjp) continue;
        std::vector<Tensor> in_grads = n->vjp(n->input_values, n->value, git->second);
        VLX_CHECK(in_grads.size() == n->parents.size(),
                  "vjp arity mismatch in op '" << n->op << "'");
        for (usize i = 0; i < n->parents.size(); ++i) {
            auto& p = n->parents[i];
            auto pit = grads.find(p->id);
            if (pit == grads.end()) {
                grads[p->id] = in_grads[i];
            } else {
                grads[p->id] = ops::add(pit->second, in_grads[i]);
            }
        }
    }

    std::vector<Tensor> out;
    out.reserve(wrt.size());
    for (auto& w : wrt) {
        auto it = grads.find(w.node()->id);
        if (it == grads.end()) {
            out.emplace_back(Tensor::zeros(w.value().shape()));
        } else {
            out.push_back(it->second);
        }
    }
    return out;
}

std::function<std::vector<Tensor>(const std::vector<Tensor>&)>
grad_of(ScalarFn f, std::vector<bool> wrt_mask) {
    return [f = std::move(f), mask = std::move(wrt_mask)]
           (const std::vector<Tensor>& xs) {
        std::vector<Var> vars;
        vars.reserve(xs.size());
        for (usize i = 0; i < xs.size(); ++i) {
            vars.push_back(Var::leaf(xs[i], i < mask.size() ? mask[i] : true));
        }
        Var loss = f(vars);
        std::vector<Var> wrt;
        for (usize i = 0; i < vars.size(); ++i) {
            if (i < mask.size() && mask[i]) wrt.push_back(vars[i]);
        }
        return grad(loss, wrt);
    };
}

double check_grad(ScalarFn f, const std::vector<Tensor>& inputs, double eps) {
    std::vector<bool> mask(inputs.size(), true);
    auto gfn = grad_of(f, mask);
    std::vector<Tensor> analytic = gfn(inputs);

    auto eval_loss = [&](const std::vector<Tensor>& xs) -> double {
        std::vector<Var> vs;
        for (auto& x : xs) vs.push_back(Var::leaf(x, false));
        return f(vs).value().data<float>()[0];
    };

    double max_err = 0.0;
    for (usize k = 0; k < inputs.size(); ++k) {
        Tensor x = inputs[k].clone();
        for (i64 i = 0; i < x.numel(); ++i) {
            float orig = x.data<float>()[i];
            x.data<float>()[i] = orig + static_cast<float>(eps);
            std::vector<Tensor> plus = inputs;
            plus[k] = x;
            double fp = eval_loss(plus);

            x.data<float>()[i] = orig - static_cast<float>(eps);
            std::vector<Tensor> minus = inputs;
            minus[k] = x;
            double fm = eval_loss(minus);

            double numeric = (fp - fm) / (2.0 * eps);
            double an = analytic[k].data<float>()[i];
            double err = std::abs(numeric - an);
            if (err > max_err) max_err = err;
            x.data<float>()[i] = orig;
        }
    }
    return max_err;
}

}  // namespace velox::ag
