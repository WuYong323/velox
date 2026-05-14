#include "velox/optim.h"

#include <cmath>
#include <random>

namespace velox::optim {

Tensor zeros_like(const Tensor& t) {
    return Tensor::zeros(t.shape(), t.dtype(), /*persistent=*/true);
}

void SGD::step(ParamMap& params, const GradMap& grads) {
    for (auto& kv : params) {
        const std::string& name = kv.first;
        Tensor& p = kv.second;
        auto it = grads.find(name);
        if (it == grads.end()) continue;
        const Tensor& g = it->second;
        VLX_CHECK(p.shape() == g.shape(),
                  "SGD: shape mismatch for '" << name << "': p="
                  << shape_str(p.shape()) << " g=" << shape_str(g.shape()));

        float* pp = p.data<float>();
        const float* gv = g.data<float>();

        if (mom_ > 0.0f) {
            auto vit = velocity_.find(name);
            if (vit == velocity_.end()) {
                velocity_[name] = zeros_like(p);
                vit = velocity_.find(name);
            }
            float* pv = vit->second.data<float>();
            for (i64 i = 0; i < p.numel(); ++i) {
                float g_eff = gv[i] + wd_ * pp[i];
                pv[i] = mom_ * pv[i] + g_eff;
                pp[i] -= lr_ * pv[i];
            }
        } else {
            for (i64 i = 0; i < p.numel(); ++i) {
                float g_eff = gv[i] + wd_ * pp[i];
                pp[i] -= lr_ * g_eff;
            }
        }
    }
}

Adam::Adam(float lr, float b1, float b2, float eps, float wd)
    : lr_(lr), b1_(b1), b2_(b2), eps_(eps), wd_(wd) {}

void Adam::step(ParamMap& params, const GradMap& grads) {
    ++t_;
    float bc1 = 1.0f - std::pow(b1_, static_cast<float>(t_));
    float bc2 = 1.0f - std::pow(b2_, static_cast<float>(t_));
    for (auto& kv : params) {
        const std::string& name = kv.first;
        Tensor& p = kv.second;
        auto it = grads.find(name);
        if (it == grads.end()) continue;
        const Tensor& g = it->second;
        VLX_CHECK(p.shape() == g.shape(),
                  "Adam: shape mismatch for '" << name << "'");

        if (m_.find(name) == m_.end()) {
            m_[name] = zeros_like(p);
            v_[name] = zeros_like(p);
        }

        float* mp = m_[name].data<float>();
        float* vp = v_[name].data<float>();
        float* pp = p.data<float>();
        const float* gv = g.data<float>();
        for (i64 i = 0; i < p.numel(); ++i) {
            float gi = gv[i] + wd_ * pp[i];
            mp[i] = b1_ * mp[i] + (1.0f - b1_) * gi;
            vp[i] = b2_ * vp[i] + (1.0f - b2_) * gi * gi;
            float mhat = mp[i] / bc1;
            float vhat = vp[i] / bc2;
            pp[i] -= lr_ * mhat / (std::sqrt(vhat) + eps_);
        }
    }
}

// ---- Initialisers ----

Tensor xavier_uniform(const Shape& shape, std::uint64_t seed) {
    VLX_CHECK(shape.size() >= 2, "xavier_uniform: need rank >= 2");
    i64 fan_in  = shape[shape.size() - 2];
    i64 fan_out = shape[shape.size() - 1];
    float limit = std::sqrt(6.0f / static_cast<float>(fan_in + fan_out));
    Tensor t(shape, DType::F32, /*persistent=*/true);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-limit, limit);
    float* x = t.data<float>();
    for (i64 i = 0; i < t.numel(); ++i) x[i] = dist(rng);
    return t;
}

Tensor kaiming_normal(const Shape& shape, std::uint64_t seed) {
    VLX_CHECK(!shape.empty(), "kaiming_normal: shape required");
    i64 fan_in = shape[0];
    float std_ = std::sqrt(2.0f / static_cast<float>(fan_in));
    Tensor t(shape, DType::F32, /*persistent=*/true);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, std_);
    float* x = t.data<float>();
    for (i64 i = 0; i < t.numel(); ++i) x[i] = dist(rng);
    return t;
}

}  // namespace velox::optim
