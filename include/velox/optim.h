// velox/optim.h — parameter management + optimizers.
//
// Design: ParamMap is a named PyTree of tensors (Phase 0 keeps it flat to
// avoid nested-container ceremony). Each optimizer keeps its own persistent
// state (momentum / Adam moments) keyed by param name. State tensors are
// allocated with persistent=true so they survive RegionScope exits.
//
// This split — params persistent, activations transient — is what makes the
// Region-Arena work for real training. The optimizer never reads gradients
// after .step() returns, so grads can safely live in the per-step region.
#pragma once

#include "tensor.h"

#include <cstdint>
#include <string>
#include <unordered_map>

namespace velox::optim {

using ParamMap = std::unordered_map<std::string, Tensor>;
using GradMap  = std::unordered_map<std::string, Tensor>;

class SGD {
public:
    explicit SGD(float lr, float momentum = 0.0f, float weight_decay = 0.0f)
        : lr_(lr), mom_(momentum), wd_(weight_decay) {}
    void step(ParamMap& params, const GradMap& grads);

private:
    float lr_;
    float mom_;
    float wd_;
    std::unordered_map<std::string, Tensor> velocity_;
};

class Adam {
public:
    explicit Adam(float lr = 1e-3f, float beta1 = 0.9f, float beta2 = 0.999f,
                  float eps = 1e-8f, float weight_decay = 0.0f);
    void step(ParamMap& params, const GradMap& grads);
    int step_count() const { return t_; }

private:
    float lr_, b1_, b2_, eps_, wd_;
    int t_ = 0;
    std::unordered_map<std::string, Tensor> m_, v_;
};

// Initialisers — all allocate persistent tensors.
Tensor zeros_like(const Tensor& t);
Tensor xavier_uniform(const Shape& shape, std::uint64_t seed);
Tensor kaiming_normal(const Shape& shape, std::uint64_t seed);

}  // namespace velox::optim
