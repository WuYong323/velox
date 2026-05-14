// src/ops_nn.cpp — neural-net specific ops (pooling, dropout, layer norm)
//
// These all live in their own translation unit to keep ops.cpp focused on the
// "linear algebra" core. The backward pass for each is written here too: for
// LayerNorm the analytical formula avoids the quadratic blow-up that a tape-
// composition of (mean → variance → reciprocal-sqrt → broadcast-mul) would
// incur. For max-pool we save argmax indices in a separate I64 tensor.
#include "velox/ops.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <random>

namespace velox::ops {

// ---- max_pool2d ----

std::pair<Tensor, Tensor> max_pool2d_with_indices(const Tensor& x, int kh, int kw,
                                                   int sh, int sw) {
    if (sh < 0) sh = kh;
    if (sw < 0) sw = kw;
    VLX_CHECK(x.ndim() == 4, "max_pool2d: 4D input required");
    i64 N = x.shape()[0], C = x.shape()[1], H = x.shape()[2], W = x.shape()[3];
    VLX_CHECK(H >= kh && W >= kw, "max_pool2d: window larger than input");
    i64 Ho = (H - kh) / sh + 1;
    i64 Wo = (W - kw) / sw + 1;
    Tensor xc = x.contiguous();
    Tensor y({N, C, Ho, Wo}, DType::F32);
    Tensor idx({N, C, Ho, Wo}, DType::I64);
    const float* X = xc.data<float>();
    float* Y = y.data<float>();
    std::int64_t* I = idx.data<std::int64_t>();
    for (i64 n = 0; n < N; ++n) {
        for (i64 c = 0; c < C; ++c) {
            for (i64 oh = 0; oh < Ho; ++oh) {
                for (i64 ow = 0; ow < Wo; ++ow) {
                    float m = -std::numeric_limits<float>::infinity();
                    i64 m_h = 0, m_w = 0;
                    for (int kh_i = 0; kh_i < kh; ++kh_i) {
                        for (int kw_i = 0; kw_i < kw; ++kw_i) {
                            i64 ih = oh * sh + kh_i;
                            i64 iw = ow * sw + kw_i;
                            float v = X[((n * C + c) * H + ih) * W + iw];
                            if (v > m) { m = v; m_h = ih; m_w = iw; }
                        }
                    }
                    i64 out_idx = ((n * C + c) * Ho + oh) * Wo + ow;
                    Y[out_idx] = m;
                    I[out_idx] = m_h * W + m_w;
                }
            }
        }
    }
    return {y, idx};
}

Tensor max_pool2d(const Tensor& x, int kh, int kw, int sh, int sw) {
    return max_pool2d_with_indices(x, kh, kw, sh, sw).first;
}

Tensor max_pool2d_backward(const Shape& x_shape, const Tensor& indices,
                            const Tensor& gy) {
    i64 N = x_shape[0], C = x_shape[1], H = x_shape[2], W = x_shape[3];
    i64 Ho = gy.shape()[2], Wo = gy.shape()[3];
    Tensor dx = Tensor::zeros(x_shape, DType::F32);
    Tensor gyc = gy.contiguous();
    const std::int64_t* I = indices.data<std::int64_t>();
    const float* G = gyc.data<float>();
    float* DX = dx.data<float>();
    for (i64 n = 0; n < N; ++n) {
        for (i64 c = 0; c < C; ++c) {
            for (i64 oh = 0; oh < Ho; ++oh) {
                for (i64 ow = 0; ow < Wo; ++ow) {
                    i64 out_idx = ((n * C + c) * Ho + oh) * Wo + ow;
                    i64 in_flat = I[out_idx];
                    i64 ih = in_flat / W;
                    i64 iw = in_flat % W;
                    DX[((n * C + c) * H + ih) * W + iw] += G[out_idx];
                }
            }
        }
    }
    return dx;
}

// ---- avg_pool2d ----

Tensor avg_pool2d(const Tensor& x, int kh, int kw, int sh, int sw) {
    if (sh < 0) sh = kh;
    if (sw < 0) sw = kw;
    VLX_CHECK(x.ndim() == 4, "avg_pool2d: 4D required");
    i64 N = x.shape()[0], C = x.shape()[1], H = x.shape()[2], W = x.shape()[3];
    i64 Ho = (H - kh) / sh + 1;
    i64 Wo = (W - kw) / sw + 1;
    Tensor xc = x.contiguous();
    Tensor y({N, C, Ho, Wo}, DType::F32);
    const float* X = xc.data<float>();
    float* Y = y.data<float>();
    float inv = 1.0f / static_cast<float>(kh * kw);
    for (i64 n = 0; n < N; ++n) {
        for (i64 c = 0; c < C; ++c) {
            for (i64 oh = 0; oh < Ho; ++oh) {
                for (i64 ow = 0; ow < Wo; ++ow) {
                    double s = 0;
                    for (int kh_i = 0; kh_i < kh; ++kh_i)
                        for (int kw_i = 0; kw_i < kw; ++kw_i) {
                            i64 ih = oh * sh + kh_i;
                            i64 iw = ow * sw + kw_i;
                            s += X[((n * C + c) * H + ih) * W + iw];
                        }
                    Y[((n * C + c) * Ho + oh) * Wo + ow] = static_cast<float>(s) * inv;
                }
            }
        }
    }
    return y;
}

Tensor avg_pool2d_backward(const Shape& x_shape, const Tensor& gy,
                            int kh, int kw, int sh, int sw) {
    if (sh < 0) sh = kh;
    if (sw < 0) sw = kw;
    i64 N = x_shape[0], C = x_shape[1], H = x_shape[2], W = x_shape[3];
    i64 Ho = gy.shape()[2], Wo = gy.shape()[3];
    Tensor dx = Tensor::zeros(x_shape, DType::F32);
    Tensor gyc = gy.contiguous();
    const float* G = gyc.data<float>();
    float* DX = dx.data<float>();
    float inv = 1.0f / static_cast<float>(kh * kw);
    for (i64 n = 0; n < N; ++n) {
        for (i64 c = 0; c < C; ++c) {
            for (i64 oh = 0; oh < Ho; ++oh) {
                for (i64 ow = 0; ow < Wo; ++ow) {
                    float g = G[((n * C + c) * Ho + oh) * Wo + ow] * inv;
                    for (int kh_i = 0; kh_i < kh; ++kh_i)
                        for (int kw_i = 0; kw_i < kw; ++kw_i) {
                            i64 ih = oh * sh + kh_i;
                            i64 iw = ow * sw + kw_i;
                            DX[((n * C + c) * H + ih) * W + iw] += g;
                        }
                }
            }
        }
    }
    return dx;
}

// ---- Dropout (inverted) ----

DropoutResult dropout(const Tensor& x, float p, std::uint64_t seed) {
    Tensor xc = x.contiguous();
    Tensor mask(x.shape(), DType::F32);
    Tensor out(x.shape(), DType::F32);
    std::mt19937_64 rng(seed);
    std::bernoulli_distribution dist(static_cast<double>(1.0f - p));
    float scale = (p < 1.0f) ? (1.0f / (1.0f - p)) : 0.0f;
    const float* X = xc.data<float>();
    float* M = mask.data<float>();
    float* Y = out.data<float>();
    for (i64 i = 0; i < xc.numel(); ++i) {
        float m = dist(rng) ? scale : 0.0f;
        M[i] = m;
        Y[i] = X[i] * m;
    }
    return {out, mask};
}

// ---- LayerNorm over last axis ----

Tensor layer_norm(const Tensor& x, const Tensor& gamma, const Tensor& beta, float eps) {
    Tensor xc = x.contiguous();
    Tensor gc = gamma.contiguous();
    Tensor bc = beta.contiguous();
    i64 D = xc.shape().back();
    i64 OUTER = xc.numel() / D;
    VLX_CHECK(gc.numel() == D && bc.numel() == D,
              "layer_norm: gamma/beta size must equal last dim");
    Tensor out(x.shape(), DType::F32);
    const float* X = xc.data<float>();
    const float* G = gc.data<float>();
    const float* B = bc.data<float>();
    float* Y = out.data<float>();
    for (i64 i = 0; i < OUTER; ++i) {
        double s = 0, ss = 0;
        for (i64 j = 0; j < D; ++j) { float v = X[i*D+j]; s += v; ss += v*v; }
        float mu = static_cast<float>(s / D);
        float var = static_cast<float>(ss / D - static_cast<double>(mu) * mu);
        float invstd = 1.0f / std::sqrt(var + eps);
        for (i64 j = 0; j < D; ++j) {
            float xhat = (X[i*D+j] - mu) * invstd;
            Y[i*D+j] = xhat * G[j] + B[j];
        }
    }
    return out;
}

LayerNormBackward layer_norm_backward(const Tensor& x, const Tensor& gamma,
                                       const Tensor& gy, float eps) {
    Tensor xc = x.contiguous();
    Tensor gc = gamma.contiguous();
    Tensor gyc = gy.contiguous();
    i64 D = xc.shape().back();
    i64 OUTER = xc.numel() / D;
    Tensor dx(x.shape(), DType::F32);
    Tensor dgamma = Tensor::zeros({D}, DType::F32);
    Tensor dbeta  = Tensor::zeros({D}, DType::F32);
    const float* X = xc.data<float>();
    const float* G = gc.data<float>();
    const float* GY = gyc.data<float>();
    float* DX = dx.data<float>();
    float* DG = dgamma.data<float>();
    float* DB = dbeta.data<float>();
    float N = static_cast<float>(D);
    for (i64 i = 0; i < OUTER; ++i) {
        double s = 0, ss = 0;
        for (i64 j = 0; j < D; ++j) { float v = X[i*D+j]; s += v; ss += v*v; }
        float mu = static_cast<float>(s / D);
        float var = static_cast<float>(ss / D - static_cast<double>(mu) * mu);
        float invstd = 1.0f / std::sqrt(var + eps);
        // Pre-compute reductions: S_d = sum_j dxhat[j];  S_dh = sum_j dxhat[j] * xhat[j]
        // and accumulate dgamma/dbeta in the same pass.
        float S_d = 0, S_dh = 0;
        for (i64 j = 0; j < D; ++j) {
            float xhat = (X[i*D+j] - mu) * invstd;
            float dxhat = GY[i*D+j] * G[j];
            S_d  += dxhat;
            S_dh += dxhat * xhat;
            DG[j] += GY[i*D+j] * xhat;
            DB[j] += GY[i*D+j];
        }
        for (i64 j = 0; j < D; ++j) {
            float xhat = (X[i*D+j] - mu) * invstd;
            float dxhat = GY[i*D+j] * G[j];
            DX[i*D+j] = invstd * (dxhat - (xhat * S_dh + S_d) / N);
        }
    }
    return {dx, dgamma, dbeta};
}

}  // namespace velox::ops
