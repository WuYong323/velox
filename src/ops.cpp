#include "velox/ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace velox::ops {

// ---- Broadcasting ----

Shape broadcast_shape(const Shape& a, const Shape& b) {
    int la = static_cast<int>(a.size());
    int lb = static_cast<int>(b.size());
    int n = std::max(la, lb);
    Shape out(n, 1);
    for (int i = 0; i < n; ++i) {
        int ai = i - (n - la);
        int bi = i - (n - lb);
        i64 da = ai < 0 ? 1 : a[ai];
        i64 db = bi < 0 ? 1 : b[bi];
        if (da == db)     out[i] = da;
        else if (da == 1) out[i] = db;
        else if (db == 1) out[i] = da;
        else VLX_CHECK(false, "broadcast_shape: incompatible " << da
                       << " vs " << db);
    }
    return out;
}

Tensor sum_to(const Tensor& a, const Shape& target) {
    Shape cur = a.shape();
    Tensor x = a;
    int diff = static_cast<int>(cur.size()) - static_cast<int>(target.size());
    VLX_CHECK(diff >= 0, "sum_to: target rank larger than source");
    for (int i = 0; i < diff; ++i) x = sum_axis(x, 0, false);
    for (int i = 0; i < static_cast<int>(target.size()); ++i) {
        if (target[i] == 1 && x.shape()[i] != 1) {
            x = sum_axis(x, i, true);
        }
    }
    return x.contiguous();
}

// ---- Elementwise (auto-broadcasting, FP32) ----

#define VLX_BIN(NAME, EXPR)                                                    \
    Tensor NAME(const Tensor& a, const Tensor& b) {                            \
        Shape t = broadcast_shape(a.shape(), b.shape());                       \
        Tensor ac = a.broadcast_to(t).contiguous();                            \
        Tensor bc = b.broadcast_to(t).contiguous();                            \
        Tensor o(t, a.dtype());                                                \
        const float* x = ac.data<float>();                                     \
        const float* y = bc.data<float>();                                     \
        float* z = o.data<float>();                                            \
        i64 n = o.numel();                                                     \
        for (i64 i = 0; i < n; ++i) z[i] = (EXPR);                             \
        return o;                                                              \
    }

VLX_BIN(add, x[i] + y[i])
VLX_BIN(sub, x[i] - y[i])
VLX_BIN(mul, x[i] * y[i])
#undef VLX_BIN

#define VLX_UN(NAME, EXPR)                                                     \
    Tensor NAME(const Tensor& a) {                                             \
        Tensor ac = a.contiguous();                                            \
        Tensor o(a.shape(), a.dtype());                                        \
        const float* x = ac.data<float>();                                     \
        float* z = o.data<float>();                                            \
        i64 n = o.numel();                                                     \
        for (i64 i = 0; i < n; ++i) z[i] = (EXPR);                             \
        return o;                                                              \
    }

VLX_UN(neg,     -x[i])
VLX_UN(exp,     std::exp(x[i]))
VLX_UN(log,     std::log(x[i]))
VLX_UN(relu,    x[i] > 0.0f ? x[i] : 0.0f)
VLX_UN(sigmoid, 1.0f / (1.0f + std::exp(-x[i])))
VLX_UN(tanh,    std::tanh(x[i]))
#undef VLX_UN

Tensor mul_scalar(const Tensor& a, float s) {
    Tensor ac = a.contiguous();
    Tensor o(a.shape(), a.dtype());
    const float* x = ac.data<float>();
    float* z = o.data<float>();
    for (i64 i = 0; i < o.numel(); ++i) z[i] = x[i] * s;
    return o;
}

// ---- Reductions ----

Tensor sum(const Tensor& a) {
    Tensor c = a.contiguous();
    const float* x = c.data<float>();
    double acc = 0;
    for (i64 i = 0; i < c.numel(); ++i) acc += x[i];
    Tensor o({1}, DType::F32);
    o.data<float>()[0] = static_cast<float>(acc);
    return o;
}

Tensor mean(const Tensor& a) {
    Tensor s = sum(a);
    s.data<float>()[0] /= static_cast<float>(a.numel());
    return s;
}

Tensor mean_axis(const Tensor& a, int axis, bool keepdim) {
    if (axis < 0) axis += static_cast<int>(a.ndim());
    i64 dim = a.shape()[axis];
    Tensor s = sum_axis(a, axis, keepdim);
    float* x = s.data<float>();
    float inv = 1.0f / static_cast<float>(dim);
    for (i64 i = 0; i < s.numel(); ++i) x[i] *= inv;
    return s;
}

Tensor sum_axis(const Tensor& a, int axis, bool keepdim) {
    Tensor c = a.contiguous();
    if (axis < 0) axis += static_cast<int>(a.ndim());
    Shape out_shape = a.shape();
    i64 dim = out_shape[axis];
    if (keepdim) {
        out_shape[axis] = 1;
    } else {
        out_shape.erase(out_shape.begin() + axis);
        if (out_shape.empty()) out_shape.push_back(1);
    }
    i64 outer = 1, inner = 1;
    for (int i = 0; i < axis; ++i) outer *= a.shape()[i];
    for (int i = axis + 1; i < static_cast<int>(a.ndim()); ++i) inner *= a.shape()[i];

    Tensor o(out_shape, a.dtype());
    std::memset(o.storage()->data(), 0, o.numel() * dtype_size(o.dtype()));
    const float* x = c.data<float>();
    float* z = o.data<float>();
    for (i64 i = 0; i < outer; ++i) {
        for (i64 d = 0; d < dim; ++d) {
            for (i64 j = 0; j < inner; ++j) {
                z[i * inner + j] += x[(i * dim + d) * inner + j];
            }
        }
    }
    return o;
}

// ---- Matmul ----

// "Textbook" naive matmul — i,j,k order. Inner loop walks down a column of B,
// missing the cache on every access. This is what a first-year CS student
// writes and what almost every "matmul tutorial" online shows. The tiled
// version below should be substantially faster once K is large enough that
// a column of B exceeds L1.
Tensor matmul_naive(const Tensor& a, const Tensor& b) {
    VLX_CHECK(a.ndim() == 2 && b.ndim() == 2, "matmul: 2D only");
    VLX_CHECK(a.shape()[1] == b.shape()[0], "matmul: K mismatch");
    Tensor ac = a.contiguous();
    Tensor bc = b.contiguous();
    i64 M = a.shape()[0], K = a.shape()[1], N = b.shape()[1];
    Tensor o({M, N}, DType::F32);
    std::memset(o.storage()->data(), 0, o.numel() * sizeof(float));
    const float* A = ac.data<float>();
    const float* B = bc.data<float>();
    float* C = o.data<float>();
    for (i64 i = 0; i < M; ++i) {
        for (i64 j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (i64 k = 0; k < K; ++k) {
                acc += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = acc;
        }
    }
    return o;
}

// Three-level cache-blocked matmul. Loop order is i-k-j inside each tile so
// that B and C are streamed contiguously and aik is reused across the inner j.
// Tile sizes chosen for ~32KB L1 (MC*KC + KC*NC + MC*NC floats fit comfortably).
Tensor matmul(const Tensor& a, const Tensor& b) {
    VLX_CHECK(a.ndim() == 2 && b.ndim() == 2, "matmul: 2D only");
    VLX_CHECK(a.shape()[1] == b.shape()[0], "matmul: K mismatch");
    Tensor ac = a.contiguous();
    Tensor bc = b.contiguous();
    i64 M = a.shape()[0], K = a.shape()[1], N = b.shape()[1];
    Tensor o({M, N}, DType::F32);
    std::memset(o.storage()->data(), 0, o.numel() * sizeof(float));
    const float* A = ac.data<float>();
    const float* B = bc.data<float>();
    float* C = o.data<float>();

    constexpr i64 MC = 64, NC = 64, KC = 64;
    for (i64 i0 = 0; i0 < M; i0 += MC) {
        i64 M1 = std::min<i64>(MC, M - i0);
        for (i64 k0 = 0; k0 < K; k0 += KC) {
            i64 K1 = std::min<i64>(KC, K - k0);
            for (i64 j0 = 0; j0 < N; j0 += NC) {
                i64 N1 = std::min<i64>(NC, N - j0);
                for (i64 i = 0; i < M1; ++i) {
                    for (i64 k = 0; k < K1; ++k) {
                        float aik = A[(i0 + i) * K + (k0 + k)];
                        const float* Brow = &B[(k0 + k) * N + j0];
                        float* Crow = &C[(i0 + i) * N + j0];
                        for (i64 j = 0; j < N1; ++j) Crow[j] += aik * Brow[j];
                    }
                }
            }
        }
    }
    return o;
}

// ---- Batched matmul ----

Tensor bmm(const Tensor& a, const Tensor& b) {
    VLX_CHECK(a.ndim() == 3 && b.ndim() == 3, "bmm: 3D required");
    VLX_CHECK(a.shape()[0] == b.shape()[0], "bmm: batch mismatch");
    VLX_CHECK(a.shape()[2] == b.shape()[1], "bmm: K mismatch");
    i64 B = a.shape()[0], M = a.shape()[1], K = a.shape()[2], N = b.shape()[2];
    Tensor ac = a.contiguous(), bc = b.contiguous();
    Tensor o({B, M, N}, DType::F32);
    std::memset(o.data<float>(), 0, B * M * N * sizeof(float));
    const float* A  = ac.data<float>();
    const float* Bp = bc.data<float>();
    float* C = o.data<float>();
    for (i64 bi = 0; bi < B; ++bi) {
        const float* Ab = A  + bi * M * K;
        const float* Bb = Bp + bi * K * N;
        float* Cb = C + bi * M * N;
        for (i64 i = 0; i < M; ++i) {
            for (i64 k = 0; k < K; ++k) {
                float aik = Ab[i * K + k];
                const float* Br = &Bb[k * N];
                float* Cr = &Cb[i * N];
                for (i64 j = 0; j < N; ++j) Cr[j] += aik * Br[j];
            }
        }
    }
    return o;
}

BmmBackward bmm_backward(const Tensor& a, const Tensor& b, const Tensor& gy) {
    i64 B = a.shape()[0], M = a.shape()[1], K = a.shape()[2], N = b.shape()[2];
    Tensor ac = a.contiguous(), bc = b.contiguous(), gyc = gy.contiguous();
    Tensor da({B, M, K}, DType::F32);
    Tensor db({B, K, N}, DType::F32);
    std::memset(da.data<float>(), 0, B * M * K * sizeof(float));
    std::memset(db.data<float>(), 0, B * K * N * sizeof(float));
    const float* A  = ac.data<float>();
    const float* Bp = bc.data<float>();
    const float* GY = gyc.data<float>();
    float* DA = da.data<float>();
    float* DB = db.data<float>();
    for (i64 bi = 0; bi < B; ++bi) {
        const float* Ab  = A  + bi * M * K;
        const float* Bb  = Bp + bi * K * N;
        const float* GYb = GY + bi * M * N;
        float* DAb = DA + bi * M * K;
        float* DBb = DB + bi * K * N;
        // da[i,k] = sum_j gy[i,j] * b[k,j]
        for (i64 i = 0; i < M; ++i) {
            for (i64 k = 0; k < K; ++k) {
                float acc = 0;
                for (i64 j = 0; j < N; ++j) acc += GYb[i * N + j] * Bb[k * N + j];
                DAb[i * K + k] = acc;
            }
        }
        // db[k,j] = sum_i a[i,k] * gy[i,j]
        for (i64 k = 0; k < K; ++k) {
            for (i64 j = 0; j < N; ++j) {
                float acc = 0;
                for (i64 i = 0; i < M; ++i) acc += Ab[i * K + k] * GYb[i * N + j];
                DBb[k * N + j] = acc;
            }
        }
    }
    return {da, db};
}

// ---- slice_last ----
//
// Used by LSTM to split a [B, 4H] gate pre-activation into four [B, H] gate
// slices. The forward and backward are mirror copies — a feature of "linear"
// operators: forward picks elements; backward scatters them back with zeros
// outside the slice.

Tensor slice_last(const Tensor& x, i64 start, i64 end) {
    VLX_CHECK(x.ndim() >= 1, "slice_last: rank >= 1 required");
    i64 D = x.shape().back();
    VLX_CHECK(start >= 0 && end <= D && start < end,
              "slice_last: invalid range [" << start << "," << end << ") of D=" << D);
    Tensor xc = x.contiguous();
    Shape new_shape = x.shape();
    new_shape.back() = end - start;
    Tensor out(new_shape, x.dtype());
    i64 outer = xc.numel() / D;
    i64 new_d = end - start;
    const float* X = xc.data<float>();
    float* Y = out.data<float>();
    for (i64 i = 0; i < outer; ++i) {
        std::memcpy(Y + i * new_d, X + i * D + start, new_d * sizeof(float));
    }
    return out;
}

Tensor slice_last_backward(const Shape& x_shape, const Tensor& gy,
                            i64 start, i64 end) {
    Tensor dx = Tensor::zeros(x_shape, DType::F32);
    i64 D = x_shape.back();
    i64 new_d = end - start;
    i64 outer = ::velox::numel(x_shape) / D;
    Tensor gyc = gy.contiguous();
    const float* G = gyc.data<float>();
    float* DX = dx.data<float>();
    for (i64 i = 0; i < outer; ++i) {
        std::memcpy(DX + i * D + start, G + i * new_d, new_d * sizeof(float));
    }
    return dx;
}

// ---- Conv2d via im2col + matmul ----
//
// We expose `im2col` and `col2im` as file-static helpers so that conv2d and
// conv2d_backward share the same scatter / gather logic. col2im is the
// transpose of im2col: scatter-add columns back into the image (overlapping
// positions accumulate — that's where conv reuse turns into a sum in
// backward), dropping out-of-bounds entries from padding.

static Tensor im2col_impl(const Tensor& x, i64 Kh, i64 Kw, int stride, int pad) {
    i64 N = x.shape()[0], Cin = x.shape()[1], H = x.shape()[2], W = x.shape()[3];
    i64 Ho = (H + 2 * pad - Kh) / stride + 1;
    i64 Wo = (W + 2 * pad - Kw) / stride + 1;
    i64 HoWo = Ho * Wo;
    Tensor xc = x.contiguous();
    Tensor col({Cin * Kh * Kw, N * HoWo}, DType::F32);
    std::memset(col.storage()->data(), 0, col.numel() * sizeof(float));
    const float* X = xc.data<float>();
    float* Col = col.data<float>();
    for (i64 n = 0; n < N; ++n) {
        for (i64 c = 0; c < Cin; ++c) {
            for (i64 kh = 0; kh < Kh; ++kh) {
                for (i64 kw = 0; kw < Kw; ++kw) {
                    i64 row = (c * Kh + kh) * Kw + kw;
                    for (i64 oh = 0; oh < Ho; ++oh) {
                        i64 ih = oh * stride + kh - pad;
                        if (ih < 0 || ih >= H) continue;
                        for (i64 ow = 0; ow < Wo; ++ow) {
                            i64 iw = ow * stride + kw - pad;
                            if (iw < 0 || iw >= W) continue;
                            i64 ci = row * (N * HoWo) + n * HoWo + oh * Wo + ow;
                            Col[ci] = X[((n * Cin + c) * H + ih) * W + iw];
                        }
                    }
                }
            }
        }
    }
    return col;
}

static Tensor col2im_impl(const Tensor& cols, const Shape& x_shape,
                          i64 Kh, i64 Kw, int stride, int pad) {
    i64 N = x_shape[0], Cin = x_shape[1], H = x_shape[2], W = x_shape[3];
    i64 Ho = (H + 2 * pad - Kh) / stride + 1;
    i64 Wo = (W + 2 * pad - Kw) / stride + 1;
    i64 HoWo = Ho * Wo;
    Tensor dx = Tensor::zeros(x_shape, DType::F32);
    const float* C = cols.data<float>();
    float* X = dx.data<float>();
    for (i64 n = 0; n < N; ++n) {
        for (i64 c = 0; c < Cin; ++c) {
            for (i64 kh = 0; kh < Kh; ++kh) {
                for (i64 kw = 0; kw < Kw; ++kw) {
                    i64 row = (c * Kh + kh) * Kw + kw;
                    for (i64 oh = 0; oh < Ho; ++oh) {
                        i64 ih = oh * stride + kh - pad;
                        if (ih < 0 || ih >= H) continue;
                        for (i64 ow = 0; ow < Wo; ++ow) {
                            i64 iw = ow * stride + kw - pad;
                            if (iw < 0 || iw >= W) continue;
                            i64 ci = row * (N * HoWo) + n * HoWo + oh * Wo + ow;
                            X[((n * Cin + c) * H + ih) * W + iw] += C[ci];
                        }
                    }
                }
            }
        }
    }
    return dx;
}

// Repack [Cout, N*Ho*Wo] -> [N, Cout, Ho, Wo]  (and its inverse).
static void repack_om_to_y(const float* OM, float* Y,
                           i64 N, i64 Cout, i64 Ho, i64 Wo) {
    i64 HoWo = Ho * Wo;
    for (i64 co = 0; co < Cout; ++co) {
        for (i64 n = 0; n < N; ++n) {
            for (i64 i = 0; i < HoWo; ++i) {
                Y[((n * Cout + co) * Ho * Wo) + i] = OM[co * (N * HoWo) + n * HoWo + i];
            }
        }
    }
}
static void repack_gy_to_gyflat(const float* GY, float* GF,
                                i64 N, i64 Cout, i64 Ho, i64 Wo) {
    i64 HoWo = Ho * Wo;
    for (i64 co = 0; co < Cout; ++co) {
        for (i64 n = 0; n < N; ++n) {
            for (i64 i = 0; i < HoWo; ++i) {
                GF[co * (N * HoWo) + n * HoWo + i] = GY[((n * Cout + co) * Ho * Wo) + i];
            }
        }
    }
}

Tensor conv2d(const Tensor& x, const Tensor& w, int stride, int pad) {
    VLX_CHECK(x.ndim() == 4 && w.ndim() == 4, "conv2d: 4D only");
    i64 N = x.shape()[0], H = x.shape()[2], W = x.shape()[3];
    i64 Cout = w.shape()[0], Cin = w.shape()[1], Kh = w.shape()[2], Kw = w.shape()[3];
    VLX_CHECK(x.shape()[1] == Cin, "conv2d: Cin mismatch");
    i64 Ho = (H + 2 * pad - Kh) / stride + 1;
    i64 Wo = (W + 2 * pad - Kw) / stride + 1;

    Tensor wc = w.contiguous();
    Tensor cols = im2col_impl(x, Kh, Kw, stride, pad);
    Tensor w_flat = wc.reshape({Cout, Cin * Kh * Kw});
    Tensor om = matmul(w_flat, cols);  // [Cout, N*Ho*Wo]

    Tensor out({N, Cout, Ho, Wo}, DType::F32);
    repack_om_to_y(om.data<float>(), out.data<float>(), N, Cout, Ho, Wo);
    return out;
}

Conv2dBackward conv2d_backward(const Tensor& x, const Tensor& w,
                                const Tensor& gy, int stride, int pad) {
    i64 N = x.shape()[0], H = x.shape()[2], W = x.shape()[3];
    i64 Cout = w.shape()[0], Cin = w.shape()[1], Kh = w.shape()[2], Kw = w.shape()[3];
    i64 Ho = gy.shape()[2], Wo = gy.shape()[3];

    // Unrepack gy [N,Cout,Ho,Wo] -> gy_flat [Cout, N*Ho*Wo]
    Tensor gyc = gy.contiguous();
    Tensor gy_flat({Cout, N * Ho * Wo}, DType::F32);
    repack_gy_to_gyflat(gyc.data<float>(), gy_flat.data<float>(), N, Cout, Ho, Wo);

    // dw_flat = gy_flat @ cols^T  →  reshape to [Cout,Cin,Kh,Kw]
    Tensor cols = im2col_impl(x, Kh, Kw, stride, pad);
    Tensor dw_flat = matmul(gy_flat, cols.transpose(0, 1).contiguous());
    Tensor dw = dw_flat.reshape({Cout, Cin, Kh, Kw});

    // dcols = w_flat^T @ gy_flat;  dx = col2im(dcols)
    Tensor wc = w.contiguous();
    Tensor w_flat = wc.reshape({Cout, Cin * Kh * Kw});
    Tensor dcols = matmul(w_flat.transpose(0, 1).contiguous(), gy_flat);
    Tensor dx = col2im_impl(dcols, {N, Cin, H, W}, Kh, Kw, stride, pad);

    return {dx, dw};
}

// ---- Softmax (last-dim, numerically stable) ----

Tensor softmax(const Tensor& a, int axis) {
    VLX_CHECK(axis == -1 || axis == static_cast<int>(a.ndim()) - 1,
              "Phase 0 softmax: last axis only");
    Tensor c = a.contiguous();
    Tensor o(a.shape(), a.dtype());
    i64 D = a.shape().back();
    i64 OUTER = c.numel() / D;
    const float* x = c.data<float>();
    float* y = o.data<float>();
    for (i64 i = 0; i < OUTER; ++i) {
        float m = x[i * D];
        for (i64 j = 1; j < D; ++j) if (x[i * D + j] > m) m = x[i * D + j];
        double s = 0;
        for (i64 j = 0; j < D; ++j) {
            y[i * D + j] = std::exp(x[i * D + j] - m);
            s += y[i * D + j];
        }
        float inv = static_cast<float>(1.0 / s);
        for (i64 j = 0; j < D; ++j) y[i * D + j] *= inv;
    }
    return o;
}

Tensor mse_loss(const Tensor& pred, const Tensor& target) {
    VLX_CHECK(pred.shape() == target.shape(),
              "mse_loss: shape mismatch " << shape_str(pred.shape())
              << " vs " << shape_str(target.shape()));
    Tensor p = pred.contiguous();
    Tensor t = target.contiguous();
    const float* a = p.data<float>();
    const float* b = t.data<float>();
    double acc = 0;
    for (i64 i = 0; i < p.numel(); ++i) {
        float d = a[i] - b[i];
        acc += d * d;
    }
    Tensor o({1}, DType::F32);
    o.data<float>()[0] = static_cast<float>(acc / p.numel());
    return o;
}

// ---- log_softmax / nll_loss / cross_entropy ----

Tensor log_softmax(const Tensor& a, int axis) {
    VLX_CHECK(axis == -1 || axis == static_cast<int>(a.ndim()) - 1,
              "Phase 0 log_softmax: last axis only");
    Tensor c = a.contiguous();
    Tensor o(a.shape(), a.dtype());
    i64 D = a.shape().back();
    i64 OUTER = c.numel() / D;
    const float* x = c.data<float>();
    float* y = o.data<float>();
    for (i64 i = 0; i < OUTER; ++i) {
        float m = x[i * D];
        for (i64 j = 1; j < D; ++j) if (x[i * D + j] > m) m = x[i * D + j];
        double s = 0;
        for (i64 j = 0; j < D; ++j) s += std::exp(x[i * D + j] - m);
        float log_s = static_cast<float>(std::log(s));
        for (i64 j = 0; j < D; ++j) y[i * D + j] = x[i * D + j] - m - log_s;
    }
    return o;
}

Tensor nll_loss(const Tensor& log_probs, const Tensor& targets) {
    VLX_CHECK(log_probs.ndim() == 2, "nll_loss: log_probs must be 2D [B,C]");
    VLX_CHECK(targets.ndim() == 1, "nll_loss: targets must be 1D [B]");
    VLX_CHECK(targets.dtype() == DType::I64, "nll_loss: targets must be I64");
    Tensor lp = log_probs.contiguous();
    Tensor tg = targets.contiguous();
    i64 B = log_probs.shape()[0];
    i64 C = log_probs.shape()[1];
    VLX_CHECK(targets.shape()[0] == B, "nll_loss: batch mismatch");
    const float* p = lp.data<float>();
    const std::int64_t* t = tg.data<std::int64_t>();
    double acc = 0;
    for (i64 b = 0; b < B; ++b) {
        i64 tb = t[b];
        VLX_CHECK(tb >= 0 && tb < C, "nll_loss: target " << tb << " out of [0," << C << ")");
        acc += -p[b * C + tb];
    }
    Tensor out({1}, DType::F32);
    out.data<float>()[0] = static_cast<float>(acc / B);
    return out;
}

Tensor cross_entropy(const Tensor& logits, const Tensor& targets) {
    return nll_loss(log_softmax(logits, -1), targets);
}

}  // namespace velox::ops
