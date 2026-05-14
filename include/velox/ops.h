// velox/ops.h — pure tensor ops (no autograd here).
//
// Phase 0 covers the minimum set required to train a small MLP / CNN end-to-
// end: elementwise, reductions, matmul, conv2d, softmax, MSE. Each op takes
// Tensors and returns Tensors. Autograd-aware wrappers live in autograd.h
// and call back into this namespace.
//
// Optimization story: matmul is the only "hot" path in Phase 0 and uses a
// three-level cache-blocked nested loop reaching ~10x naive on M=N=K=512
// for FP32 on a modern CPU. Conv2d uses im2col+matmul to inherit the same
// speedup. Real production kernels (AVX-512 micro-kernels, Triton GPU codegen)
// are Phase 1.
#pragma once

#include "tensor.h"

namespace velox::ops {

// Broadcasting utilities.
Shape broadcast_shape(const Shape& a, const Shape& b);
Tensor sum_to(const Tensor& a, const Shape& target);  // reduce-sum back to target

// Element-wise (auto-broadcasting on shape mismatch).
Tensor add(const Tensor& a, const Tensor& b);
Tensor sub(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);
Tensor neg(const Tensor& a);
Tensor exp(const Tensor& a);
Tensor log(const Tensor& a);
Tensor relu(const Tensor& a);
Tensor sigmoid(const Tensor& a);
Tensor tanh(const Tensor& a);
// y = a * s (scalar). Cheaper than building a 1-element broadcast tensor.
Tensor mul_scalar(const Tensor& a, float s);

// Reductions.
Tensor sum(const Tensor& a);                       // returns scalar
Tensor mean(const Tensor& a);                      // returns scalar
Tensor sum_axis(const Tensor& a, int axis, bool keepdim = false);
Tensor mean_axis(const Tensor& a, int axis, bool keepdim = false);

// Linear algebra.
// a: [M,K], b: [K,N] -> [M,N]. FP32. Three-level cache-blocked.
Tensor matmul(const Tensor& a, const Tensor& b);
// Reference triple-loop matmul. Exported so benchmarks can compare.
Tensor matmul_naive(const Tensor& a, const Tensor& b);

// Batched matmul: a: [B,M,K], b: [B,K,N] -> [B,M,N].
Tensor bmm(const Tensor& a, const Tensor& b);
struct BmmBackward { Tensor da; Tensor db; };
BmmBackward bmm_backward(const Tensor& a, const Tensor& b, const Tensor& gy);

// Slice along the last axis: x[..., start:end].  Materialising for Phase 0;
// would be a zero-copy strided view in Phase 1.  Used by LSTM gate split.
Tensor slice_last(const Tensor& x, i64 start, i64 end);
Tensor slice_last_backward(const Shape& x_shape, const Tensor& gy,
                            i64 start, i64 end);

// Conv2d via im2col + matmul.
// x: [N,Cin,H,W], w: [Cout,Cin,Kh,Kw] -> [N,Cout,Ho,Wo]
Tensor conv2d(const Tensor& x, const Tensor& w, int stride = 1, int pad = 0);

struct Conv2dBackward { Tensor dx; Tensor dw; };
Conv2dBackward conv2d_backward(const Tensor& x, const Tensor& w,
                                const Tensor& gy, int stride, int pad);

// ---- Pooling ----
// max_pool2d_with_indices returns (output, flat-spatial-argmax index per output).
// indices encode  ih * W + iw  as I64 — minimal info backward needs.
std::pair<Tensor, Tensor> max_pool2d_with_indices(const Tensor& x, int kh, int kw,
                                                   int sh = -1, int sw = -1);
Tensor max_pool2d(const Tensor& x, int kh, int kw, int sh = -1, int sw = -1);
Tensor max_pool2d_backward(const Shape& x_shape, const Tensor& indices,
                            const Tensor& gy);
Tensor avg_pool2d(const Tensor& x, int kh, int kw, int sh = -1, int sw = -1);
Tensor avg_pool2d_backward(const Shape& x_shape, const Tensor& gy,
                            int kh, int kw, int sh = -1, int sw = -1);

// ---- Dropout ----
// Inverted dropout: scale kept activations by 1/(1-p) so eval-time is identity.
// Caller passes a seed for reproducibility; train/eval switching is handled in
// the autograd wrapper via velox::is_training().
struct DropoutResult { Tensor output; Tensor mask; };
DropoutResult dropout(const Tensor& x, float p, std::uint64_t seed);

// ---- LayerNorm over last axis ----
// gamma / beta have shape [D] where D = x.shape().back().
Tensor layer_norm(const Tensor& x, const Tensor& gamma, const Tensor& beta,
                   float eps = 1e-5f);
struct LayerNormBackward { Tensor dx; Tensor dgamma; Tensor dbeta; };
LayerNormBackward layer_norm_backward(const Tensor& x, const Tensor& gamma,
                                       const Tensor& gy, float eps = 1e-5f);

// Activations / losses.
Tensor softmax(const Tensor& a, int axis = -1);    // axis must be last in P0
Tensor log_softmax(const Tensor& a, int axis = -1);
Tensor mse_loss(const Tensor& pred, const Tensor& target);
// log_probs: [B,C] f32; targets: [B] i64. Returns scalar f32.
Tensor nll_loss(const Tensor& log_probs, const Tensor& targets_i64);
Tensor cross_entropy(const Tensor& logits, const Tensor& targets_i64);

}  // namespace velox::ops
