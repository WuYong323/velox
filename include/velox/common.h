// velox/common.h — shared primitives.
//
// Velox uses a single scalar type (float32) at Phase 0 to keep the prototype
// compact. The DType enum and dtype_size() function are the seams along which
// fp16/bf16/int8 will plug in during Phase 1.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <iostream>
#include <sstream>

namespace velox {

using i64 = std::int64_t;
using usize = std::size_t;
using Shape = std::vector<i64>;

enum class DType : std::uint8_t { F32 = 0, I64 = 1 };

inline usize dtype_size(DType d) {
    switch (d) {
        case DType::F32: return 4;
        case DType::I64: return 8;
    }
    return 0;
}

enum class Device : std::uint8_t { CPU = 0 /*, CUDA, Metal — Phase 1 */ };

// VLX_CHECK is the single failure point. Unlike PyTorch's TORCH_CHECK family
// (which spreads across dozens of macros), Velox keeps one. Carrying file:line
// in every error message is intentional: it's the *first* thing you read when
// a network blows up at minute 30.
#define VLX_CHECK(cond, msg)                                                   \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::ostringstream _oss;                                           \
            _oss << "[velox] " << __FILE__ << ":" << __LINE__ << " " << msg;   \
            throw std::runtime_error(_oss.str());                              \
        }                                                                      \
    } while (0)

inline i64 numel(const Shape& s) {
    i64 n = 1;
    for (auto d : s) n *= d;
    return n;
}

// Training / eval mode: thread-local flag consulted by Dropout, BatchNorm, etc.
// Default is training=true so a freshly written autograd test "just works".
// Replaces PyTorch's `model.train()` / `model.eval()` global state, which is
// itself a vestige of nn.Module's mutable design. Here it's process-local and
// explicit; nothing on the Tensor or Var carries the bit.
inline bool& training_mode_ref() {
    thread_local bool t = true;
    return t;
}
inline void set_training(bool b) { training_mode_ref() = b; }
inline bool is_training() { return training_mode_ref(); }

inline std::string shape_str(const Shape& s) {
    std::ostringstream oss;
    oss << "[";
    for (usize i = 0; i < s.size(); ++i) {
        if (i) oss << ",";
        oss << s[i];
    }
    oss << "]";
    return oss.str();
}

}  // namespace velox
