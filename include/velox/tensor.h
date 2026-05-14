// velox/tensor.h — Tensor value type.
//
// A Tensor is { shared_ptr<Storage>, LayoutDescriptor, DType, Device }.
// There is NO separate Parameter / Buffer / Variable type. The role a tensor
// plays in autograd is decided by whether it's wrapped in a Var (autograd.h)
// — not by its concrete type. This single-type design replaces three of
// PyTorch's lookalike types and removes the .detach() ceremony.
//
// Layout operations (permute, transpose, view) rewrite the LayoutDescriptor
// without touching Storage. `contiguous()` materializes a new buffer only
// when an op actually needs canonical strides.
#pragma once

#include "common.h"
#include "layout.h"
#include "memory.h"

namespace velox {

struct Storage {
    MemoryHandle handle;
    DType dtype = DType::F32;
    Device device = Device::CPU;
    usize n_elem = 0;

    Storage(usize n, DType d, bool persistent);
    ~Storage();
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;

    void* data() { return handle.ptr; }
    const void* data() const { return handle.ptr; }
};

class Tensor {
public:
    Tensor() = default;
    Tensor(const Shape& shape, DType d = DType::F32, bool persistent = false);

    // Constructors.
    static Tensor zeros(const Shape& shape, DType d = DType::F32,
                        bool persistent = false);
    static Tensor full(const Shape& shape, double v, DType d = DType::F32,
                       bool persistent = false);
    static Tensor randn(const Shape& shape, std::uint64_t seed = 0xC0FFEEu,
                        DType d = DType::F32, bool persistent = false);
    static Tensor from_blob(const void* src, const Shape& shape,
                            DType d = DType::F32);

    // Zero-copy layout rewrites.
    Tensor reshape(const Shape& shape) const;
    Tensor permute(const Shape& dims) const;
    Tensor transpose(int a, int b) const;
    Tensor with_tile(Shape tile) const;
    // Broadcasted view: shares storage; stride-0 indicates broadcast dim.
    Tensor broadcast_to(const Shape& target) const;

    // Materialize to canonical row-major.
    Tensor contiguous() const;
    Tensor clone() const;

    // Accessors.
    const Shape& shape() const { return layout_.sizes; }
    const Shape& strides() const { return layout_.strides; }
    const LayoutDescriptor& layout() const { return layout_; }
    DType dtype() const { return storage_->dtype; }
    Device device() const { return storage_->device; }
    i64 numel() const { return layout_.numel(); }
    i64 ndim() const { return layout_.ndim(); }
    bool is_contiguous() const { return layout_.is_contiguous(); }
    std::shared_ptr<Storage> storage() const { return storage_; }

    // Raw pointer to logical [0,0,...,0]. Use ONLY after contiguous() if you
    // intend linear iteration.
    template <typename T>
    T* data() {
        auto* base = static_cast<unsigned char*>(storage_->data());
        return reinterpret_cast<T*>(base) + layout_.offset;
    }
    template <typename T>
    const T* data() const {
        const auto* base = static_cast<const unsigned char*>(storage_->data());
        return reinterpret_cast<const T*>(base) + layout_.offset;
    }

    // Single-element write (slow path; for tests and tiny operations).
    void fill_(double v);

    std::string str() const;

private:
    std::shared_ptr<Storage> storage_;
    LayoutDescriptor layout_;
};

std::ostream& operator<<(std::ostream& os, const Tensor& t);

}  // namespace velox
