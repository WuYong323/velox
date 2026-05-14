#include "velox/tensor.h"

#include <cstring>
#include <random>
#include <sstream>

namespace velox {

// ---- LayoutDescriptor ----

LayoutDescriptor LayoutDescriptor::row_major(const Shape& s) {
    LayoutDescriptor l;
    l.kind = Kind::RowMajor;
    l.sizes = s;
    l.strides.assign(s.size(), 0);
    i64 st = 1;
    for (i64 i = static_cast<i64>(s.size()) - 1; i >= 0; --i) {
        l.strides[i] = st;
        st *= s[i];
    }
    return l;
}

LayoutDescriptor LayoutDescriptor::strided(const Shape& s, const Shape& st, i64 off) {
    LayoutDescriptor l;
    l.kind = Kind::Strided;
    l.sizes = s;
    l.strides = st;
    l.offset = off;
    return l;
}

bool LayoutDescriptor::is_contiguous() const {
    if (kind != Kind::RowMajor) {
        // Strided is contiguous only if its strides match row_major's.
        Shape ref = row_major(sizes).strides;
        return ref == strides && offset == 0;
    }
    return true;
}

i64 LayoutDescriptor::linear_index(const Shape& idx) const {
    i64 off = offset;
    for (usize k = 0; k < idx.size(); ++k) off += idx[k] * strides[k];
    return off;
}

LayoutDescriptor LayoutDescriptor::permute(const Shape& perm) const {
    VLX_CHECK(perm.size() == sizes.size(), "permute rank mismatch");
    LayoutDescriptor out;
    out.kind = Kind::Strided;
    out.sizes.resize(sizes.size());
    out.strides.resize(sizes.size());
    out.offset = offset;
    for (usize i = 0; i < perm.size(); ++i) {
        out.sizes[i] = sizes[perm[i]];
        out.strides[i] = strides[perm[i]];
    }
    return out;
}

bool LayoutDescriptor::can_view(const Shape& new_shape) const {
    if (!is_contiguous()) return false;
    return ::velox::numel(sizes) == ::velox::numel(new_shape);
}

LayoutDescriptor LayoutDescriptor::view(const Shape& new_shape) const {
    VLX_CHECK(can_view(new_shape),
              "view: layout not viewable as " << shape_str(new_shape)
              << "; call .contiguous() first");
    return row_major(new_shape);
}

// ---- Storage ----

Storage::Storage(usize n, DType d, bool persistent)
    : dtype(d), device(Device::CPU), n_elem(n) {
    handle = vlx_alloc(n * dtype_size(d), persistent);
}

Storage::~Storage() { vlx_free(handle); }

// ---- Tensor ----

Tensor::Tensor(const Shape& shape, DType d, bool persistent) {
    layout_ = LayoutDescriptor::row_major(shape);
    storage_ = std::make_shared<Storage>(layout_.numel(), d, persistent);
}

Tensor Tensor::zeros(const Shape& shape, DType d, bool p) {
    Tensor t(shape, d, p);
    std::memset(t.storage_->data(), 0, t.numel() * dtype_size(d));
    return t;
}

Tensor Tensor::full(const Shape& shape, double v, DType d, bool p) {
    Tensor t(shape, d, p);
    if (d == DType::F32) {
        float* x = reinterpret_cast<float*>(t.storage_->data());
        for (i64 i = 0; i < t.numel(); ++i) x[i] = static_cast<float>(v);
    } else if (d == DType::I64) {
        std::int64_t* x = reinterpret_cast<std::int64_t*>(t.storage_->data());
        for (i64 i = 0; i < t.numel(); ++i) x[i] = static_cast<std::int64_t>(v);
    } else {
        VLX_CHECK(false, "full: unsupported dtype");
    }
    return t;
}

Tensor Tensor::randn(const Shape& shape, std::uint64_t seed, DType d, bool p) {
    Tensor t(shape, d, p);
    VLX_CHECK(d == DType::F32, "Phase 0 supports F32 only");
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    float* x = reinterpret_cast<float*>(t.storage_->data());
    for (i64 i = 0; i < t.numel(); ++i) x[i] = static_cast<float>(dist(rng));
    return t;
}

Tensor Tensor::from_blob(const void* src, const Shape& shape, DType d) {
    Tensor t(shape, d, /*persistent=*/true);
    std::memcpy(t.storage_->data(), src, t.numel() * dtype_size(d));
    return t;
}

Tensor Tensor::reshape(const Shape& shape) const {
    Tensor out;
    out.storage_ = storage_;
    out.layout_ = layout_.view(shape);
    return out;
}

Tensor Tensor::permute(const Shape& dims) const {
    Tensor out;
    out.storage_ = storage_;
    out.layout_ = layout_.permute(dims);
    return out;
}

Tensor Tensor::transpose(int a, int b) const {
    Shape dims(layout_.sizes.size());
    for (usize i = 0; i < dims.size(); ++i) dims[i] = static_cast<i64>(i);
    std::swap(dims[a], dims[b]);
    return permute(dims);
}

Tensor Tensor::broadcast_to(const Shape& target) const {
    const Shape& src = layout_.sizes;
    VLX_CHECK(src.size() <= target.size(),
              "broadcast_to: source rank " << src.size()
              << " > target rank " << target.size());
    LayoutDescriptor nl;
    nl.kind = LayoutDescriptor::Kind::Strided;
    nl.sizes = target;
    nl.strides.assign(target.size(), 0);
    nl.offset = layout_.offset;
    int pad = static_cast<int>(target.size()) - static_cast<int>(src.size());
    for (int i = 0; i < static_cast<int>(target.size()); ++i) {
        if (i < pad) {
            nl.strides[i] = 0;  // padded leading dim
        } else {
            i64 sd = src[i - pad];
            if (sd == target[i]) {
                nl.strides[i] = layout_.strides[i - pad];
            } else if (sd == 1) {
                nl.strides[i] = 0;  // broadcast (stride 0 → repeat)
            } else {
                VLX_CHECK(false, "broadcast_to: dim " << (i - pad)
                          << " size " << sd << " incompatible with target "
                          << target[i]);
            }
        }
    }
    Tensor out;
    out.storage_ = storage_;
    out.layout_ = nl;
    return out;
}

Tensor Tensor::with_tile(Shape tile) const {
    Tensor out;
    out.storage_ = storage_;
    out.layout_ = layout_;
    out.layout_.kind = LayoutDescriptor::Kind::Tiled;
    out.layout_.tile = std::move(tile);
    return out;
}

Tensor Tensor::contiguous() const {
    if (is_contiguous()) return *this;
    Tensor out(layout_.sizes, dtype(), false);
    usize es = dtype_size(dtype());
    const auto* src = static_cast<const unsigned char*>(storage_->data());
    auto* dst = static_cast<unsigned char*>(out.storage_->data());

    Shape idx(layout_.sizes.size(), 0);
    i64 n = numel();
    for (i64 i = 0; i < n; ++i) {
        i64 off = layout_.linear_index(idx);
        std::memcpy(dst + i * es, src + off * es, es);
        for (int k = static_cast<int>(idx.size()) - 1; k >= 0; --k) {
            if (++idx[k] < layout_.sizes[k]) break;
            idx[k] = 0;
        }
    }
    return out;
}

Tensor Tensor::clone() const {
    Tensor c = contiguous();
    Tensor out(c.shape(), c.dtype(), false);
    std::memcpy(out.storage_->data(), c.storage_->data(),
                c.numel() * dtype_size(c.dtype()));
    return out;
}

void Tensor::fill_(double v) {
    Tensor c = is_contiguous() ? *this : contiguous();
    VLX_CHECK(dtype() == DType::F32, "fill_: Phase 0 F32 only");
    float* x = reinterpret_cast<float*>(c.storage_->data());
    for (i64 i = 0; i < c.numel(); ++i) x[i] = static_cast<float>(v);
    if (!is_contiguous()) *this = c;
}

std::string Tensor::str() const {
    std::ostringstream oss;
    oss << "Tensor(shape=" << shape_str(layout_.sizes)
        << ", dtype=f32"
        << (is_contiguous() ? ", contig" : ", strided")
        << ")";
    return oss.str();
}

std::ostream& operator<<(std::ostream& os, const Tensor& t) {
    return os << t.str();
}

}  // namespace velox
