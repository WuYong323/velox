// velox/layout.h — LayoutDescriptor: layout-as-IR.
//
// Velox's central departure from PyTorch's (sizes, strides, offset) triple:
// layout is an algebraic IR. Permutations and reshapes mutate the IR rather
// than the data buffer; tile annotations let downstream kernels consume cache-
// friendly blocks without an explicit `.contiguous()` materialization step.
//
// In Phase 0 only the row-major and permuted forms are exercised end-to-end;
// the Tile / Block / Pad cases are present in the type so kernels can be
// taught to read them in Phase 1 without an API break.
#pragma once

#include "common.h"

namespace velox {

struct LayoutDescriptor {
    enum class Kind : std::uint8_t {
        RowMajor,   // canonical contiguous
        Strided,    // permuted / sliced view of another buffer
        Tiled,      // (tile_rows, tile_cols) blocking — kernel-aware
        Blocked,    // hierarchical tiling (e.g., 64x64 of 8x8)
        Padded,     // logical shape < physical shape (for alignment)
    };

    Kind kind = Kind::RowMajor;
    Shape sizes;     // logical sizes
    Shape strides;   // element-strides (meaningful for Strided)
    i64 offset = 0;  // element offset into Storage
    Shape tile;      // tile shape for Tiled / Blocked

    // Construct row-major contiguous layout.
    static LayoutDescriptor row_major(const Shape& s);

    // Construct strided view (same Storage, different layout).
    static LayoutDescriptor strided(const Shape& s, const Shape& st, i64 off);

    bool is_contiguous() const;
    i64 numel() const { return ::velox::numel(sizes); }
    i64 ndim() const { return static_cast<i64>(sizes.size()); }

    // Index into the layout: returns the linear element index in Storage.
    // For RowMajor / Strided this is a pure stride sum. For Tiled this fans
    // out to a (block_id, intra_block) decomposition before the stride sum;
    // Phase 0 keeps the simple path.
    i64 linear_index(const Shape& idx) const;

    // Pure IR rewrite — no data movement. Returns a new LayoutDescriptor
    // pointing into the *same* Storage.
    LayoutDescriptor permute(const Shape& perm) const;

    // View as a different shape if compatible with current strides;
    // otherwise the caller must materialize via Tensor::contiguous().
    bool can_view(const Shape& new_shape) const;
    LayoutDescriptor view(const Shape& new_shape) const;
};

}  // namespace velox
