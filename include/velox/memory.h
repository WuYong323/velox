// velox/memory.h — two-tier allocator.
//
// Tier 1: Region (bump-pointer arena).
//   Transient activations during forward/backward live here. A RegionScope
//   establishes lifetime; on exit *all* allocations inside it are returned
//   to the slab cache in O(1). This eliminates the fragmentation that the
//   CUDA caching allocator suffers under variable batch / sequence lengths.
//
// Tier 2: SlabPool (size-classed free lists).
//   Persistent tensors — parameters, optimizer state, KV caches — live here.
//   Allocation is thread-safe and amortized O(1).
//
// Routing: vlx_alloc() consults a thread-local "active region" stack. If a
// scope is open AND `persistent=false`, the allocation goes to the region.
// Otherwise it falls through to the persistent slab pool.
#pragma once

#include "common.h"
#include <mutex>
#include <unordered_map>
#include <vector>
#include <memory>

namespace velox {

class Region {
public:
    explicit Region(usize slab_bytes = 16 * 1024 * 1024);
    ~Region();

    Region(const Region&) = delete;
    Region& operator=(const Region&) = delete;

    void* alloc(usize bytes, usize align = 64);

    usize bytes_used() const { return bytes_used_; }
    usize bytes_reserved() const;

    // Active-region stack lookup (thread-local).
    static Region* current();
    void push_active();
    void pop_active();

private:
    usize slab_bytes_;
    std::vector<std::unique_ptr<unsigned char[]>> slabs_;
    usize cursor_ = 0;
    usize bytes_used_ = 0;
};

// RAII helper. Stack-allocate one of these to open a region.
class RegionScope {
public:
    RegionScope() : r_(new Region()) { r_->push_active(); }
    explicit RegionScope(usize slab_bytes)
        : r_(new Region(slab_bytes)) { r_->push_active(); }
    ~RegionScope() { r_->pop_active(); delete r_; }
    Region& region() { return *r_; }

private:
    Region* r_;
};

class SlabPool {
public:
    static SlabPool& instance();
    void* alloc(usize bytes, usize align = 64);
    void free(void* p, usize bytes);
    usize live_bytes() const { return live_bytes_; }

private:
    SlabPool() = default;
    static usize size_class(usize bytes);
    std::mutex mu_;
    std::unordered_map<usize, std::vector<void*>> free_lists_;
    usize live_bytes_ = 0;
};

// Unified handle returned from vlx_alloc. `from_region == true` means
// the memory will be freed in bulk by the enclosing Region.
struct MemoryHandle {
    void* ptr = nullptr;
    usize bytes = 0;
    bool from_region = false;
};

MemoryHandle vlx_alloc(usize bytes, bool persistent, usize align = 64);
void vlx_free(MemoryHandle h);

}  // namespace velox
