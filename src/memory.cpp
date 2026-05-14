#include "velox/memory.h"

#include <algorithm>
#include <cstdlib>
#include <new>

namespace velox {

namespace {
// Thread-local stack of active regions. Each thread has its own — no global
// contention. Allocations made on thread A inside region R stay tied to R.
thread_local std::vector<Region*> g_active;
}  // namespace

Region::Region(usize slab_bytes) : slab_bytes_(slab_bytes) {
    slabs_.emplace_back(new unsigned char[slab_bytes_]);
}

Region::~Region() = default;

void* Region::alloc(usize bytes, usize align) {
    if (bytes == 0) return nullptr;
    usize cur = (cursor_ + align - 1) & ~(align - 1);
    if (cur + bytes > slab_bytes_) {
        usize need = std::max(bytes + align, slab_bytes_);
        slabs_.emplace_back(new unsigned char[need]);
        slab_bytes_ = need;
        cursor_ = 0;
        cur = 0;
    }
    void* p = slabs_.back().get() + cur;
    cursor_ = cur + bytes;
    bytes_used_ += bytes;
    return p;
}

usize Region::bytes_reserved() const {
    return slabs_.size() * slab_bytes_;
}

Region* Region::current() {
    return g_active.empty() ? nullptr : g_active.back();
}
void Region::push_active() { g_active.push_back(this); }
void Region::pop_active() {
    if (!g_active.empty() && g_active.back() == this) {
        g_active.pop_back();
    }
}

// ---- SlabPool ----

SlabPool& SlabPool::instance() {
    static SlabPool s;
    return s;
}

usize SlabPool::size_class(usize bytes) {
    usize n = 64;
    while (n < bytes) n <<= 1;
    return n;
}

void* SlabPool::alloc(usize bytes, usize align) {
    if (bytes == 0) return nullptr;
    usize cls = size_class(bytes);
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = free_lists_.find(cls);
        if (it != free_lists_.end() && !it->second.empty()) {
            void* p = it->second.back();
            it->second.pop_back();
            live_bytes_ += cls;
            return p;
        }
    }
#if defined(_WIN32)
    void* p = _aligned_malloc(cls, align);
#else
    void* p = nullptr;
    if (posix_memalign(&p, align, cls) != 0) p = nullptr;
#endif
    VLX_CHECK(p != nullptr, "SlabPool: out of memory for " << cls << " bytes");
    {
        std::lock_guard<std::mutex> lk(mu_);
        live_bytes_ += cls;
    }
    return p;
}

void SlabPool::free(void* p, usize bytes) {
    if (!p) return;
    usize cls = size_class(bytes);
    std::lock_guard<std::mutex> lk(mu_);
    free_lists_[cls].push_back(p);
    live_bytes_ -= cls;
}

MemoryHandle vlx_alloc(usize bytes, bool persistent, usize align) {
    MemoryHandle h;
    h.bytes = bytes;
    Region* r = Region::current();
    if (!persistent && r) {
        h.ptr = r->alloc(bytes, align);
        h.from_region = true;
    } else {
        h.ptr = SlabPool::instance().alloc(bytes, align);
        h.from_region = false;
    }
    return h;
}

void vlx_free(MemoryHandle h) {
    if (!h.ptr) return;
    if (h.from_region) return;  // released wholesale when Region dies
    SlabPool::instance().free(h.ptr, h.bytes);
}

}  // namespace velox
