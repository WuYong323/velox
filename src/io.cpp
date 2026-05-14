#include "velox/io.h"
#include "velox/common.h"

#include <cstdint>
#include <cstring>
#include <fstream>

namespace velox::io {

namespace {
constexpr char kMagic[4] = {'V', 'L', 'X', 'P'};
constexpr std::uint32_t kVersion = 1;
}  // namespace

void save_params(const optim::ParamMap& params, const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    VLX_CHECK(f.good(), "save_params: cannot open " << path);

    f.write(kMagic, 4);
    f.write(reinterpret_cast<const char*>(&kVersion), 4);
    std::uint64_t n = params.size();
    f.write(reinterpret_cast<const char*>(&n), 8);

    for (const auto& kv : params) {
        const std::string& name = kv.first;
        const Tensor& t = kv.second;

        std::uint32_t nl = static_cast<std::uint32_t>(name.size());
        f.write(reinterpret_cast<const char*>(&nl), 4);
        f.write(name.data(), nl);

        std::uint8_t dt = static_cast<std::uint8_t>(t.dtype());
        f.write(reinterpret_cast<const char*>(&dt), 1);

        std::uint32_t rank = static_cast<std::uint32_t>(t.ndim());
        f.write(reinterpret_cast<const char*>(&rank), 4);
        for (i64 d : t.shape()) {
            f.write(reinterpret_cast<const char*>(&d), 8);
        }

        Tensor tc = t.contiguous();
        usize bytes = tc.numel() * dtype_size(tc.dtype());
        f.write(reinterpret_cast<const char*>(tc.storage()->data()),
                static_cast<std::streamsize>(bytes));
    }

    VLX_CHECK(f.good(), "save_params: write error on " << path);
}

optim::ParamMap load_params(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    VLX_CHECK(f.good(), "load_params: cannot open " << path);

    char magic[4];
    f.read(magic, 4);
    VLX_CHECK(std::memcmp(magic, kMagic, 4) == 0,
              "load_params: bad magic in " << path);
    std::uint32_t ver = 0;
    f.read(reinterpret_cast<char*>(&ver), 4);
    VLX_CHECK(ver == kVersion, "load_params: unsupported version " << ver);
    std::uint64_t n = 0;
    f.read(reinterpret_cast<char*>(&n), 8);

    optim::ParamMap out;
    out.reserve(n);
    for (std::uint64_t i = 0; i < n; ++i) {
        std::uint32_t nl = 0;
        f.read(reinterpret_cast<char*>(&nl), 4);
        std::string name(nl, '\0');
        f.read(&name[0], nl);

        std::uint8_t dt = 0;
        f.read(reinterpret_cast<char*>(&dt), 1);
        DType dtype = static_cast<DType>(dt);

        std::uint32_t rank = 0;
        f.read(reinterpret_cast<char*>(&rank), 4);
        Shape sh(rank);
        for (std::uint32_t k = 0; k < rank; ++k) {
            i64 d = 0;
            f.read(reinterpret_cast<char*>(&d), 8);
            sh[k] = d;
        }

        Tensor t(sh, dtype, /*persistent=*/true);
        usize bytes = t.numel() * dtype_size(dtype);
        f.read(reinterpret_cast<char*>(t.storage()->data()),
               static_cast<std::streamsize>(bytes));

        out[name] = t;
    }

    VLX_CHECK(f.good() || f.eof(), "load_params: read error on " << path);
    return out;
}

}  // namespace velox::io
