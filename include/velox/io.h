// velox/io.h — checkpoint persistence.
//
// .vlx format (v1 — Phase 0 prototype):
//
//   +-------------------------+
//   | magic: "VLXP" (4 bytes) |
//   | version: u32 (= 1)      |
//   | n_tensors: u64          |
//   +-------------------------+
//   | tensor record 1         |
//   | ...                     |
//   | tensor record N         |
//   +-------------------------+
//
//   tensor record:
//     name_len: u32
//     name:     char[name_len]
//     dtype:    u8        (F32=0, I64=1)
//     rank:     u32
//     shape:    i64[rank]
//     data:     bytes (numel * dtype_size)
//
// This is the prototype seed of the larger ".vlx single-binary deployment"
// design (training weights + IR + minimal runtime in one signed file). Phase 0
// covers only the weights portion; IR + signing land in P2/P3.
#pragma once

#include "velox/optim.h"
#include <string>

namespace velox::io {

void save_params(const optim::ParamMap& params, const std::string& path);
optim::ParamMap load_params(const std::string& path);

}  // namespace velox::io
