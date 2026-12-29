#pragma once

#include <deep_gemm/layout/sparse_mqa_logits.hpp>

namespace deep_gemm::index_mqa {

// Only the fused QW path appends one word per query plus a split-row count.
// Bits 0..15 hold the valid compacted length, bit 16 marks a split row.
inline constexpr uint32_t kSplitRowFlag = 1u << 16;

} // namespace deep_gemm::index_mqa
