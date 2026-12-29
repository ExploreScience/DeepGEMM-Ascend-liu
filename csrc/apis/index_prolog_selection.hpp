#pragma once

#include "index_prolog.hpp"
#include "../utils/dtype.hpp"
#include "../utils/math.hpp"

namespace deep_gemm::index_prolog {

static uint32_t check_candidate_output(const std::optional<torch::Tensor>& blocks,
                                       const torch::Tensor& q, uint32_t heads, uint32_t dim,
                                       uint32_t max_length, uint32_t topk, uint32_t block_size) {
    if (!blocks.has_value()) {
        DJ_HOST_ASSERT(block_size == 0, "candidate_block_size requires candidate_blocks");
        return 0;
    }
    DJ_HOST_ASSERT(q.scalar_type() == kPackedFP4 && heads == 32 && dim == 128 && topk == 512,
                   "candidate MQA requires FP4, 32 heads, head_dim=128 and topk=512");
    DJ_HOST_ASSERT((block_size == 8 || block_size == 16) && max_length <= 32768u * block_size,
                   "candidate MQA supports block size 8/16 and up to 32768 blocks per row");
    const auto& out = *blocks;
    DJ_HOST_ASSERT(out.dim() == 2 && out.size(0) == q.size(0) && out.size(1) > 0 &&
                   out.size(1) <= 4096 && out.size(1) % 8 == 0 && out.is_contiguous() &&
                   out.scalar_type() == torch::kInt && out.device() == q.device(),
                   "candidate_blocks must be contiguous int32 [Q, Kblocks] on Q's device, Kblocks multiple of 8");
    return static_cast<uint32_t>(out.size(1));
}

static std::pair<bool, uint32_t> dense_mqa_tile(uint32_t heads, uint32_t rows, uint32_t max_length,
                                                uint32_t topk, uint32_t blocks) {
    const bool long_row = heads == 32 && max_length > 8192 && (max_length <= 32768 || topk == 512);
    const bool compact = topk && ((heads >= 32 && max_length <= 8192) || long_row) && rows >= 4u * blocks;
    return {compact, topk && (!compact || long_row) ? heads : 64u / heads * heads};
}

static uint32_t paged_select_mode(uint32_t heads, uint32_t topk, uint32_t max_context_len) {
    uint32_t select_mode = 0;
    if (topk) {
        if (max_context_len <= topk)
            select_mode = 4;  // All valid positions are selected.
        else if (max_context_len <= 8192)
            select_mode = 1;  // Full row fits in UB.
        else if (heads == 32 && topk == 512)
            select_mode = 2;  // Streaming 512-way selection.
        else
            select_mode = 3;  // General streaming selection.
    }
    return select_mode;
}

} // namespace deep_gemm::index_prolog
