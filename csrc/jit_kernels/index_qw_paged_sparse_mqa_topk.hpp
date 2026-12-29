#pragma once

#include "paged_sparse_mqa_logits.hpp"

namespace deep_gemm::qw_paged_sparse {

// Preserve every RC3 offset. Only the fused prepare/consume pair owns this trailer.
static uint64_t metadata_bytes(const PagedSparseMQALayout& layout) {
    const uint64_t words = static_cast<uint64_t>(layout.num_q_tokens) + 1;
    return layout.size_bytes + align(words * sizeof(uint32_t), layout::sparse_mqa::kMetadataAlignmentBytes);
}

static void launch_prepare(
    const PagedSparseMQALayout& layout, void* sparse_kv_block_indices, void* context_lens, void* indices, void* block_table,
    uint8_t* metadata, void* q_block_stats, void* range_costs, uint32_t block_table_stride
) {
    using namespace layout::paged_sparse_mqa_logits;
    // Prepare and pack one balanced range per AI core in a single launch.
    const uint32_t num_ranges = 2 * layout.num_ai_cores;
    const auto prepare_code = std::format(R"(
#include <deep_gemm/index_mqa/paged_sparse_mqa_logits_metadata.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::index_mqa::paged_sparse_mqa_logits_metadata::paged_sparse_mqa_prepare_impl<{}, {}, {}, {}, {}>);
}}
)",
        layout.num_max_sparse_blocks, layout.sparse_block_kv, layout.page_kv, get_split_kv(true, layout.is_fp4), num_ranges);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("index_qw_paged_sparse_prepare", prepare_code);
        return;
    }
    const auto prepare = jit->compile("index_qw_paged_sparse_prepare", prepare_code);
    jit->launch(prepare, {.num_blocks = num_ranges}, sparse_kv_block_indices, context_lens, indices, block_table,
                metadata + layout.physical_blocks_offset, metadata, q_block_stats, range_costs,
                static_cast<uint64_t>(layout.num_q_tokens), static_cast<uint64_t>(block_table_stride),
                metadata + layout.kv_splits_offset, metadata + layout.size_bytes);
}

struct PagedSparseProjection {
    void *x, *qr, *wqb, *ww, *qr_sf, *wqb_sf, *sin, *cos;
    float scale;
};

static void launch_fused(
    const PagedSparseMQALayout& layout, bool is_first, uint32_t num_heads,
    uint32_t weights_stride, uint32_t output_stride, uint64_t page_stride,
    void* q, void* sf_q, void* raw_kv, void* weights, void* output, uint8_t* metadata,
    uint32_t topk, uint32_t work_stride, void* workspace, const PagedSparseProjection& projection
) {
    using namespace layout::paged_sparse_mqa_logits;
    DJ_HOST_ASSERT(topk && layout.is_fp4 && num_heads == 32 && weights_stride == 32);
    const bool all_fit = layout.num_max_sparse_blocks * layout.sparse_block_kv <= topk;
    if (all_fit && !is_first) {
        const auto code = R"(
#include <deep_gemm/index_mqa/paged_sparse_mqa_logits.hpp>
static void __instantiate() {
    auto p = reinterpret_cast<void*>(&deep_gemm::index_mqa::paged_sparse_mqa_all_indices<0>);
}
)";
        constexpr char name[] = "index_qw_paged_sparse_all_indices";
        if (runtime->get_dry_run()) {
            jit->compile_without_load(name, code);
            return;
        }
        const auto kernel = jit->compile(name, code);
        const uint32_t cores = std::min<uint32_t>(layout.num_q_tokens,
            layout.num_ai_cores * jit->device.get_num_vec_cores_per_ai_core());
        jit->launch(kernel, {.num_blocks = static_cast<int>(cores), .num_ubuf_bytes = align(topk * 4u, 256u)},
                    layout.num_q_tokens, topk, output_stride, metadata + layout.size_bytes, output);
        return;
    }
    const uint32_t width = layout.num_max_sparse_blocks * layout.sparse_block_kv;
    const bool short_first = is_first && !all_fit &&
                             layout.sparse_block_kv == 8 && width <= 2048 && topk <= 1024;
    // When all columns fit, FIRST still has to pack KV, but neither phase needs Q/W.
    if (!all_fit) {
        const auto code = std::format(R"(
#include <deep_gemm/index_qw_paged_sparse_mqa_topk.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::qw_paged_sparse::kernel<{}, {}, {}, {}, {}>);
}}
)", is_first, layout.sparse_block_kv,
            is_first ? page_stride : kCompactPageTokens * (64 + kSparseSFBytes),
            is_first ? layout.page_kv : kCompactPageTokens, short_first ? 2048u : kMaxOutputTokens);
        constexpr auto name = "index_qw_paged_sparse_mqa_topk";
        if (runtime->get_dry_run()) {
            jit->compile_without_load(name, code);
            return;
        }
        const auto kernel = jit->compile(name, code);
        const auto& p = projection;
        jit->launch(kernel, {.num_blocks = layout.num_ai_cores, .num_ubuf_bytes = kSparseUBBytes},
                    p.x, p.qr, p.wqb, p.ww, p.qr_sf, p.wqb_sf, p.sin, p.cos, p.scale,
                    q, sf_q, weights, raw_kv, metadata + layout.compact_offset, output,
                    metadata + layout.physical_blocks_offset, metadata, metadata + layout.kv_splits_offset,
                    layout.num_q_tokens, topk, output_stride, work_stride, workspace, metadata + layout.size_bytes);
        return;
    }
    const auto code = std::format(R"(
#include <deep_gemm/index_mqa/paged_sparse_mqa_logits.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::index_mqa::prepare_all_indices<true, true, 32, {}, {}, {}, true, true>);
}}
)",
        layout.sparse_block_kv, page_stride, layout.page_kv);
    constexpr auto name = "index_qw_paged_sparse_first_all_indices";
    if (runtime->get_dry_run()) {
        jit->compile_without_load(name, code);
        return;
    }
    const auto kernel = jit->compile(name, code);
    jit->launch(kernel, {.num_blocks = layout.num_ai_cores, .num_ubuf_bytes = kSparseUBBytes},
                weights_stride, output_stride, q, sf_q, raw_kv, metadata + layout.compact_offset, weights, output,
                metadata + layout.physical_blocks_offset, metadata, metadata + layout.kv_splits_offset,
                layout.num_q_tokens, topk, work_stride, workspace, metadata + layout.size_bytes);
}

} // namespace deep_gemm::qw_paged_sparse
