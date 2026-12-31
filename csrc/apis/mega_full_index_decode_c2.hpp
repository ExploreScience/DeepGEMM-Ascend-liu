#pragma once

#include "index_prolog_paged_mqa_logits_topk.hpp"

namespace deep_gemm::index_prolog {

// DeepInfer allocates disjoint Index K and main KV slices within each physical
// block. With equal byte pitches, checking one period proves all pages disjoint.
static bool separate_cache_pages(const torch::Tensor& main, const torch::Tensor& index) {
    if (!main.is_alias_of(index))
        return true;
    if (main.scalar_type() != torch::kByte || index.scalar_type() != torch::kByte ||
        main.dim() != 4 || index.dim() != 4 || main.size(1) != index.size(1) ||
        (main.size(1) != 64 && main.size(1) != 128) ||
        main.stride(0) != index.stride(0) || main.stride(0) <= 0)
        return false;
    const int64_t pitch = main.stride(0);
    const auto offset = (main.storage_offset() - index.storage_offset()) % pitch;
    const auto gap = offset < 0 ? offset + pitch : offset;
    return gap >= 68 * index.size(1) && pitch - gap >= 288 * main.size(1);
}

static std::pair<torch::Tensor, torch::Tensor> decode_c2(
    const torch::Tensor& x, const torch::Tensor& qr, const torch::Tensor& wqb, const torch::Tensor& ww,
    const torch::Tensor& descale_qr, const torch::Tensor& descale_wqb, const torch::Tensor& rope_sin,
    const torch::Tensor& rope_cos, const torch::Tensor& wk, const torch::Tensor& norm_weight,
    const torch::Tensor& positions, const torch::Tensor& cos_sin_cache, const torch::Tensor& slots,
    const torch::Tensor& index_k_cache, const torch::Tensor& wkv, const torch::Tensor& wgate,
    const torch::Tensor& state_cache, const torch::Tensor& cmp_norm_weight, const torch::Tensor& start_pos,
    const torch::Tensor& cmp_cos_sin_cache, const torch::Tensor& cmp_kv_cache,
    const torch::Tensor& state_block_table, const torch::Tensor& valid_token_mask, float norm_eps,
    float softmax_scale, double eps, bool is_neox, const torch::Tensor& context_lens,
    const torch::Tensor& block_table, uint32_t max_context_len, const torch::Tensor& indices,
    uint32_t topk, const std::optional<torch::Tensor>& schedule_meta, const LinearCache& linear) {
    DJ_HOST_ASSERT(x.sizes() == at::IntArrayRef({96, 5120}) && x.is_contiguous() &&
                   qr.dim() == 2 && qr.size(0) == 96 && topk == 512);
    DJ_HOST_ASSERT(cmp_kv_cache.dim() == 4 && cmp_kv_cache.size(3) == 288 &&
                   index_k_cache.dim() == 4 && cmp_kv_cache.size(1) == index_k_cache.size(1) &&
                   cmp_kv_cache.size(0) == index_k_cache.size(0),
                   "main and index cache must share physical slot numbering");
    // Mutable buffers are live across both stages. Reject storage aliases
    // before either stage can change state.
    DJ_HOST_ASSERT(!state_cache.is_alias_of(cmp_kv_cache) && !state_cache.is_alias_of(index_k_cache) &&
                   separate_cache_pages(cmp_kv_cache, index_k_cache));
    for (const auto* dst : {&state_cache, &cmp_kv_cache, &index_k_cache}) {
        for (const auto* src : {&x, &qr, &wqb, &ww,
                                &descale_qr, &descale_wqb, &rope_sin, &rope_cos, &wk, &norm_weight,
                                &positions, &cos_sin_cache, &slots, &wkv, &wgate, &cmp_norm_weight,
                                &start_pos, &cmp_cos_sin_cache, &state_block_table, &valid_token_mask,
                                &context_lens, &block_table, &indices})
            DJ_HOST_ASSERT(!dst->is_alias_of(*src), "distinct mutable cache storage required");
        DJ_HOST_ASSERT(!schedule_meta || !dst->is_alias_of(*schedule_meta));
    }
    const auto cmp = mega_compressor::prepare(
        x.view({16, 6, 5120}), wkv, wgate, state_cache, cmp_norm_weight, start_pos, positions,
        slots, cmp_cos_sin_cache, cmp_kv_cache, state_block_table, std::nullopt, valid_token_mask,
        std::nullopt, 2, norm_eps, false, std::nullopt, std::nullopt, false, false, true, false);
    const auto result = paged_topk_impl(
        x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos, cmp.output, wk, norm_weight,
        positions, cos_sin_cache, slots, index_k_cache, softmax_scale, eps, is_neox, context_lens,
        block_table, max_context_len, indices, topk, schedule_meta, false, true, std::nullopt, 0, &cmp, 0, false, nullptr, nullptr, false, linear);
    return {result.first, cmp.output};
}

template <bool Prefill, uint32_t Ratio>
static std::pair<torch::Tensor, torch::Tensor> full_index_fixed_impl(
    const torch::Tensor& x, const torch::Tensor& qr, const torch::Tensor& wqb, const torch::Tensor& ww,
    const torch::Tensor& descale_qr, const torch::Tensor& descale_wqb, const torch::Tensor& rope_sin,
    const torch::Tensor& rope_cos, const torch::Tensor& wk, const torch::Tensor& norm_weight,
    const torch::Tensor& positions, const torch::Tensor& cos_sin_cache, const torch::Tensor& slots,
    const torch::Tensor& index_k_cache, const torch::Tensor& wkv, const std::optional<torch::Tensor>& wgate,
    const std::optional<torch::Tensor>& state_cache, const torch::Tensor& cmp_norm_weight, const std::optional<torch::Tensor>& start_pos,
    const torch::Tensor& cmp_cos_sin_cache, const torch::Tensor& cmp_kv_cache,
    const std::optional<torch::Tensor>& state_block_table, const std::optional<torch::Tensor>& cu_seqlens, const std::optional<torch::Tensor>& cu_compressed_seqlens, float norm_eps,
    float softmax_scale, double eps, bool is_neox, const torch::Tensor& context_lens,
    const torch::Tensor& block_table, uint32_t max_context_len, const torch::Tensor& indices,
    uint32_t topk, const std::optional<torch::Tensor>& schedule_meta,
    const std::optional<torch::Tensor>& kv_hidden, const std::optional<torch::Tensor>& candidate_blocks,
    uint32_t candidate_block_size, bool prefer_lower_index,
    const torch::Tensor* dense_k, const torch::Tensor* dense_sf, bool nonpaged_mqa = false,
    const LinearCache& linear = std::nullopt) {
    DJ_HOST_ASSERT(!prefer_lower_index || (Prefill && Ratio == 2));
    DJ_HOST_ASSERT(Ratio == 1 || (!kv_hidden && !candidate_blocks && !candidate_block_size));
    const auto& source = kv_hidden ? *kv_hidden : x;
    DJ_HOST_ASSERT(source.device() == x.device() &&
                   source.scalar_type() == x.scalar_type() && source.is_contiguous());
    constexpr int t = Prefill ? 4096 : 96;
    constexpr int rows = t / Ratio;
    static_assert(Prefill || Ratio == 1);
    // YOCO retains the complete KV chunk but only the suffix queries per request.
    // The input to Q/W is already compact. Never infer the phase from its length.
    DJ_HOST_ASSERT(source.sizes() == at::IntArrayRef({t, 5120}));
    DJ_HOST_ASSERT(x.dim() == 2 && x.size(1) == 5120);
    const auto queries = x.size(0);
    DJ_HOST_ASSERT(queries == t || (Prefill && Ratio == 1 && kv_hidden && candidate_blocks &&
                                   queries > 0 && queries < t));
    DJ_HOST_ASSERT(qr.dim() == 2 && qr.size(0) == queries &&
                   positions.numel() == rows && topk == 512 && cmp_cos_sin_cache.dim() == 2 &&
                   cmp_cos_sin_cache.size(1) == 64);
    DJ_HOST_ASSERT(cmp_kv_cache.dim() == 4 && cmp_kv_cache.size(3) == 288 && index_k_cache.dim() == 4 &&
                   cmp_kv_cache.size(1) == index_k_cache.size(1) && cmp_kv_cache.size(0) == index_k_cache.size(0));
    DJ_HOST_ASSERT(bool(wgate) == (Ratio == 2) && bool(state_cache) == (Ratio == 2) &&
                   bool(state_block_table) == (Ratio == 2) && bool(cu_seqlens) == Prefill &&
                   bool(cu_compressed_seqlens) == (Ratio == 2) && bool(start_pos) == (!Prefill || Ratio == 2));
    if (Prefill)
        DJ_HOST_ASSERT(cu_seqlens->dim() == 1 && cu_seqlens->numel() >= 2 && cu_seqlens->numel() <= 17);
    const auto check_dst = [&](const torch::Tensor& dst) {
        for (const auto* src : {&x, &qr, &wqb, &ww, &descale_qr, &descale_wqb, &rope_sin, &rope_cos,
                                &source, &wk, &norm_weight, &positions, &cos_sin_cache, &slots, &wkv, &cmp_norm_weight,
                                &cmp_cos_sin_cache, &context_lens, &block_table, &indices})
            DJ_HOST_ASSERT(!dst.is_alias_of(*src));
        for (const auto* src : {&start_pos, &wgate, &state_block_table, &cu_seqlens,
                                &cu_compressed_seqlens, &schedule_meta})
            DJ_HOST_ASSERT(!*src || !dst.is_alias_of(**src));
    };
    if (candidate_blocks) {
        check_dst(*candidate_blocks);
        DJ_HOST_ASSERT(!candidate_blocks->is_alias_of(cmp_kv_cache) && !candidate_blocks->is_alias_of(index_k_cache));
    }
    check_dst(cmp_kv_cache);
    check_dst(index_k_cache);
    DJ_HOST_ASSERT(separate_cache_pages(cmp_kv_cache, index_k_cache));
    if (state_cache) {
        check_dst(*state_cache);
        DJ_HOST_ASSERT(!state_cache->is_alias_of(cmp_kv_cache) && !state_cache->is_alias_of(index_k_cache));
    }
    if (dense_k) {
        // The caller owns the complete contiguous K and scale buffers through all consumers.
        // Prevalidate request starts, emitted positions and unique destinations on the CPU.
        DJ_HOST_ASSERT(dense_sf && Prefill && Ratio == 2 && prefer_lower_index &&
                       index_k_cache.size(1) == 64 && max_context_len >= 32768u && max_context_len <= 65536u);
        DJ_HOST_ASSERT(dense_k->dim() == 2 && dense_k->size(1) == 64 && dense_k->size(0) >= max_context_len &&
                       dense_k->size(0) <= INT32_MAX && dense_k->scalar_type() == torch::kInt8);
        DJ_HOST_ASSERT(dense_sf->dim() == 2 && dense_sf->size(0) == dense_k->size(0) &&
                       dense_sf->size(1) == 2 && dense_sf->scalar_type() == torch::kInt16 &&
                       !dense_sf->is_alias_of(*dense_k));
        for (const auto* dst : {dense_k, dense_sf}) {
            check_dst(*dst);
            DJ_HOST_ASSERT(dst->device() == x.device() && dst->is_contiguous() &&
                           !dst->is_alias_of(cmp_kv_cache) && !dst->is_alias_of(index_k_cache) &&
                           !dst->is_alias_of(*state_cache));
            if (!dst->is_meta())
                DJ_HOST_ASSERT(reinterpret_cast<uintptr_t>(dst->data_ptr()) % 32 == 0 &&
                               at_npu::native::get_npu_format(*dst) == ACL_FORMAT_ND);
        }
    }
    const auto starts = Prefill && Ratio == 1 ? cu_seqlens->narrow(0, 0, cu_seqlens->numel() - 1) : *start_pos;
    const auto cmp = mega_compressor::prepare(
        Prefill ? source : source.view({96, 1, 5120}), wkv, wgate, state_cache, cmp_norm_weight, starts, positions,
        slots, cmp_cos_sin_cache, cmp_kv_cache, state_block_table, cu_seqlens, std::nullopt,
        Ratio == 1 ? cu_seqlens : cu_compressed_seqlens, Ratio, norm_eps, false, std::nullopt, std::nullopt,
        false, Ratio == 2, false, false);
    const auto result = paged_topk_impl(
        x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos, cmp.output, wk, norm_weight,
        positions, cos_sin_cache, slots, index_k_cache, softmax_scale, eps, is_neox, context_lens,
        block_table, max_context_len, indices, topk, schedule_meta, false, true, candidate_blocks, candidate_block_size,
        &cmp, Ratio, prefer_lower_index, dense_k, dense_sf, nonpaged_mqa, linear);
    return {result.first, cmp.output};
}

template <bool Prefill, uint32_t Ratio>
static std::pair<torch::Tensor, torch::Tensor> full_index_fixed(
    const torch::Tensor& x, const torch::Tensor& qr, const torch::Tensor& wqb, const torch::Tensor& ww,
    const torch::Tensor& descale_qr, const torch::Tensor& descale_wqb, const torch::Tensor& rope_sin,
    const torch::Tensor& rope_cos, const torch::Tensor& wk, const torch::Tensor& norm_weight,
    const torch::Tensor& positions, const torch::Tensor& cos_sin_cache, const torch::Tensor& slots,
    const torch::Tensor& index_k_cache, const torch::Tensor& wkv, const std::optional<torch::Tensor>& wgate,
    const std::optional<torch::Tensor>& state_cache, const torch::Tensor& cmp_norm_weight, const std::optional<torch::Tensor>& start_pos,
    const torch::Tensor& cmp_cos_sin_cache, const torch::Tensor& cmp_kv_cache,
    const std::optional<torch::Tensor>& state_block_table, const std::optional<torch::Tensor>& cu_seqlens, const std::optional<torch::Tensor>& cu_compressed_seqlens, float norm_eps,
    float softmax_scale, double eps, bool is_neox, const torch::Tensor& context_lens,
    const torch::Tensor& block_table, uint32_t max_context_len, const torch::Tensor& indices,
    uint32_t topk, const std::optional<torch::Tensor>& schedule_meta,
    const std::optional<torch::Tensor>& kv_hidden, const std::optional<torch::Tensor>& candidate_blocks,
    uint32_t candidate_block_size, bool prefer_lower_index, const LinearCache& linear) {
    return full_index_fixed_impl<Prefill, Ratio>(
        x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin,
        rope_cos, wk, norm_weight, positions, cos_sin_cache, slots, index_k_cache,
        wkv, wgate, state_cache, cmp_norm_weight, start_pos, cmp_cos_sin_cache, cmp_kv_cache,
        state_block_table, cu_seqlens, cu_compressed_seqlens, norm_eps, softmax_scale, eps, is_neox,
        context_lens, block_table, max_context_len, indices, topk, schedule_meta, kv_hidden,
        candidate_blocks, candidate_block_size, prefer_lower_index, nullptr, nullptr, false, linear);
}

template <bool NonPagedMQA>
static std::pair<torch::Tensor, torch::Tensor> full_index_dense(
    const torch::Tensor& x, const torch::Tensor& qr, const torch::Tensor& wqb, const torch::Tensor& ww,
    const torch::Tensor& descale_qr, const torch::Tensor& descale_wqb, const torch::Tensor& rope_sin,
    const torch::Tensor& rope_cos, const torch::Tensor& wk, const torch::Tensor& norm_weight,
    const torch::Tensor& positions, const torch::Tensor& cos_sin_cache, const torch::Tensor& slots,
    const torch::Tensor& index_k_cache, const torch::Tensor& wkv, const std::optional<torch::Tensor>& wgate,
    const std::optional<torch::Tensor>& state_cache, const torch::Tensor& cmp_norm_weight, const std::optional<torch::Tensor>& start_pos,
    const torch::Tensor& cmp_cos_sin_cache, const torch::Tensor& cmp_kv_cache,
    const std::optional<torch::Tensor>& state_block_table, const std::optional<torch::Tensor>& cu_seqlens, const std::optional<torch::Tensor>& cu_compressed_seqlens, float norm_eps,
    float softmax_scale, double eps, bool is_neox, const torch::Tensor& context_lens,
    const torch::Tensor& block_table, uint32_t max_context_len, const torch::Tensor& indices,
    uint32_t topk, const std::optional<torch::Tensor>& schedule_meta,
    const std::optional<torch::Tensor>& kv_hidden, const std::optional<torch::Tensor>& candidate_blocks,
    uint32_t candidate_block_size, bool prefer_lower_index,
    const torch::Tensor& dense_k, const torch::Tensor& dense_sf) {
    return full_index_fixed_impl<true, 2>(
        x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin,
        rope_cos, wk, norm_weight, positions, cos_sin_cache, slots, index_k_cache,
        wkv, wgate, state_cache, cmp_norm_weight, start_pos, cmp_cos_sin_cache, cmp_kv_cache,
        state_block_table, cu_seqlens, cu_compressed_seqlens, norm_eps, softmax_scale, eps, is_neox,
        context_lens, block_table, max_context_len, indices, topk, schedule_meta, kv_hidden,
        candidate_blocks, candidate_block_size, prefer_lower_index, &dense_k, &dense_sf, NonPagedMQA);
}

static void register_decode_c2(pybind11::module_& m) {
    namespace py = pybind11;
    m.attr("mega_full_index_shared_pages") = true;
    m.def("mega_full_index_decode_c2", &decode_c2, R"doc(
Fixed NextN C2 + index K/QW + paged MQA + sorted TopK on Ascend 950 (32 Cubes).
Returns (logical_topk_indices, pre_rope_kv). Updates state_cache, cmp_kv_cache
and index_k_cache in place. x is contiguous BF16 [96,5120] in 16 groups of six.
Within each group validity is uniform, positions consecutive, state block constant.
Use -1 slots on non-emitting or padded rows. Both caches use the same physical
slots. positions is compressed RoPE metadata, start_pos is raw token positions.
Main RoPE is interleaved 64. is_neox applies only to the index path.
)doc", py::kw_only(), py::arg("x"), py::arg("qr"), py::arg("wqb"), py::arg("ww"),
          py::arg("descale_qr"), py::arg("descale_wqb"), py::arg("rope_sin"), py::arg("rope_cos"),
          py::arg("wk"), py::arg("norm_weight"), py::arg("positions"), py::arg("cos_sin_cache"),
          py::arg("slots"), py::arg("index_k_cache"), py::arg("wkv"), py::arg("wgate"),
          py::arg("state_cache"), py::arg("cmp_norm_weight"), py::arg("start_pos"),
          py::arg("cmp_cos_sin_cache"), py::arg("cmp_kv_cache"), py::arg("state_block_table"),
          py::arg("valid_token_mask"), py::arg("norm_eps") = 1e-6f, py::arg("softmax_scale"),
          py::arg("eps"), py::arg("is_neox") = false, py::arg("context_lens"), py::arg("block_table"),
          py::arg("max_context_len"), py::arg("indices"), py::arg("topk") = 512,
          py::arg("schedule_meta") = py::none(), py::arg("_linear") = py::none());
    m.attr("mega_full_index_decode_c1_candidates") = true;
    m.attr("mega_full_index_prefill_c1_candidates") = true;
    m.attr("mega_full_index_prefill_c1_yoco") = true;
    m.attr("mega_full_index_prefill_c2_tie_break") = true;
    const auto bind = [&](const char* name, auto fn) {
        m.def(name, fn, "Fixed paged five-way index. Returns logical TopK and pre-RoPE KV. "
                        "Prefill C2 only: prefer_lower_index=True resolves ties by logical index "
                        "like local dense MQA TopK. The default retains DeepSelect page order.",
              py::kw_only(), py::arg("x"), py::arg("qr"), py::arg("wqb"), py::arg("ww"),
          py::arg("descale_qr"), py::arg("descale_wqb"), py::arg("rope_sin"), py::arg("rope_cos"),
          py::arg("wk"), py::arg("norm_weight"), py::arg("positions"), py::arg("cos_sin_cache"),
          py::arg("slots"), py::arg("index_k_cache"), py::arg("wkv"), py::arg("wgate") = py::none(),
          py::arg("state_cache") = py::none(), py::arg("cmp_norm_weight"), py::arg("start_pos") = py::none(),
          py::arg("cmp_cos_sin_cache"), py::arg("cmp_kv_cache"), py::arg("state_block_table") = py::none(),
          py::arg("cu_seqlens") = py::none(), py::arg("cu_compressed_seqlens") = py::none(), py::arg("norm_eps") = 1e-6f, py::arg("softmax_scale"),
          py::arg("eps"), py::arg("is_neox") = false, py::arg("context_lens"), py::arg("block_table"),
          py::arg("max_context_len"), py::arg("indices"), py::arg("topk") = 512,
          py::arg("schedule_meta") = py::none(), py::arg("kv_hidden") = py::none(),
          py::arg("candidate_blocks") = py::none(), py::arg("candidate_block_size") = 0,
          py::arg("prefer_lower_index") = false, py::arg("_linear") = py::none());
    };
    bind("mega_full_index_decode_c1", &full_index_fixed<false, 1>);
    bind("mega_full_index_prefill_c1", &full_index_fixed<true, 1>);
    bind("mega_full_index_prefill_c2", &full_index_fixed<true, 2>);
    // Both producers materialize continuous K and scale. Only the MQA read path differs.
    auto bind_shared = [&](const char* name, auto fn, const char* doc) {
        m.def(name, fn, doc,
              py::kw_only(), py::arg("x"), py::arg("qr"), py::arg("wqb"), py::arg("ww"),
              py::arg("descale_qr"), py::arg("descale_wqb"), py::arg("rope_sin"), py::arg("rope_cos"),
              py::arg("wk"), py::arg("norm_weight"), py::arg("positions"), py::arg("cos_sin_cache"),
              py::arg("slots"), py::arg("index_k_cache"), py::arg("wkv"), py::arg("wgate") = py::none(),
              py::arg("state_cache") = py::none(), py::arg("cmp_norm_weight"), py::arg("start_pos") = py::none(),
              py::arg("cmp_cos_sin_cache"), py::arg("cmp_kv_cache"), py::arg("state_block_table") = py::none(),
              py::arg("cu_seqlens") = py::none(), py::arg("cu_compressed_seqlens") = py::none(), py::arg("norm_eps") = 1e-6f, py::arg("softmax_scale"),
              py::arg("eps"), py::arg("is_neox") = false, py::arg("context_lens"), py::arg("block_table"),
              py::arg("max_context_len"), py::arg("indices"), py::arg("topk") = 512,
              py::arg("schedule_meta") = py::none(), py::arg("kv_hidden") = py::none(),
              py::arg("candidate_blocks") = py::none(), py::arg("candidate_block_size") = 0,
              py::arg("prefer_lower_index") = true, py::arg("dense_k"), py::arg("dense_sf"));
    };
    bind_shared("mega_full_index_prefill_c2_dense", &full_index_dense<false>,
                "Paged MQA with shared K output. Provide disjoint dense_k and dense_sf output buffers.");
    bind_shared("mega_full_index_prefill_c2_nonpaged", &full_index_dense<true>,
                "Continuous MQA with shared K output. Use cumulative compressed offsets in indices. "
                "Provide disjoint dense_k and dense_sf output buffers for all requests.");
}

} // namespace deep_gemm::index_prolog
