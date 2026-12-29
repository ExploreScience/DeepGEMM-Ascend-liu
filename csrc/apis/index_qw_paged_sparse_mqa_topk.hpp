#pragma once

#include "attention.hpp"
#include "../jit_kernels/index_qw_paged_sparse_mqa_topk.hpp"
#include "indexer_prologue_qw.hpp"

namespace deep_gemm::qw_paged_sparse {

static torch::Tensor prepare_metadata(
    const torch::Tensor& context_lens, const torch::Tensor& block_table, const torch::Tensor& indices,
    uint32_t page_kv, const torch::Tensor& sparse_kv_block_indices,
    at::ScalarType qk_dtype, uint32_t sparse_block_kv) {
    using namespace layout::paged_sparse_mqa_logits;
    DJ_HOST_ASSERT(qk_dtype == kPackedFP4);
    attention_api::validate_sparse_indices(sparse_kv_block_indices, qk_dtype, sparse_block_kv);
    const auto [num_q_tokens, num_max_sparse_blocks] = get_shape<2>(sparse_kv_block_indices);
    const bool is_fp4 = qk_dtype == kPackedFP4;
    DJ_HOST_ASSERT(page_kv == 64 or page_kv == 128);
    DJ_HOST_ASSERT(num_max_sparse_blocks % (page_kv / sparse_block_kv) == 0);
    const uint32_t num_ai_cores = runtime->get_num_sms();
    DJ_HOST_ASSERT(context_lens.dim() == 1 and context_lens.numel() == num_q_tokens and
                   context_lens.scalar_type() == torch::kInt and context_lens.is_contiguous());
    DJ_HOST_ASSERT(indices.dim() == 1 and indices.numel() == num_q_tokens and
                   indices.scalar_type() == torch::kInt and indices.is_contiguous());
    DJ_HOST_ASSERT(block_table.dim() == 2 and block_table.size(0) == num_q_tokens and block_table.size(1) > 0);
    DJ_HOST_ASSERT(block_table.scalar_type() == torch::kInt and block_table.stride(1) == 1);
    DJ_HOST_ASSERT(block_table.stride(0) <= std::numeric_limits<uint32_t>::max());
    DJ_HOST_ASSERT(context_lens.device() == sparse_kv_block_indices.device() and
                   block_table.device() == sparse_kv_block_indices.device() and indices.device() == sparse_kv_block_indices.device());
    const c10::OptionalDeviceGuard device_guard(runtime->get_dry_run() ? std::nullopt : std::make_optional(sparse_kv_block_indices.device()));
    const PagedSparseMQALayout layout(num_q_tokens, num_max_sparse_blocks, sparse_block_kv, page_kv, num_ai_cores, is_fp4);
    const auto options = sparse_kv_block_indices.options().dtype(torch::kByte);
    auto metadata = torch::empty({static_cast<int64_t>(metadata_bytes(layout))}, options);
    const uint64_t range_costs_offset = align(num_q_tokens * sizeof(QBlockStats), kMetadataAlignmentBytes);
    auto scratch = torch::empty({static_cast<int64_t>(range_costs_offset + align(2 * num_ai_cores * sizeof(uint64_t), kMetadataAlignmentBytes))}, options);
    // Scratch is allocated and consumed on the current stream; only metadata survives prepare.
    launch_prepare(layout, sparse_kv_block_indices.data_ptr(), context_lens.data_ptr(),
        indices.data_ptr(), block_table.data_ptr(), runtime->get_dry_run() ? nullptr : metadata.data_ptr<uint8_t>(), scratch.data_ptr(),
        runtime->get_dry_run() ? nullptr : scratch.data_ptr<uint8_t>() + range_costs_offset, block_table.stride(0));
    return metadata;
}

static torch::Tensor select_paged_sparse(
    const std::pair<torch::Tensor, std::optional<torch::Tensor>>& q,
    const torch::Tensor& raw_kv, const torch::Tensor& weights,
    const torch::Tensor& metadata, bool is_first, uint32_t num_max_sparse_blocks, uint32_t sparse_block_kv, uint32_t topk,
    const PagedSparseProjection& projection) {
    using namespace layout::paged_sparse_mqa_logits;
    const auto& q_data = q.first;
    DJ_HOST_ASSERT(q_data.dim() == 4 and q_data.size(1) == 1);
    const uint32_t num_q_tokens = q_data.size(0);
    const uint32_t num_heads = q_data.size(2);
    DJ_HOST_ASSERT(num_q_tokens > 0);
    const bool is_fp4 = q_data.scalar_type() == kPackedFP4;
    const uint32_t qk_data_bytes = is_fp4 ? kHeadDim / 2 : kHeadDim;
    const uint32_t token_bytes = qk_data_bytes + kSparseSFBytes;
    DJ_HOST_ASSERT(num_heads > 0 and num_heads <= kNumMaxHeads and num_heads % 4 == 0);
    DJ_HOST_ASSERT(sparse_block_kv == 8 or sparse_block_kv == 16);
    DJ_HOST_ASSERT(topk > 0 and topk <= 4096, "paged sparse MQA TopK expects 1 <= topk <= 4096");

    attention_api::check_sparse_mqa_q_and_weights(q_data, q.second, weights, num_q_tokens, num_heads);
    const auto& sf_q = q.second.value();

    // MQA pages store [page DATA | page SF], matching use_ascend_kv_layout=False.
    // The 4D shape describes page capacity, not interleaved token strides.
    DJ_HOST_ASSERT(raw_kv.device() == q_data.device() and raw_kv.dim() == 4 and
                   raw_kv.scalar_type() == torch::kByte);
    const uint32_t page_kv = raw_kv.size(1);
    DJ_HOST_ASSERT(page_kv == 64 or page_kv == 128);
    DJ_HOST_ASSERT(num_max_sparse_blocks % (page_kv / sparse_block_kv) == 0);
    DJ_HOST_ASSERT(raw_kv.size(0) > 0 and raw_kv.size(2) == 1 and
                   raw_kv.size(3) == token_bytes);
    DJ_HOST_ASSERT(raw_kv.stride(3) == 1 and raw_kv.stride(1) == token_bytes and
                   raw_kv.stride(0) >= static_cast<int64_t>(page_kv) * token_bytes and
                   raw_kv.stride(0) % kSparseSFBytes == 0);
    DJ_HOST_ASSERT(raw_kv.size(0) <= std::numeric_limits<uint32_t>::max() / page_kv);

    const PagedSparseMQALayout layout(
        num_q_tokens, num_max_sparse_blocks, sparse_block_kv, page_kv,
        static_cast<uint32_t>(runtime->get_num_sms()), is_fp4);
    DJ_HOST_ASSERT(metadata.device() == q_data.device() and metadata.scalar_type() == torch::kByte and
                   metadata.dim() == 1 and metadata.is_contiguous() and
                   metadata.numel() == static_cast<int64_t>(metadata_bytes(layout)),
                   "metadata does not match the current paged sparse MQA configuration");
    const c10::OptionalDeviceGuard device_guard(runtime->get_dry_run() ? std::nullopt : std::make_optional(q_data.device()));
    const uint32_t num_logits = num_max_sparse_blocks * sparse_block_kv;
    const uint32_t output_stride = align(topk, 8u);
    auto output = torch::empty_strided({num_q_tokens, topk}, {output_stride, 1}, q_data.options().dtype(torch::kInt));
    uint32_t work_stride = 0;
    torch::Tensor workspace;
    if (num_logits > topk) {
        work_stride = align(num_logits, 16u);
        workspace = torch::empty({num_q_tokens, work_stride}, q_data.options().dtype(torch::kBFloat16));
    }
    // FIRST/REUSE is host-owned; the storage itself carries no device-visible phase.
    const auto launch = [&](bool first) {
        launch_fused(layout, first, num_heads, weights.stride(0), output_stride,
            raw_kv.stride(0), q_data.data_ptr(), sf_q.data_ptr(), raw_kv.data_ptr(), weights.data_ptr(),
            output.data_ptr(), runtime->get_dry_run() ? nullptr : metadata.data_ptr<uint8_t>(),
            topk, work_stride, workspace.defined() ? workspace.data_ptr() : nullptr, projection);
    };
    launch(is_first);
    if (runtime->get_dry_run())
        launch(!is_first);
    return output;
}

static torch::Tensor forward(
    const torch::Tensor& x, const torch::Tensor& qr, const torch::Tensor& wqb, const torch::Tensor& ww,
    const torch::Tensor& descale_qr, const torch::Tensor& descale_wqb, const torch::Tensor& rope_sin,
    const torch::Tensor& rope_cos, const torch::Tensor& kv_cache, const torch::Tensor& metadata, bool is_first,
    uint32_t num_max_sparse_blocks, uint32_t sparse_block_kv, uint32_t topk, float softmax_scale, bool sorted_index) {
    const auto device = qr.device();
    const bool meta = qr.is_meta() && runtime->get_dry_run();
    DJ_HOST_ASSERT(meta || device.type() == c10::DeviceType::PrivateUse1, "paged QW requires an NPU");
    const c10::OptionalDeviceGuard guard(meta ? std::nullopt : std::optional(device));
    DJ_HOST_ASSERT(runtime->get_npu_arch() == 3510, "index_qw_paged_sparse_mqa_topk requires dav-3510");
    DJ_HOST_ASSERT(sorted_index && std::isfinite(softmax_scale));
    for (const auto* v : {&qr, &wqb})
        DJ_HOST_ASSERT(v->scalar_type() == torch::kFloat8_e4m3fn || v->scalar_type() == torch::kByte);
    const auto a = ipqw::prepare(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos,
                                 std::nullopt, std::nullopt, std::nullopt, /*sparse_format=*/true);
    const auto addr = [meta](const torch::Tensor& v) -> void* { return meta ? nullptr : v.data_ptr(); };
    const PagedSparseProjection projection{addr(a.x), addr(a.qr), addr(wqb), addr(ww), addr(a.qr_sf),
                                            addr(a.wqb_sf), addr(a.sin), addr(a.cos), softmax_scale};
    return select_paged_sparse(
        {a.q_result.unsqueeze(1), a.sf_result.unsqueeze(1)}, kv_cache, a.w_result, metadata, is_first,
        num_max_sparse_blocks, sparse_block_kv, topk, projection);
}

static void register_apis(pybind11::module_& m) {
    m.def("_get_index_qw_paged_sparse_mqa_metadata", &prepare_metadata);
    m.def("_index_qw_paged_sparse_mqa_topk", &forward);
}

} // namespace deep_gemm::qw_paged_sparse
