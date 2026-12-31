#pragma once

#include <optional>
#include <tuple>
#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include "../jit/jit.hpp"

namespace deep_gemm::ipqw {

struct Prepared {
    torch::Tensor x, qr, qr_sf, wqb_sf, sin, cos, q_result, sf_result, w_result;

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> finish(
        const std::optional<torch::Tensor>& q, const std::optional<torch::Tensor>& descale_q,
        const std::optional<torch::Tensor>& w) const {
        // Match the public out= semantics for strided destinations and input/output aliases.
        if (q) q->copy_(q_result);
        if (descale_q) descale_q->copy_(sf_result);
        if (w) w->copy_(w_result);
        return {q.value_or(q_result), descale_q.value_or(sf_result), w.value_or(w_result)};
    }
};

static Prepared prepare(
    const torch::Tensor& x, const torch::Tensor& qr, const torch::Tensor& wqb, const torch::Tensor& ww,
    const torch::Tensor& descale_qr, const torch::Tensor& descale_wqb, const torch::Tensor& rope_sin,
    const torch::Tensor& rope_cos, const std::optional<torch::Tensor>& q,
    const std::optional<torch::Tensor>& descale_q, const std::optional<torch::Tensor>& w,
    bool sparse_format = false, bool materialize = true, bool indexed = false) {
    constexpr int64_t hidden = 5120, rank = 1280, heads = 32, dim = 128, rope = 64;
    const auto device = qr.device();
    const bool meta = qr.is_meta() && runtime->get_dry_run();
    DJ_HOST_ASSERT(qr.dim() == 2 && qr.size(1) == rank && qr.element_size() == 1);
    const int64_t t = qr.size(0);
    DJ_HOST_ASSERT(t >= 1 && t <= 262144, "T must be in [1, 262144]");
    for (const auto* v : {&x, &wqb, &ww, &descale_qr, &descale_wqb, &rope_sin, &rope_cos})
        DJ_HOST_ASSERT(v->device() == device, "all inputs must reside on the same device");
    DJ_HOST_ASSERT(x.dim() == 2 && x.size(0) >= t && x.size(1) == hidden && x.scalar_type() == torch::kBFloat16);
    DJ_HOST_ASSERT(wqb.sizes() == at::IntArrayRef({heads * dim, rank}) && wqb.element_size() == 1);
    DJ_HOST_ASSERT(ww.sizes() == at::IntArrayRef({heads, hidden}) && ww.scalar_type() == torch::kBFloat16);
    if (indexed) {
        // Standalone QWK passes positions and compact rows instead of expanded sin/cos.
        const auto& ids = rope_sin;
        const auto& table = rope_cos;
        DJ_HOST_ASSERT(ids.sizes() == at::IntArrayRef({t}) && ids.scalar_type() == torch::kInt);
        DJ_HOST_ASSERT(table.dim() == 2 && table.size(1) == rope && table.scalar_type() == torch::kFloat);
        DJ_HOST_ASSERT(table.size(0) > 0 && table.size(0) <= INT32_MAX);
        DJ_HOST_ASSERT(descale_qr.sizes() == at::IntArrayRef({t, rank / 64}) && descale_qr.scalar_type() == torch::kShort);
        DJ_HOST_ASSERT(descale_qr.is_contiguous() || (descale_qr.stride(0) == 1 && descale_qr.stride(1) >= t &&
                       descale_qr.stride(1) <= INT32_MAX), "expected row or column major MX pairs");
    } else {
        DJ_HOST_ASSERT(rope_sin.sizes() == at::IntArrayRef({t, rope}) && rope_cos.sizes() == rope_sin.sizes());
        DJ_HOST_ASSERT(rope_sin.scalar_type() == torch::kFloat && rope_cos.scalar_type() == torch::kFloat);
        DJ_HOST_ASSERT(descale_qr.numel() == t * (rank / 32) && descale_qr.element_size() == 1);
    }
    DJ_HOST_ASSERT(descale_wqb.numel() == heads * dim * (rank / 32) && descale_wqb.element_size() == 1);
    if (!meta) {
        for (const auto* weight : {&wqb, &ww}) {
            DJ_HOST_ASSERT(at_npu::native::get_npu_format(*weight) == ACL_FORMAT_FRACTAL_NZ,
                           "convert wqb and ww to FRACTAL_NZ once when loading weights");
            DJ_HOST_ASSERT(weight->storage_offset() == 0 && weight->is_contiguous());
            // A narrowed view can have the logical shape of a weight but a different NZ row pitch.
            const auto storage = at_npu::native::get_npu_storage_sizes(*weight);
            const int64_t c0 = 32 / weight->element_size();
            DJ_HOST_ASSERT(storage == std::vector<int64_t>({weight->size(1) / c0, weight->size(0) / 16, 16, c0}),
                           "unexpected physical NZ weight shape");
        }
    }
    // Preserve the logical row order for strided ND views. Offset byte views of
    // MX scales can also need a fresh base address for the paired-scale DMA.
    const auto nd = [&](const torch::Tensor& v, bool scale_pairs = false) {
        if (!meta) {
            const auto fmt = at_npu::native::get_npu_format(v);
            DJ_HOST_ASSERT(fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW || fmt == ACL_FORMAT_NHWC,
                           "activation, scale and RoPE inputs must be ND");
        }
        if (indexed) {
            DJ_HOST_ASSERT(scale_pairs || v.is_contiguous(), "only query MX pairs may be transposed");
            return v;
        }
        auto result = v.contiguous();
        if (!meta && reinterpret_cast<uintptr_t>(result.data_ptr()) % 32)
            result = result.clone();
        return result;
    };
    const auto x_data = nd(x.narrow(0, 0, t)), qr_data = nd(qr);
    const auto qr_sf = nd(descale_qr, true), wqb_sf = nd(descale_wqb);
    const auto sin = nd(rope_sin), cos = nd(rope_cos);

    const auto output = [&](const std::optional<torch::Tensor>& dst, at::IntArrayRef shape, at::ScalarType type) {
        if (dst) {
            DJ_HOST_ASSERT(dst->device() == device && dst->sizes() == shape && dst->scalar_type() == type,
                           "preallocated output must have the documented device, shape and dtype");
        }
        return materialize ? torch::empty(shape, qr.options().dtype(type)) : torch::Tensor();
    };
    auto q_result = output(q, {t, heads, dim / 2}, sparse_format ? torch::kInt8 : torch::kByte);
    auto sf_result = sparse_format ? output(descale_q, {t, heads, dim / 64}, torch::kShort)
                                   : output(descale_q, {t, heads, dim / 64, 2}, torch::kByte);
    auto w_result = output(w, {t, heads}, sparse_format ? torch::kBFloat16 : torch::kFloat);
    return {x_data, qr_data, qr_sf, wqb_sf, sin, cos, q_result, sf_result, w_result};
}

} // namespace deep_gemm::ipqw
