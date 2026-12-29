#pragma once

#include <algorithm>
#include <climits>
#include <cmath>
#include <optional>
#include <vector>
#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include "../jit/jit.hpp"

namespace deep_gemm::index_k {

static bool validate(
    const torch::Tensor& latent, const torch::Tensor& wk, const torch::Tensor& norm_weight,
    const torch::Tensor& positions, const torch::Tensor& cos_sin, const torch::Tensor& slots,
    const torch::Tensor& cache, double eps) {
    const auto device = latent.device();
    const bool meta = latent.is_meta() && runtime->get_dry_run();
    for (const auto* t : {&wk, &norm_weight, &positions, &cos_sin, &slots, &cache})
        DJ_HOST_ASSERT(t->device() == device);
    DJ_HOST_ASSERT(latent.dim() == 2 && latent.scalar_type() == torch::kBFloat16 && latent.stride(1) == 1);
    const int64_t t = latent.size(0), h = latent.size(1);
    DJ_HOST_ASSERT(t <= INT32_MAX && h > 0 && h <= INT32_MAX && h % 16 == 0);
    DJ_HOST_ASSERT(wk.sizes() == at::IntArrayRef({128, h}) && wk.scalar_type() == torch::kBFloat16);
    DJ_HOST_ASSERT(norm_weight.sizes() == at::IntArrayRef({128}) && norm_weight.is_contiguous());
    DJ_HOST_ASSERT(norm_weight.scalar_type() == torch::kBFloat16);
    DJ_HOST_ASSERT(positions.sizes() == at::IntArrayRef({t}) && positions.is_contiguous());
    DJ_HOST_ASSERT(positions.scalar_type() == torch::kInt || positions.scalar_type() == torch::kLong);
    DJ_HOST_ASSERT(cos_sin.dim() == 2 && cos_sin.scalar_type() == torch::kFloat && cos_sin.stride(1) == 1);
    const int64_t dr = cos_sin.size(1);
    DJ_HOST_ASSERT(dr == 64 || dr == 128);
    DJ_HOST_ASSERT(slots.sizes() == at::IntArrayRef({t}) && slots.is_contiguous() && slots.scalar_type() == torch::kInt);
    DJ_HOST_ASSERT(cache.dim() == 4 && cache.size(2) == 1 && cache.size(3) == 68 && cache.scalar_type() == torch::kByte);
    const int64_t pages = cache.size(0), b = cache.size(1);
    DJ_HOST_ASSERT(b > 0 && b <= INT32_MAX && (pages > 0 || t == 0));
    DJ_HOST_ASSERT(cache.stride(3) == 1 && (b == 1 || cache.stride(1) == 68));
    DJ_HOST_ASSERT(pages <= 1 || cache.stride(0) >= b * 68);
    DJ_HOST_ASSERT(std::isfinite(static_cast<float>(eps)) && static_cast<float>(eps) > 0);
    bool nz = false;
    if (!meta) {
        for (const auto* v : {&latent, &norm_weight, &positions, &cos_sin, &slots, &cache}) {
            const auto fmt = at_npu::native::get_npu_format(*v);
            DJ_HOST_ASSERT(fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW || fmt == ACL_FORMAT_NHWC);
        }
        const auto fmt = at_npu::native::get_npu_format(wk);
        nz = fmt == ACL_FORMAT_FRACTAL_NZ;
        if (nz) {
            DJ_HOST_ASSERT(wk.storage_offset() == 0 && wk.is_contiguous());
            DJ_HOST_ASSERT(at_npu::native::get_npu_storage_sizes(wk) == std::vector<int64_t>({h / 16, 8, 16, 16}));
        } else {
            DJ_HOST_ASSERT((fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW || fmt == ACL_FORMAT_NHWC) && wk.stride(1) == 1);
        }
    }
    return nz;
}

} // namespace deep_gemm::index_k
