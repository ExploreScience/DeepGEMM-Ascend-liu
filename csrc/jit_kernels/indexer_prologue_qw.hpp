#pragma once

#include "../jit/jit.hpp"

namespace deep_gemm::ipqw {

static void launch_indexer_prologue_qw(void* x, void* qr, void* wqb, void* ww,
                                       void* qr_sf, void* wqb_sf, void* sin, void* cos,
                                       void* q, void* q_sf, void* w, uint32_t tokens, float scale) {
    constexpr auto name = "indexer_prologue_qw";
    constexpr auto code = R"(
#include <deep_gemm/indexer_prologue_qw.hpp>
static void __instantiate() {
    auto p = reinterpret_cast<void*>(&deep_gemm::ipqw::indexer_prologue_qw_impl<64>);
}
)";
    if (runtime->get_dry_run()) {
        jit->compile_without_load(name, code);
        return;
    }
    const auto kernel = jit->compile(name, code);
    jit->launch(kernel, {.num_blocks = runtime->get_num_sms()},
                x, qr, wqb, ww, qr_sf, wqb_sf, sin, cos, q, q_sf, w, tokens, scale);
}

static void launch_indexer_prologue_qw_nd(void* x, void* qr, void* wqb, void* ww,
                                         void* qr_sf, void* wqb_sf, void* cache, void* positions,
                                         void* q, void* q_sf, void* w, uint32_t tokens, float scale,
                                         uint32_t qr_pitch, uint32_t wqb_pitch, uint32_t cache_rows) {
    constexpr auto name = "indexer_prologue_qw_nd";
    constexpr auto code = R"(
#include <deep_gemm/indexer_prologue_qw.hpp>
static void __instantiate() {
    auto p = reinterpret_cast<void*>(&deep_gemm::ipqw::indexer_prologue_qw_nd_impl<64>);
}
)";
    if (runtime->get_dry_run()) {
        jit->compile_without_load(name, code);
        return;
    }
    const auto kernel = jit->compile(name, code);
    jit->launch(kernel, {.num_blocks = runtime->get_num_sms()},
                x, qr, wqb, ww, qr_sf, wqb_sf, cache, positions, q, q_sf, w, tokens, scale,
                qr_pitch, wqb_pitch, cache_rows);
}

} // namespace deep_gemm::ipqw

