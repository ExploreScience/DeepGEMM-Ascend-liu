#pragma once

#include <deep_gemm/mega_full_index_paged.hpp>
#include <deep_gemm/mega_compressor.hpp>

namespace deep_gemm::index_prolog {

// The full input owns all KV writes. Only the compact Q/W projection and
// paged MQA use the retained rows. One specialization serves any query count.
template <bool NZ, bool Pos64, uint32_t Dr, bool NeoX, uint32_t Rows, uint32_t Page, uint32_t Mode,
          bool ShortBatch, uint32_t CandidateBlock>
__global__ __mix__(1, 2) void mega_full_index_prefill_c1_yoco(DecodeC2Args) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    static_assert(Mode == 0 && !ShortBatch && CandidateBlock != 0);
    asc_init();
    const auto& a = get_replicated_args<DecodeC2Args>();
    const auto& kv = a.kv;
    mega_compressor::run_c1<5120, 32, 1, 288, 64, false>(kv);

    AscendC::InitSocState();
    decode_rows_ready<9>();
    using Pos = std::conditional_t<Pos64, int64_t, int32_t>;
    using Store = qw_sparse::StoreSparseWeightsAt<176 * 1024>;
    constexpr bool overlap_k = Dr == 64;
    const auto project_qw = [&]() __aicore__ {
        ipqw::run<64, false, Store, 8, false, false, true>(
            decode_ptr<bfloat16_t>(a.x), decode_ptr<float8_e4m3_t>(a.qr), decode_ptr<float8_e4m3_t>(a.wqb),
            decode_ptr<bfloat16_t>(a.ww), decode_ptr<int16_t>(a.qr_sf), decode_ptr<int16_t>(a.wqb_sf),
            decode_ptr<float>(a.sin), decode_ptr<float>(a.cos), decode_ptr<uint8_t>(a.q),
            decode_ptr<uint8_t>(a.q_sf), decode_ptr<bfloat16_t>(a.w), a.query_rows, a.scale);
    };
    // The larger rotary table needs the original 32-row K layout, which
    // shares low UB and flags with Q. Keep Q first in that case.
    if constexpr (!overlap_k) {
        project_qw();
        asc_sync_pipe(PIPE_ALL);
    }
    index_k::run<512, NZ, Pos64, Dr, NeoX, overlap_k ? 64 : 32, true, overlap_k, overlap_k>(
        decode_ptr<bfloat16_t>(kv.out), decode_ptr<bfloat16_t>(a.wk), decode_ptr<bfloat16_t>(a.gamma),
        decode_ptr<Pos>(kv.positions), decode_ptr<float>(a.trig), decode_ptr<int32_t>(kv.slots),
        decode_ptr<uint8_t>(a.cache), nullptr, kv.out_rows, Page, a.pages, a.page_stride, 512, a.w_stride,
        a.trig_stride, a.eps_hi, a.eps_lo, block_idx, get_block_num());
    if constexpr (overlap_k) {
        // The two K tiles use upper UB and ready flags 4/5. Drain each
        // local pipe independently so Cube can start Q/W in low UB while
        // Vector finishes K. The global join still precedes paged MQA.
        asc_sync_pipe(PIPE_ALL);
        if DG_IS_AIC {
            asc_set_mmad_direction_m();
        }
        project_qw();
    }
    decode_rows_ready<10>();
    // Keep both KV score paths independent of block selection when all
    // candidate blocks fit. Use pairs of queries and 16-bit relative token
    // IDs for the online path. The row length never exceeds 16384 here.
    if (a.max_len <= 16384 && ceil_div(a.max_len, CandidateBlock) <= a.block_topk) {
        auto* lengths = decode_ptr<uint32_t>(a.lengths);
        const auto make_scheduler = [&](uint32_t core) __aicore__ {
            return PagedMQALogitsScheduler<8, 512, Page, 32, true>(
                core, a.query_rows, lengths, decode_ptr<uint32_t>(a.requests), nullptr,
                decode_ptr<uint32_t>(a.table), a.table_stride, a.page_stride, a.max_len);
        };
        // Both paths preserve Page priority for ties above 4096 keys.
        const auto select = [&](auto online_tag) __aicore__ {
            constexpr bool online = decltype(online_tag)::value;
            mqa_logits_core_impl<true, 32, 128, 512, 64, 2, 2, 4, Page, false, decltype(make_scheduler),
                                 true, true, true, online, 4, false, false, 0, true, false,
                                 0, false, online, !online, false, false, true>(
                {64, a.q}, {64, a.cache}, decode_ptr<int16_t>(a.q_sf),
                decode_ptr<int16_t>(a.cache + Page * 64), {32, a.w}, {512, a.tokens}, make_scheduler, 512);
        };
        if (a.max_len <= 8192)
            select(std::false_type{});
        else
            select(std::true_type{});
        if DG_IS_AIV {
            auto* packed = reinterpret_cast<__ubuf__ int32_t*>(0);
            for (uint32_t i = 2 * block_idx + asc_get_sub_block_id(); i < a.query_rows; i += 64) {
                const uint32_t length = min(lengths[i], a.max_len);
                if (!length)
                    mqa_topk::finish_row(nullptr, nullptr, packed, decode_ptr<int32_t>(a.tokens) + i * 512,
                                         0, 512);
                mqa_topk::finish_row<true>(nullptr, nullptr, packed,
                    decode_ptr<int32_t>(a.candidates) + i * a.block_topk,
                    ceil_div(length, CandidateBlock), a.block_topk);
            }
        }
        return;
    }
    run_mqa_candidate_topk<32, Page, CandidateBlock, true, false, 0, false, 16640>(
        a.query_rows, a.max_len, a.block_topk, 32, a.table_stride, a.page_stride,
        decode_ptr<uint8_t>(a.q), decode_ptr<uint8_t>(a.cache), decode_ptr<int16_t>(a.q_sf), nullptr,
        decode_ptr<bfloat16_t>(a.w), decode_ptr<uint32_t>(a.lengths), decode_ptr<uint32_t>(a.table),
        decode_ptr<uint32_t>(a.requests), decode_ptr<int32_t>(a.tokens), decode_ptr<int32_t>(a.candidates));
#endif
}

} // namespace deep_gemm::index_prolog
