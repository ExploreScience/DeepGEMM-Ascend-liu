#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/paged_sparse_mqa_logits_metadata.hpp>
#include <deep_gemm/index_mqa/row_info.hpp>

namespace deep_gemm::index_mqa::paged_sparse_mqa_logits_metadata {

// The context determines the used prefix; its block indices must be sorted, unique and in range.

using namespace layout::paged_sparse_mqa_logits;

// Reuse RC3 mapping and scheduling primitives without extending its metadata ABI.
namespace rc3 = ::deep_gemm::paged_sparse_mqa_logits_metadata;
using rc3::LocalHeader;
using rc3::PrepareCursor;
using rc3::align_q_block_begin;
using rc3::bucket_q_block_interval;
using rc3::emit_bucket_kv_splits;
using rc3::find_prepare_range;
using rc3::publish_kv_split_range;

template <uint32_t kCapacity, uint32_t kSparseBlockKV>
__simt_vf__ __launch_bounds__(32) inline void plan_range(
    __gm__ uint32_t* context_lens, __gm__ uint32_t* request_indices, __gm__ QBlockStats* q_block_stats, __gm__ uint64_t* range_cost,
    uint32_t query_begin, uint32_t query_end, uint32_t num_q_tokens, __ubuf__ volatile LocalHeader* ub_header,
    __gm__ int32_t* sparse_indices, __gm__ uint32_t* row_info
) {
    const uint32_t lane_idx = threadIdx.x;
    if (lane_idx == 0)
        ub_header->kv_split_begin = ub_header->kv_split_end = 0;
    if (query_begin == 0 && lane_idx == 0)
        row_info[num_q_tokens] = 0;
    uint64_t cost = 0;
    uint32_t request_begin = query_begin;
    for (uint32_t query_base = query_begin; query_base < query_end; query_base += 32) {
        const uint32_t query_idx = query_base + lane_idx;
        const bool is_valid_query = query_idx < query_end;
        uint32_t request_start = is_valid_query && (query_idx == query_begin || request_indices[query_idx] != request_indices[query_idx - 1]) ? query_idx : request_begin;
        for (uint32_t delta = 1; delta < 32; delta <<= 1) {
            const uint32_t previous = asc_shfl_up(request_start, delta);
            if (lane_idx >= delta)
                request_start = max(request_start, previous);
        }
        request_begin = asc_shfl(request_start, 31);
        if (is_valid_query && (query_idx - request_start) % kBlockQ == 0) {
            uint32_t num_q_block_queries = 1;
            while (num_q_block_queries < kBlockQ && query_idx + num_q_block_queries < num_q_tokens && request_indices[query_idx + num_q_block_queries] == request_indices[query_idx])
                ++ num_q_block_queries;
            uint32_t num_blocks[kBlockQ], num_total_blocks = 0, num_max_blocks = 0;
            #pragma unroll
            for (uint32_t query_offset = 0; query_offset < kBlockQ; ++ query_offset) {
                uint32_t blocks = 0;
                if (query_offset < num_q_block_queries) {
                    const uint32_t row = query_idx + query_offset, len = context_lens[row];
                    blocks = min(kCapacity, (len + kSparseBlockKV - 1) / kSparseBlockKV);
                    uint32_t valid = blocks * kSparseBlockKV;
                    if (blocks && len % kSparseBlockKV &&
                        sparse_indices[static_cast<uint64_t>(row) * kCapacity + blocks - 1] == len / kSparseBlockKV)
                        valid -= kSparseBlockKV - len % kSparseBlockKV;
                    row_info[row] = valid;
                }
                num_blocks[query_offset] = blocks;
                num_total_blocks += num_blocks[query_offset];
                num_max_blocks = max(num_max_blocks, num_blocks[query_offset]);
            }
            auto stats = q_block_stats + query_idx;
            stats->num_q_block_queries = num_q_block_queries;
            stats->packed_block_counts[0] = num_blocks[0] | num_blocks[1] << 16;
            stats->packed_block_counts[1] = num_blocks[2] | num_blocks[3] << 16;
            // C = B * (estimated union blocks + selected query blocks) + query startup.
            const uint32_t q_block_cost = num_total_blocks ? (num_max_blocks + num_total_blocks) * kSparseBlockKV + 4096 * num_q_block_queries : 0;
            stats->cost = q_block_cost;
            cost += q_block_cost;
        }
    }
    for (uint32_t delta = 16; delta; delta >>= 1)
        cost += asc_shfl(cost, lane_idx ^ delta);
    if (lane_idx == 0)
        *range_cost = cost;
}

// Cut only the first and last QBlock; the complete QBlocks keep their full query ranges.
template <uint32_t kCapacity, uint32_t kSparseBlockKV, uint32_t kPageKV, uint32_t kSplitKV, uint32_t kNumAICores, bool kFullQBlock, uint32_t kNumQBlockQueries>
__simt_vf__ __launch_bounds__(256) inline void build_q_block_interval(
    __ubuf__ volatile uint32_t* ub_workspace, __ubuf__ volatile uint32_t* ub_merge_records, __ubuf__ volatile LocalHeader* ub_header, uint64_t packed_block_counts, uint32_t cost,
    __gm__ int32_t* block_table, __gm__ uint32_t* physical_kv_token_starts, __gm__ uint16_t* mapping, __gm__ uint32_t* kv_splits,
    uint32_t query_begin, uint32_t core_idx, uint64_t begin_cost, uint64_t end_cost, __gm__ uint32_t* row_info, uint32_t num_q_tokens
) {
    constexpr uint32_t kRowCapacity = kMaxOutputTokens / kSparseBlockKV, kBlocksPerSplitKV = kSplitKV / kSparseBlockKV;
    const uint32_t thread_idx = threadIdx.x, num_q_block_queries = kNumQBlockQueries;
    uint32_t kv_split_cursor = ub_header->kv_split_end;
    const bool is_first_q_block = kv_split_cursor == 0;
    uint32_t query_begins[kBlockQ], query_ends[kBlockQ], query_counts[kBlockQ], num_input_blocks = 0;
    __ubuf__ volatile uint32_t* ub_query_blocks[kBlockQ];
    #pragma unroll
    for (uint32_t query_idx = 0; query_idx < kBlockQ; ++ query_idx) {
        query_counts[query_idx] = query_idx < kNumQBlockQueries ? (packed_block_counts >> (query_idx * 16)) & 65535u : 0;
        ub_query_blocks[query_idx] = ub_workspace + query_idx * kRowCapacity;
        query_begins[query_idx] = 0;
        query_ends[query_idx] = query_counts[query_idx];
        num_input_blocks += query_counts[query_idx];
    }
    if constexpr (!kFullQBlock) {
        uint32_t num_partition_items;
        if (begin_cost)
            sorted_union_partition<kNumQBlockQueries>(ub_query_blocks, query_counts, (begin_cost * num_input_blocks + cost - 1) / cost, num_input_blocks, query_begins, num_partition_items);
        if (end_cost < cost)
            sorted_union_partition<kNumQBlockQueries>(ub_query_blocks, query_counts, (end_cost * num_input_blocks + cost - 1) / cost, num_input_blocks, query_ends, num_partition_items);
    }
    // Exactly one interval owns the beginning of a row that spans multiple intervals.
    if constexpr (!kFullQBlock)
        if (thread_idx < kNumQBlockQueries && !query_begins[thread_idx] && query_ends[thread_idx] &&
            query_ends[thread_idx] < query_counts[thread_idx]) {
            row_info[query_begin + thread_idx] |= kSplitRowFlag;
            asc_atomic_add(row_info + num_q_tokens, 1u);
        }
    uint32_t input_begin = 0, input_end = 0;
    #pragma unroll
    for (uint32_t query_idx = 0; query_idx < kBlockQ; ++ query_idx) {
        query_counts[query_idx] = query_ends[query_idx] - query_begins[query_idx];
        input_begin += query_begins[query_idx];
        input_end += query_ends[query_idx];
    }
    if (input_begin == input_end)
        return;
    if (is_first_q_block)
        kv_split_cursor = query_begin * get_max_kv_splits_per_q_block(kCapacity, kSparseBlockKV, kSplitKV) + input_begin / kBlocksPerSplitKV + core_idx * kNumBuckets;
    if (thread_idx == 0 && is_first_q_block)
        ub_header->kv_split_begin = kv_split_cursor;
    constexpr uint32_t kBlocksPerPage = kCompactPageTokens / kSparseBlockKV;
    const uint64_t physical_begin = static_cast<uint64_t>(query_begin) * (kCapacity + kPhysicalBlockSlack) + input_begin / kBlocksPerPage * kBlocksPerPage + core_idx * get_boundary_blocks(kSparseBlockKV);
    bucket_q_block_interval<kSparseBlockKV, kPageKV, kNumQBlockQueries>(
        ub_workspace, ub_merge_records, query_begins, query_counts, block_table,
        physical_kv_token_starts + physical_begin, ub_header, mapping + static_cast<uint64_t>(query_begin) * kRowCapacity);
    emit_bucket_kv_splits<kSparseBlockKV, kSplitKV, kNumAICores>(
        ub_header, kv_splits, kv_split_cursor, query_begin, physical_begin, query_begins, query_counts, num_q_block_queries);
}

template <uint32_t kCapacity, uint32_t kSparseBlockKV, uint32_t kPageKV, uint32_t kSplitKV, uint32_t kNumAICores>
__aicore__ inline void build_aiv_interval(
    __ubuf__ uint32_t* ub_workspace, __ubuf__ LocalHeader* ub_header, __gm__ QBlockStats* q_block_stats, __gm__ uint64_t* range_costs,
    __gm__ uint32_t* request_indices, __gm__ int32_t* sparse_indices, __gm__ int32_t* block_table, uint64_t block_table_stride, __gm__ uint32_t* physical_kv_token_starts,
    __gm__ uint16_t* mapping, __gm__ uint32_t* kv_splits, uint32_t num_q_tokens, uint32_t aiv_idx, __gm__ uint32_t* row_info
) {
    const uint32_t core_idx = aiv_idx / 2, aiv_idx_in_core = aiv_idx % 2;
    constexpr uint32_t kRowCapacity = kMaxOutputTokens / kSparseBlockKV;
    asc_dcci_entire_out();
    copy_gm_to_ub(ub_ptr<uint32_t>(1, 4 * kNumAICores, reinterpret_cast<uintptr_t>(ub_workspace)), reinterpret_cast<__gm__ uint32_t*>(range_costs),
                  1, 16 * kNumAICores, 16 * kNumAICores, 16 * kNumAICores);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_vf_call<find_prepare_range<kNumAICores>>(cce::dim3(32), reinterpret_cast<__ubuf__ uint64_t*>(ub_workspace), aiv_idx);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    asc_ub_dcci_single(ub_workspace);
    auto ub_cursor = reinterpret_cast<__ubuf__ volatile PrepareCursor*>(ub_workspace);
    const uint64_t total_cost = ub_cursor->total_cost;
    const uint64_t cost_begin = (total_cost * core_idx + kNumAICores - 1) / kNumAICores;
    const uint64_t cost_end = (total_cost * (core_idx + 1) + kNumAICores - 1) / kNumAICores;
    uint64_t cost_prefix = ub_cursor->cost_prefix;
    uint32_t query_begin = num_q_tokens;
    if (ub_cursor->prepare_idx < 2 * kNumAICores) {
        const uint32_t query_start = (static_cast<uint64_t>(ub_cursor->prepare_idx) * num_q_tokens + 2 * kNumAICores - 1) / (2 * kNumAICores);
        query_begin = align_q_block_begin(request_indices, query_start, num_q_tokens);
    }
    // Estimate selected blocks in this core interval; exact main rank cuts stay unchanged.
    const auto count_selected_blocks = [&](__gm__ QBlockStats* stats, uint64_t prefix) __aicore__ {
        const uint32_t cost = stats->cost;
        if (!cost || prefix + cost <= cost_begin)
            return uint64_t{0};
        const uint64_t packed_block_counts = stats->packed_block_counts[0] | (static_cast<uint64_t>(stats->packed_block_counts[1]) << 32);
        uint64_t num_selected_blocks = 0;
        #pragma unroll
        for (uint32_t query_offset = 0; query_offset < kBlockQ; ++ query_offset)
            num_selected_blocks += (packed_block_counts >> (query_offset * 16)) & 65535u;
        if (cost_begin <= prefix && prefix + cost <= cost_end)
            return num_selected_blocks;
        const uint64_t overlap = min(prefix + cost, cost_end) - max(prefix, cost_begin);
        return (overlap * num_selected_blocks + cost - 1) / cost;
    };
    uint64_t num_core_blocks = 0;
    for (uint32_t query_idx = query_begin; query_idx < num_q_tokens && cost_prefix < cost_end;) {
        num_core_blocks += count_selected_blocks(q_block_stats + query_idx, cost_prefix);
        cost_prefix += q_block_stats[query_idx].cost;
        query_idx += q_block_stats[query_idx].num_q_block_queries;
    }
    cost_prefix = ub_cursor->cost_prefix;
    uint64_t block_prefix = 0;
    constexpr uint32_t kInputStride = kBlockQ * kRowCapacity + 128;
    auto ub_merge_records = ub_workspace + 2 * kInputStride;
    uint32_t q_block_idx = 0;
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID1);
    for (uint32_t query_idx = query_begin; query_idx < num_q_tokens && cost_prefix < cost_end;) {
        auto stats = q_block_stats + query_idx;
        const uint32_t num_q_block_queries = stats->num_q_block_queries, cost = stats->cost;
        const uint64_t num_blocks_in_q_block = count_selected_blocks(stats, cost_prefix);
        const bool is_second_aiv = 2 * block_prefix + num_blocks_in_q_block >= num_core_blocks;
        block_prefix += num_blocks_in_q_block;
        if (!aiv_idx_in_core && is_second_aiv)
            break;
        if (cost && cost_prefix + cost > cost_begin && aiv_idx_in_core == is_second_aiv) {
            const uint64_t packed_block_counts = stats->packed_block_counts[0] | (static_cast<uint64_t>(stats->packed_block_counts[1]) << 32);
            uint32_t num_blocks = 0;
            #pragma unroll
            for (uint32_t query_offset = 0; query_offset < kBlockQ; ++ query_offset)
                num_blocks = max(num_blocks, static_cast<uint32_t>(packed_block_counts >> (query_offset * 16)) & 65535u);
            const uint32_t stage_idx = q_block_idx++ % 2;
            const auto event = static_cast<event_t>(stage_idx);
            auto ub_q_block_workspace = ub_workspace + stage_idx * kInputStride;
            asc_sync_wait(PIPE_V, PIPE_MTE2, event);
            copy_gm_to_ub(ub_ptr<int32_t>(kBlockQ, kRowCapacity, reinterpret_cast<uintptr_t>(ub_q_block_workspace)),
                          sparse_indices + static_cast<uint64_t>(query_idx) * kCapacity, num_q_block_queries, num_blocks * 4, kCapacity * 4, kRowCapacity * 4);
            asc_sync_notify(PIPE_MTE2, PIPE_V, event);
            asc_sync_wait(PIPE_MTE2, PIPE_V, event);
            const auto build_q_block = [&]<bool kFullQBlock, uint32_t kNumQBlockQueries>() __aicore__ {
                asc_vf_call<build_q_block_interval<kCapacity, kSparseBlockKV, kPageKV, kSplitKV, kNumAICores, kFullQBlock, kNumQBlockQueries>>(
                    cce::dim3(256), ub_q_block_workspace, ub_merge_records, ub_header, packed_block_counts, cost, block_table + static_cast<uint64_t>(query_idx) * block_table_stride,
                    physical_kv_token_starts, mapping, kv_splits, query_idx, core_idx,
                    cost_begin > cost_prefix ? cost_begin - cost_prefix : 0, min(static_cast<uint64_t>(cost), cost_end - cost_prefix), row_info, num_q_tokens);
            };
            const bool full_q_block = cost_begin <= cost_prefix && cost_prefix + cost <= cost_end;
            if (full_q_block) {
                if (num_q_block_queries == 1)
                    build_q_block.template operator()<true, 1>();
                else if (num_q_block_queries == 2)
                    build_q_block.template operator()<true, 2>();
                else if (num_q_block_queries == 3)
                    build_q_block.template operator()<true, 3>();
                else
                    build_q_block.template operator()<true, 4>();
            } else {
                if (num_q_block_queries == 1)
                    build_q_block.template operator()<false, 1>();
                else if (num_q_block_queries == 2)
                    build_q_block.template operator()<false, 2>();
                else if (num_q_block_queries == 3)
                    build_q_block.template operator()<false, 3>();
                else
                    build_q_block.template operator()<false, 4>();
            }
            asc_sync_notify(PIPE_V, PIPE_MTE2, event);
        }
        cost_prefix += cost;
        query_idx += num_q_block_queries;
    }
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID1);
    asc_vf_call<publish_kv_split_range>(cce::dim3(32), reinterpret_cast<__gm__ SplitKVRange*>(kv_splits) + aiv_idx, ub_header);
}

template <uint32_t kNumMaxSparseBlocks, uint32_t kSparseBlockKV, uint32_t kPageKV, uint32_t kSplitKV, uint32_t kNumAIVs>
__global__ __mix__(0, 1) void paged_sparse_mqa_prepare_impl(
    __gm__ int32_t* sparse_kv_block_indices, __gm__ uint32_t* context_lens, __gm__ uint32_t* indices, __gm__ int32_t* block_table,
    __gm__ uint32_t* physical_kv_token_starts, __gm__ uint16_t* mapping, __gm__ QBlockStats* q_block_stats,
    __gm__ uint64_t* range_costs, uint64_t num_q_tokens, uint64_t block_table_stride, __gm__ uint32_t* dst_kv_splits, __gm__ uint32_t* row_info
) {
    asc_init();
    constexpr uint32_t kRowCapacity = kMaxOutputTokens / kSparseBlockKV;
    static_assert(kNumMaxSparseBlocks <= kRowCapacity && kNumAIVs <= 64);
    static_assert(kNumAIVs * sizeof(uint64_t) <= kMetadataAlignmentBytes);
    static_assert((24 * kRowCapacity + 256) * sizeof(uint32_t) + sizeof(LocalHeader) + 1024 <= kSparseUBBytes);
    __ubuf__ uint32_t ub_workspace[24 * kRowCapacity + 256], ub_header_storage[sizeof(LocalHeader) / sizeof(uint32_t)];
    auto ub_header = reinterpret_cast<__ubuf__ LocalHeader*>(ub_header_storage);
    const uint32_t aiv_idx = asc_get_block_idx();
    const uint32_t first = (aiv_idx * num_q_tokens + kNumAIVs - 1) / kNumAIVs;
    const uint32_t end = ((aiv_idx + 1) * num_q_tokens + kNumAIVs - 1) / kNumAIVs;
    const uint32_t query_begin = first < end ? align_q_block_begin(indices, first, num_q_tokens) : first;
    asc_vf_call<plan_range<kNumMaxSparseBlocks, kSparseBlockKV>>(
        cce::dim3(32), context_lens, indices, q_block_stats,
        range_costs + aiv_idx, query_begin, end, static_cast<uint32_t>(num_q_tokens), ub_header, sparse_kv_block_indices, row_info);
    asc_sync_inter_arrive(PIPE_V, 0);
    asc_sync_inter_wait(PIPE_S, 0);
    build_aiv_interval<kNumMaxSparseBlocks, kSparseBlockKV, kPageKV, kSplitKV, kNumAIVs / 2>(
        ub_workspace, ub_header, q_block_stats, range_costs, indices, sparse_kv_block_indices, block_table, block_table_stride, physical_kv_token_starts,
        mapping, dst_kv_splits, static_cast<uint32_t>(num_q_tokens), aiv_idx, row_info);
}

} // namespace deep_gemm::index_mqa::paged_sparse_mqa_logits_metadata
