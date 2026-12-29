"""Non-paged QW -> scaled BF16 weights -> sparse MQA -> compact TopK."""
import pytest
import torch

from index_fusion_reference import golden, make_inputs, to_device

PAD = torch.iinfo(torch.int32).max


def unpack(data, scales):
    # E2M1, even channels in the low nibble. One E8M0 byte per 32 channels.
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    pairs = torch.stack([data.byte() & 15, data.byte() >> 4], dim=-1).flatten(-2)
    values = lut[(pairs & 7).long()] * torch.where(pairs >= 8, -1., 1.)
    exponents = scales.view(torch.uint8).reshape(*values.shape[:-1], 4).float() - 127
    return values * torch.exp2(exponents).repeat_interleave(32, -1)


def cpu_indices(inputs, kv, scale, columns, k):
    q, sf, w = golden(inputs, scale)
    query, keys = unpack(q, sf), unpack(*kv)
    result = torch.full((len(columns), k), PAD, dtype=torch.int32)
    for row, ids in enumerate(columns):
        score = (query[row] @ keys[ids].T).clamp_min(0).bfloat16()
        acc = torch.zeros(len(ids), dtype=torch.bfloat16)
        for head in range(32):
            acc = (acc.float() + score[head].float() * w[row, head].bfloat16().float()).bfloat16()
        chosen = torch.argsort(acc, descending=True, stable=True)[:k].sort().values
        result[row, :chosen.numel()] = chosen.int()
    return result


def test_cpu_ties_and_padding():
    kv = (torch.zeros(32, 64, dtype=torch.int8), torch.full((32, 2), 0x7f7f, dtype=torch.int16))
    out = cpu_indices(make_inputs(3), kv, .25, [[], [7, 9], list(range(16))], 3)
    assert out.tolist() == [[PAD] * 3, [0, 1, PAD], [0, 1, 2]]


@pytest.fixture(scope="module")
def dg():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    torch.npu.set_device(torch.npu.current_device())
    import deep_gemm
    if deep_gemm.get_npu_arch() != 3510:
        pytest.skip("requires dav-3510")
    return deep_gemm


def make_case(dg, t, n, capacity, block=8, k=512, *, edge=False, scale=.00173, cpu_reference=False):
    inputs = make_inputs(t)
    gen = torch.Generator().manual_seed(n + t)
    kv = (torch.randint(-128, 128, (n, 64), dtype=torch.int8, generator=gen),
          torch.randint(125, 129, (n, 4), dtype=torch.uint8, generator=gen).view(torch.int16))
    starts = torch.zeros(t, dtype=torch.int32)
    ends = torch.full_like(starts, n)
    if edge:
        starts[:] = 3
        ends[0] = 3
        ends[1] = 9
        ends[2] = min(n, 3 + capacity * block - 1)
    # Sample sorted blocks. Keep four neighbouring queries on the same list in the benchmark.
    ids = torch.full((t, capacity), -1, dtype=torch.int32)
    columns = []
    for r in range(t):
        start, end = int(starts[r]), int(ends[r])
        blocks = (end - start + block - 1) // block
        if r % 4 == 0 or edge:
            selected = torch.randperm(blocks, generator=gen)[:capacity].sort().values + start // block
        ids[r, :selected.numel()] = selected
        if cpu_reference:
            columns.append([p for b in selected.tolist() for p in
                            range(b * block + start % block, min(end, b * block + start % block + block))])
    ref = cpu_indices(inputs, kv, scale, columns, k) if cpu_reference else None
    meta = dg.get_sparse_mqa_logits_metadata(starts.npu(), ends.npu(), n, ids.npu(), torch.int8, block)
    a = dict(**to_device(inputs, raw_bytes=t == 17), softmax_scale=scale)
    b = dict(kv=tuple(v.npu() for v in kv), metadata=meta, num_max_sparse_blocks=capacity,
             sparse_block_kv=block, topk=k)
    return a, b, ref



@pytest.mark.parametrize("n,c,block,k,scale", [
    (1031, 64, 8, 31, .00173), (2039, 128, 16, 511, .00173),
    (1031, 64, 8, 512, .00173), (8193, 1024, 8, 512, 0.),
])
def test_sparse_cpu_ranking(dg, n, c, block, k, scale):
    a, b, expected = make_case(dg, 5, n, c, block, k, edge=True, scale=scale, cpu_reference=True)
    actual = dg.index_qw_sparse_mqa_topk(**a, **b).cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_meta(dg):
    from deep_gemm.testing.par_compile import dry_run

    with dry_run():
        a = {name: value.to("meta") for name, value in make_inputs(5).items()}
        starts = torch.empty(5, dtype=torch.int32, device="meta")
        blocks = torch.empty((5, 128), dtype=torch.int32, device="meta")
        meta = dg.get_sparse_mqa_logits_metadata(starts, starts, 4096, blocks, torch.int8, 8)
        kv = (torch.empty((4096, 64), dtype=torch.int8, device="meta"),
              torch.empty((4096, 2), dtype=torch.int16, device="meta"))
        out = dg.index_qw_sparse_mqa_topk(**a, softmax_scale=1., kv=kv, metadata=meta,
                                          num_max_sparse_blocks=128, sparse_block_kv=8, topk=511)
        assert out.is_meta and out.shape == (5, 511) and out.dtype == torch.int32


def test_invalid(dg):
    a, b, _ = make_case(dg, 1, 1024, 64, k=7)
    for change in (dict(topk=0), dict(sorted_index=False), dict(softmax_scale=float("nan")),
                   dict(sparse_block_kv=4), dict(metadata=b["metadata"][:-1]),
                   dict(kv=(b["kv"][0], b["kv"][1][:, :1]))):
        with pytest.raises((RuntimeError, ValueError)):
            dg.index_qw_sparse_mqa_topk(**{**a, **b, **change})
