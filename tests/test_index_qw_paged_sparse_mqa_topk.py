"""Paged QW + sparse TopK tests and deterministic Decode inputs."""
import pytest
import torch

from index_fusion_reference import make_inputs, to_device
from test_index_qw_sparse_mqa_topk import cpu_indices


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


def make_case(dg, t, n, group, capacity, page=128, block=8, k=512, *, edge=False, padded=False, oracle=False):
    from test_attention import make_sparse_kv_block_indices

    inputs = make_inputs(t)
    scale = .00173
    gen = torch.Generator().manual_seed(t * 17 + n)
    contexts = [n] * t
    if edge:
        contexts[:4] = [0, 1, block + 1, page - 3]
    req = [i // group for i in range(t)]
    logical = (n + page - 1) // page
    pages = (req[-1] + 1) * logical
    table = torch.randperm(pages, generator=gen, dtype=torch.int32).reshape(-1, logical)[req]
    ids, counts = make_sparse_kv_block_indices(contexts, req, block, capacity, n, overlap=.8)
    if edge:
        ids[-1, counts[-1] - 1] = (n - 1) // block

    # Pages contain a contiguous DATA plane followed by SF, optionally separated by a gap.
    pitch = page * 68 + (256 if padded else 0)
    buf = torch.empty((pages, pitch), dtype=torch.uint8, device="npu")
    for start in range(0, pages, 1024):
        rows = min(pages - start, 1024)
        data = torch.randint(0, 256, (rows, page * 64), dtype=torch.uint8, generator=gen)
        sf = torch.randint(124, 129, (rows, page * 4), dtype=torch.uint8, generator=gen)
        buf[start:start + rows, :page * 68].copy_(torch.cat([data, sf], dim=1))
    raw = buf.as_strided((pages, page, 1, 68), (pitch, 68, 68, 1))
    lens = torch.tensor(contexts, dtype=torch.int32, device="npu")
    requests = torch.tensor(req, dtype=torch.int32, device="npu")
    table_device = table.npu()

    def prepare(*, fused=True):
        prepare_fn = dg.get_index_qw_paged_sparse_mqa_metadata if fused else dg.get_paged_sparse_mqa_logits_metadata
        return prepare_fn(lens, table_device, requests, page, ids, torch.int8, block)

    expected = None
    if oracle:
        assert pages <= 1024
        columns = []
        for i, row in enumerate(ids.cpu().tolist()):
            logical_ids = (p for b in row[:counts[i]] for p in range(b * block, min(contexts[i], (b + 1) * block)))
            columns.append([int(table[i, p // page]) * page + p % page for p in logical_ids])
        kv = data.view(torch.int8).reshape(-1, 64), sf.view(torch.int16).reshape(-1, 2)
        expected = cpu_indices(inputs, kv, scale, columns, k)
    a = dict(**to_device(inputs, raw_bytes=t == 17), softmax_scale=scale)
    b = dict(kv_cache=raw, num_max_sparse_blocks=capacity, sparse_block_kv=block, topk=k)
    return a, b, prepare, expected


def fused(dg, a, b, meta):
    return dg.index_qw_paged_sparse_mqa_topk(**a, **b, metadata=meta)


def compare(actual, expected):
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0, rtol=0)



@pytest.mark.parametrize("n,capacity,page,block,k", [
    (259, 16, 64, 8, 17), (1025, 16, 64, 16, 1), (1031, 32, 128, 8, 257),
    (8193, 256, 128, 8, 512),
])
def test_first_reuse(dg, n, capacity, page, block, k):
    a, b, prepare, expected = make_case(dg, 5, n, 2, capacity, page, block, k,
                                         edge=True, padded=page == 64, oracle=True)
    meta = prepare()
    compare(fused(dg, a, b, meta), expected)
    assert not meta._index_qw_paged_sparse_state[1]
    cold = dict(b, kv_cache=torch.zeros_like(b["kv_cache"]))
    compare(fused(dg, a, cold, meta), expected)
    if k > capacity * block:
        # Even when FIRST emits all indices, REUSE must read its packed KV.
        _, _, _, short = make_case(dg, 5, n, 2, capacity, page, block, 31, edge=True, oracle=True)
        compare(fused(dg, a, dict(cold, topk=31), meta), short)


def test_schedule_isolation(dg):
    a, b, prepare, _ = make_case(dg, 5, 1024, 2, 32, k=37)
    baseline, private = prepare(fused=False), prepare()
    assert private.numel() == baseline.numel() + 512
    with pytest.raises(TypeError):
        fused(dg, a, b, baseline)
    assert baseline._paged_sparse_mqa_state[1]
    with pytest.raises(TypeError):
        dg.fp8_fp4_paged_sparse_mqa_logits(None, b["kv_cache"], None, private, 32, 8)
    assert private._index_qw_paged_sparse_state[1]


def test_state_and_validation(dg):
    from deep_gemm.testing.par_compile import dry_run

    a, b, prepare, _ = make_case(dg, 5, 1024, 2, 32, k=37)
    m = prepare()
    original = m._index_qw_paged_sparse_state
    with dry_run():
        out = fused(dg, a, b, m)
        assert out.shape == (5, 37) and out.dtype == torch.int32 and out.stride() == (40, 1)
    assert m._index_qw_paged_sparse_state == original
    with pytest.raises(TypeError):
        fused(dg, a, b, m.clone())
    for change in (dict(topk=0), dict(topk=4097), dict(num_max_sparse_blocks=64), dict(sparse_block_kv=16),
                   dict(kv_cache=b["kv_cache"][..., :-1]), dict(sorted_index=False), dict(softmax_scale=float("nan"))):
        with pytest.raises((ValueError, RuntimeError)):
            dg.index_qw_paged_sparse_mqa_topk(**{**a, **b, **change}, metadata=m)
        assert m._index_qw_paged_sparse_state == original
