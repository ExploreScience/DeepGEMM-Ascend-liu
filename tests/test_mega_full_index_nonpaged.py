"""Standalone parity and profiling fixture for persistent non-paged index caches."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
from test_index_prolog import dg
from test_mega_full_index_decode_c2 import check_composition, make_decode_case
from test_mega_full_index_fixed import check_fixed_index


def prepare(inputs):
    cache = inputs["index_k_cache"]
    page = cache.size(1)
    table = inputs["block_table"]
    ids = inputs["indices"].cpu().flatten()
    _, request, sizes = torch.unique_consecutive(ids, return_inverse=True, return_counts=True)
    first = sizes.cumsum(0) - sizes
    cols = (inputs["max_context_len"] + page - 1) // page
    stride = cols * page
    mapping = table[:, :cols].index_select(0, first.to(table.device)).long()
    logical = mapping.flatten().clamp(0, cache.size(0) - 1)
    pages = cache.reshape(cache.size(0), page * 68).index_select(0, logical)
    keys = pages[:, :page * 64].contiguous().view(torch.int8).reshape(-1, 64)
    scales = pages[:, page * 64:].contiguous().view(torch.int16).reshape(-1, 2)
    positions = inputs["positions"].cpu().flatten().long()
    slots = inputs["slots"].cpu().flatten().long()
    owners = request
    if positions.numel() != ids.numel():
        lengths = inputs["cu_seqlens"].cpu().diff().long()
        owners = torch.arange(sizes.numel()).repeat_interleave(lengths)
    emit = slots >= 0
    dest = (owners * stride + positions).masked_fill(~emit, -1)
    rows = dest[emit]
    assert rows.unique().numel() == rows.numel()
    assert torch.equal(mapping.cpu()[owners[emit], positions[emit] // page] * page +
                       positions[emit] % page, slots[emit])
    dense = dict(dense_k=keys, dense_sf=scales, dense_starts=(request * stride).int().to(cache.device),
                 dense_slots=dest.int().to(cache.device))
    return dense, rows.to(cache.device), slots[emit].to(cache.device)


def verify(cache, dense, rows, slots):
    page = cache.size(1)
    flat = cache.reshape(cache.size(0), page * 68)
    for plane, start, width in (("dense_k", 0, 64), ("dense_sf", 64 * page, 4)):
        src = flat[:, start:start + page * width].contiguous().reshape(-1, width)
        dst = dense[plane].view(torch.uint8)
        assert torch.equal(src.index_select(0, slots), dst.index_select(0, rows)), plane


@pytest.mark.parametrize("path,kept", [
    ("prefill_c1", None), ("prefill_c1", 134), ("decode_c1", None), ("decode_c2", None),
])
def test_nonpaged_mirror(dg, monkeypatch, path, kept):
    name = "mega_full_index_" + path
    op = getattr(dg, name + "_nonpaged")

    def fused(**inputs):
        dense, rows, slots = prepare(inputs)
        # Page zero cannot describe the randomized history. Slot writes still
        # use physical addresses, while all MQA reads must use the mirror.
        inputs["block_table"] = torch.zeros_like(inputs["block_table"])
        result = op(**inputs, **dense)
        verify(inputs["index_k_cache"], dense, rows, slots)
        return result

    monkeypatch.setattr(dg, name, fused)
    if path == "decode_c2":
        check_composition(dg, *make_decode_case(dg, 32771, 64, False))
    elif path == "decode_c1":
        check_fixed_index(dg, path, 16, 65542, 128, candidate=(8, 2048))
    else:
        check_fixed_index(dg, path, 4, 8193, 128, candidate=(8, 2048), kept=kept)
