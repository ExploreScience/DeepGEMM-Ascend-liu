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


def _pack_metadata(args):
    """Match DeepInfer's H2D batch: one byte storage, 256-byte aligned offsets."""
    names = ("block_table", "indices", "dense_slots", "slots", "positions", "context_lens", "cu_seqlens")
    sizes = [(args[k].nbytes + 255) // 256 * 256 for k in names]
    buf = torch.empty(sum(sizes), dtype=torch.uint8, device=args["indices"].device)
    offset = 0
    for name, size in zip(names, sizes):
        src = args[name]
        assert src.is_contiguous()
        view = buf.view(src.dtype).as_strided(src.shape, src.stride(), offset // src.element_size())
        args[name] = view.copy_(src)
        offset += size
    args["dense_starts"] = args["indices"]


def _check_c1_aliases(op, args):
    # Run the same operation from identical snapshots, including all writable planes.
    writes = ("index_k_cache", "cmp_kv_cache", "candidate_blocks", "dense_k", "dense_sf")
    control = dict(args)
    for name in writes:
        control[name] = args[name].clone()
    expected = op(**control)

    def reject(**changes):
        with pytest.raises((RuntimeError, ValueError), match="alias_of|overlapping"):
            op(**dict(args, **changes))

    starts = args["dense_starts"]
    shifted = torch.cat((starts, starts[:1]))
    reject(indices=shifted[:-1], dense_starts=shifted[1:])
    reject(dense_starts=args["dense_slots"][:starts.numel()])
    sf = args["dense_sf"]
    for src in ("index_k_cache", "cmp_kv_cache", "dense_k", "candidate_blocks"):
        reject(dense_sf=args[src].view(torch.int16).flatten()[:sf.numel()].view_as(sf))

    # A view of the upper half of int64 positions overlaps in bytes even
    # though the int32 element offset is beyond the last int64 element.
    positions = args["positions"].long()
    reject(positions=positions, dense_slots=positions.view(torch.int32)[positions.numel():])
    _pack_metadata(args)
    actual = op(**args)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got.cpu(), want.cpu(), rtol=0, atol=0)
    for name in writes:
        torch.testing.assert_close(args[name].cpu(), control[name].cpu(), rtol=0, atol=0, msg=name)
    return actual


def _split_c1_reference(dg, monkeypatch):
    # Full Q with 128-row pages can lose K rows in the RC3 four-way writer.
    # Populate K independently, then use the four-way read-only Q/W + MQA path.
    four_way = dg.index_prolog_paged_mqa_logits_topk

    def reference(**args):
        dg.index_prolog_k(**{k: args[k] for k in (
            "latent", "wk", "norm_weight", "positions", "cos_sin_cache", "slots", "index_k_cache", "eps", "is_neox"
        )})
        for name in ("latent", "positions", "slots"):
            args[name] = args[name][:0]
        return four_way(**args)

    monkeypatch.setattr(dg, "index_prolog_paged_mqa_logits_topk", reference)


@pytest.mark.parametrize("path,kept", [
    ("prefill_c1", None), ("prefill_c1", 134), ("decode_c1", None), ("decode_c2", None),
])
def test_nonpaged_mirror(dg, monkeypatch, path, kept):
    name = "mega_full_index_" + path
    op = getattr(dg, name + "_nonpaged")

    def fused(**inputs):
        dense, rows, slots = prepare(inputs)
        if path == "prefill_c1":
            # RC3 supplies the very same offset tensor for both read-only roles.
            inputs["indices"] = dense["dense_starts"]
            if kept is not None:
                # Exercise mixed element widths in a valid batched copy too.
                inputs["positions"] = inputs["positions"].long()
        # Page zero cannot describe the randomized history. Slot writes still
        # use physical addresses, while all MQA reads must use the mirror.
        inputs["block_table"] = torch.zeros_like(inputs["block_table"])
        if path == "prefill_c1":
            result = _check_c1_aliases(op, dict(**inputs, **dense))
        else:
            result = op(**inputs, **dense)
        verify(inputs["index_k_cache"], dense, rows, slots)
        return result

    monkeypatch.setattr(dg, name, fused)
    if path == "decode_c2":
        check_composition(dg, *make_decode_case(dg, 32771, 64, False))
    elif path == "decode_c1":
        check_fixed_index(dg, path, 16, 65542, 128, candidate=(8, 2048))
    else:
        if kept is None:
            _split_c1_reference(dg, monkeypatch)
        check_fixed_index(dg, path, 4, 8193, 128, candidate=(8, 2048), kept=kept)


@pytest.mark.parametrize("suffix", ["_nonpaged", "_dense"])
def test_rc3_raw_rope_and_compressed_shared_rows(dg, monkeypatch, suffix):
    """Check both history and suffixes for two independent request offsets."""
    name = "mega_full_index_prefill_c2"
    op = getattr(dg, name + suffix)
    length = 32768

    def fused(**inputs):
        cache = inputs["index_k_cache"]
        table = inputs["block_table"]
        starts = torch.arange(2, dtype=torch.int32, device=cache.device) * length
        inputs["indices"] = starts.repeat_interleave(2048)
        data = torch.empty((2 * length, 64), dtype=torch.int8, device=cache.device)
        sf = torch.empty((2 * length, 2), dtype=torch.int16, device=cache.device)
        result = op(**inputs, dense_k=data, dense_sf=sf, raw_positions=True)
        pages = cache.cpu().reshape(-1, 64 * 68)[table[::2048].cpu().long()]
        expected = pages[..., :64 * 64].contiguous().view(torch.int8).reshape(-1, 64)
        scales = pages[..., 64 * 64:].contiguous().view(torch.int16).reshape(-1, 2)
        torch.testing.assert_close(data.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(sf.cpu(), scales, rtol=0, atol=0)
        return result

    monkeypatch.setattr(dg, name, fused)
    check_fixed_index(dg, "prefill_c2", 2, length, 64, prefer_lower_index=True, raw_positions=True)
