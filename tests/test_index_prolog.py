"""Index prolog cache and QW regression tests."""
import pytest
import torch

from index_fusion_reference import golden, make_inputs, to_device


@pytest.fixture(scope="module")
def dg():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    import deep_gemm
    return deep_gemm


def make_case(t, s, block=64, *, h=512, dr=64, neox=False, nz=False, stress=False):
    import torch_npu
    from index_fusion_reference import cache_pair

    host = make_inputs(t)
    a = to_device(host, raw_bytes=stress and t == 17)
    a["softmax_scale"] = 128 ** -0.5
    gen = torch.Generator().manual_seed(2305 + s)

    def bf(*shape):
        return torch.randn(*shape, generator=gen).bfloat16().npu()

    wk = bf(128, h)
    angles = torch.randn(257, dr // 2, generator=gen)
    pos = torch.randint(257, (s,), generator=gen, dtype=torch.int64 if neox else torch.int32)
    pages = (s + block - 1) // block + 1
    if stress and s >= 257:
        pages = max(pages, 8205 // block + 1)
    slots = torch.randperm(pages * block, generator=gen, dtype=torch.int32)[:s].clone()
    if stress and s >= 6:
        slots[3::11] = -1
        slots[1] = pages * block
        slots[0] = slots[s // 2] = slots[-1] = 13
        if pages * block > 8205:
            slots[2] = slots[-2] = 8205  # collision with slot 13 in the suffix table
        pos[(slots < 0) | (slots >= pages * block)] = -40000
    b = dict(latent=bf(s, h), wk=torch_npu.npu_format_cast(wk, 29) if nz else wk,
             norm_weight=bf(128), positions=pos.npu(), slots=slots.npu(),
             cos_sin_cache=torch.cat((angles.cos(), angles.sin()), 1).npu(), eps=1e-6, is_neox=neox)
    return host, a, b, cache_pair(pages, block, 96 if stress else 0)


def prolog_inputs(a):
    """Represent the same Q rotation as the expanded tables used by the MQA fusions."""
    args = a.copy()
    cos, sin = args.pop("rope_cos"), args.pop("rope_sin")
    args["q_cos_sin_cache"] = torch.cat((cos[:, ::2], sin[:, ::2]), dim=1)
    args["q_positions"] = torch.arange(len(cos), dtype=torch.int32).npu()
    args["descale_qr"] = args["descale_qr"].view(torch.int16).squeeze(-1)
    return args


def test_interface(dg):
    assert callable(dg.index_prolog)


@torch.inference_mode()
def test_rejects_invalid_inputs_before_cache_write(dg):
    _, a, b, (storage, cache, _, _) = make_case(17, 9)
    args = dict(**prolog_inputs(a), **b, index_k_cache=cache)
    for change in (dict(slots=b["slots"][:8]), dict(positions=b["positions"].float()),
                   dict(eps=0.), dict(softmax_scale=float("nan")), dict(x=a["x"][:16]),
                   dict(norm_weight=b["norm_weight"][:-1]), dict(q_cos_sin_cache=args["q_cos_sin_cache"][:, :32]),
                   dict(q_positions=args["q_positions"].long()), dict(q_positions=args["q_positions"][:-1]),
                   dict(descale_qr=a["descale_qr"]), dict(descale_qr=args["descale_qr"][:, :19]),
                   dict(w=torch.empty(17, 32, dtype=torch.float32, device="npu")),
                   dict(q=storage[:1]), dict(index_k_cache=cache[..., :64]),
                   dict(descale_qr=storage[:17 * 40].view(torch.int16).reshape(17, 20))):
        with pytest.raises((RuntimeError, ValueError)):
            dg.index_prolog(**{**args, **change})
    assert (storage.cpu() == 0xA5).all()


@pytest.mark.parametrize("t,s,block", [(1, 0, 64), (17, 17, 64), (96, 48, 64), (96, 96, 64),
                                       (129, 129, 64), (4096, 2048, 64), (4096, 4096, 128)])
@torch.inference_mode()
def test_cpu_oracle_all_outputs(dg, t, s, block):
    """Check Q, scales, W and every cache byte without either standalone kernel."""
    host, a, b, caches = make_case(t, s, block, stress=s != 4096)
    storage, cache, _, _ = caches
    expected = storage.cpu()
    gen = torch.Generator().manual_seed(8243 + s)
    # Use non-monotone Q positions, including repeats and both endpoints, independently of K.
    a = prolog_inputs(a)
    q_table = torch.cat((host["rope_cos"][:, ::2], host["rope_sin"][:, ::2]), dim=1)
    ids = torch.randint(t, (t,), dtype=torch.int32, generator=gen)
    ids[::3], ids[1::3] = t - 1, 0
    a["q_positions"] = ids.npu()
    host["rope_cos"], host["rope_sin"] = q_table[ids.long()].repeat_interleave(2, dim=1).chunk(2, dim=1)
    if t != 17:
        pairs = host["descale_qr"].view(torch.int16).squeeze(-1)
        padded = torch.nn.functional.pad(pairs.T.contiguous(), (0, 5 if t == 129 else 0))
        a["descale_qr"] = padded.npu().T[:t]
    # A one-hot projection selects a distinct signed unit per K channel.
    # RMS is exactly 1. With eps=1e-6 each scaled value rounds back to
    # its chosen BF16 magnitude, and every group has an exact peak of 6*scale.
    latent = torch.randint(2, (s, 512), generator=gen).mul_(2).sub_(1)
    cols = torch.randperm(512, generator=gen)[:128]
    wk = torch.zeros(128, 512, dtype=torch.bfloat16)
    wk[torch.arange(128), cols] = 1
    codes = torch.arange(128) % 7 + 1
    scales = torch.tensor([126, 127, 128, 129], dtype=torch.uint8)
    mags = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6.])
    gamma = mags[codes] * torch.tensor([0.5, 1., 2., 4.]).repeat_interleave(32)
    table = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]]).repeat_interleave(32, dim=1)
    pos = torch.randint(4, (s,), generator=gen, dtype=torch.int32)
    # Rotate signed E2M1 code magnitudes by quadrant. A pair shares a
    # scale, so this only permutes signs and codes within a group.
    signed = latent[:, cols] * codes
    even, odd = signed[:, 64::2].clone(), signed[:, 65::2].clone()
    cos, sin = table[pos.long(), 0:1].long(), table[pos.long(), 32:33].long()
    signed[:, 64::2] = even * cos - odd * sin
    signed[:, 65::2] = odd * cos + even * sin
    nibble = signed.abs().byte() | ((signed < 0).byte() << 3)
    packed = nibble[:, ::2] | (nibble[:, 1::2] << 4)
    slots = b["slots"].cpu()
    for i, slot in enumerate(slots.tolist()):
        if not 0 <= slot < cache.size(0) * block:
            pos[i] = -40000
            continue
        page, offset = divmod(slot, block)
        base = cache.storage_offset() + page * cache.stride(0)
        data, sf = base + offset * 64, base + block * 64 + offset * 4
        expected[data:data + 64] = packed[i]
        expected[sf:sf + 4] = scales
    b.update(latent=latent.bfloat16().npu(), wk=wk.npu(), norm_weight=gamma.bfloat16().npu(),
             positions=pos.npu(), cos_sin_cache=table.npu())
    got = dg.index_prolog(**a, **b, index_k_cache=cache)
    assert got[3].data_ptr() == cache.data_ptr()
    q, sf, w = golden(host, a["softmax_scale"])
    want = q.view(torch.int8), sf.view(torch.int16).squeeze(-1), w.bfloat16()
    for result, ref in zip(got[:3], want, strict=True):
        assert result.dtype == ref.dtype and result.shape == ref.shape
        assert torch.equal(result.cpu().view(torch.uint8), ref.view(torch.uint8))
    torch.testing.assert_close(storage.cpu(), expected, rtol=0, atol=0)
