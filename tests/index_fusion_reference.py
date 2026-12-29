"""Independent QW reference and input builders for the five Index fusions."""
import torch


def make_inputs(t):
    gen = torch.Generator().manual_seed(714 + t)

    def integers(shape, dtype):
        return torch.randint(-4, 5, shape, generator=gen, dtype=torch.int8).float().to(dtype)

    def scales(rows):
        return torch.randint(126, 129, (rows, 20, 2), generator=gen, dtype=torch.uint8)

    # Dyadic operands and quadrant rotations keep all intermediate dot products
    # exactly representable in FP32 for a byte-for-byte quantization oracle.
    quadrant = torch.randint(4, (t, 32), generator=gen).repeat_interleave(2, dim=1)
    x = integers((t + 3, 5120), torch.bfloat16)
    x[t:] = float('nan')
    return dict(
        x=x, qr=integers((t, 1280), torch.float8_e4m3fn),
        wqb=integers((4096, 1280), torch.float8_e4m3fn),
        ww=integers((32, 5120), torch.bfloat16),
        descale_qr=scales(t), descale_wqb=scales(4096),
        rope_sin=torch.tensor([0., 1., 0., -1.])[quadrant],
        rope_cos=torch.tensor([1., 0., -1., 0.])[quadrant],
    )


def quantize_q(values):
    t, heads, dim = values.shape
    groups = values.reshape(t, heads, dim // 32, 32)
    peak = groups.abs().amax(dim=-1)
    # peak = fraction * 2**exponent. Since 6 = 0.75 * 2**3,
    # this computes ceil(log2(peak / 6)) without underflowing peak / 6.
    fraction, exponent = torch.frexp(peak)
    scale_byte = (127 + exponent - 3 + (fraction > 0.75).int()).clamp_min(1)
    scale_byte = torch.where(peak == 0, 127, scale_byte).byte()
    normalized = groups / torch.exp2(scale_byte.float() - 127).unsqueeze(-1)
    magnitude = normalized.abs()
    # Odd lower codes lose midpoint ties to their even upper neighbor.
    nibbles = torch.zeros_like(normalized, dtype=torch.uint8)
    for code, threshold in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
        nibbles += magnitude >= threshold if code % 2 else magnitude > threshold
    nibbles |= (normalized < 0).byte() << 3
    nibbles = nibbles.reshape_as(values)
    packed = nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)
    return packed, scale_byte.reshape(t, heads, dim // 64, 2)


def golden(inputs, softmax_scale):
    def decode(data, descale):
        rows = data.size(0)
        scales = torch.exp2(descale.reshape(rows, -1).float() - 127)
        return data.float() * scales.repeat_interleave(32, dim=1)

    wqb = decode(inputs['wqb'], inputs['descale_wqb'])
    ww = inputs['ww'].float()
    t = inputs['qr'].size(0)
    q = torch.empty((t, 32, 64), dtype=torch.uint8)
    descale_q = torch.empty((t, 32, 2, 2), dtype=torch.uint8)
    w = torch.empty((t, 32), dtype=torch.float32)
    # Bound FP32 score and quantization temporaries independently of the token
    # count. The immutable weight matrices are decoded only once.
    for start in range(0, t, 512):
        rows = slice(start, min(start + 512, t))
        qr = decode(inputs['qr'][rows], inputs['descale_qr'][rows])
        scores = (qr @ wqb.T).reshape(-1, 32, 128)
        tail = scores[..., 64:]
        pairs = tail.unflatten(-1, (32, 2))
        rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
        scores[..., 64:] = tail * inputs['rope_cos'][rows, None] + rotated * inputs['rope_sin'][rows, None]
        q[rows], descale_q[rows] = quantize_q(scores)
        w[rows] = (inputs['x'][rows].float() @ ww.T) * softmax_scale
    return q, descale_q, w


def to_device(inputs, raw_bytes=False):
    import torch_npu
    device_inputs = {}
    for name, tensor in inputs.items():
        if raw_bytes and name in ('qr', 'wqb'):
            tensor = tensor.view(torch.uint8)
        tensor = tensor.npu()
        if name in ('wqb', 'ww'):
            tensor = torch_npu.npu_format_cast(tensor, 29)
        device_inputs[name] = tensor
    return device_inputs


def cache_pair(pages, block, gap):
    page_stride = block * 68 + gap
    shape = (pages, block, 1, 68)
    stride = (page_stride, 68, 68, 1)
    storage = torch.full((pages * page_stride + 64,), 0xA5, dtype=torch.uint8, device="npu")
    ref = storage.clone()
    return storage, storage.as_strided(shape, stride, 32), ref, ref.as_strided(shape, stride, 32)


def assert_valid_topk(scores, ids, lengths, pad=torch.iinfo(torch.int32).max):
    """Validate the selected values without fixing a tie order at the cutoff."""
    for row, selected, length in zip(scores.cpu(), ids.cpu(), lengths, strict=True):
        n = min(selected.numel(), length)
        assert (selected[n:] == pad).all()
        if n:
            ix = selected[:n].long()
            assert ix.min() >= 0 and ix.max() < length and ix.unique().numel() == n
            want = row[:length].float().topk(n).values
            got = row[ix].float().sort(descending=True).values
            torch.testing.assert_close(got, want, rtol=0, atol=0)
