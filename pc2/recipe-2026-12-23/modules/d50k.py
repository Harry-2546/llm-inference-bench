# d50k.py: D50 top-k/top-p over the D39 candidates only (instead of the full-vocab Triton filter).
import torch

from vllm.triton_utils import tl, triton

# The gathered D39 keys of the current verify step (set by compute_logits_sparse, taken
# by the sampler once). A tuple (keys, rows, k_per_rank, tp) is stored when D100_L4 keeps
# the raw dim=0 all-gather block layout instead of the [rows, tp*k] contiguous layout.
STASH = [None]


@triton.jit
def _d50_filter(keys_ptr, logits_ptr, k_ptr, p_ptr, n_keys, stride_k, stride_l, vocab,
                rows, k_per_rank, k_scalar, p_scalar,
                HAS_K: tl.constexpr, HAS_P: tl.constexpr,
                USE_SCALAR_K: tl.constexpr, USE_SCALAR_P: tl.constexpr,
                RAW_KEYS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < n_keys
    if RAW_KEYS:
        # Raw dim=0 all-gather layout: [tp * rows, k_per_rank], rank-major offsets.
        rank = offs // k_per_rank
        kk = offs - rank * k_per_rank
        key = tl.load(keys_ptr + (rank * rows + row) * k_per_rank + kk, mask=m, other=0)
    else:
        key = tl.load(keys_ptr + row * stride_k + offs, mask=m, other=0)
    ordered = (key >> 32).to(tl.int32)
    bits = ordered ^ ((ordered >> 31) & 0x7FFFFFFF)
    kv = bits.to(tl.float32, bitcast=True)
    idx = 4294967295 - (key & 4294967295)
    idx = tl.minimum(idx, vocab - 1)
    cand = m & (kv > float("-inf"))
    v = tl.load(logits_ptr + row * stride_l + idx, mask=cand, other=float("-inf"))
    fin = cand & (v > float("-inf"))
    # Sort by (value desc, index asc): monotonic value bits << 32 | (2^32 - 1 - index).
    vb = (v + 0.0).to(tl.int32, bitcast=True)
    vo = vb ^ ((vb >> 31) & 0x7FFFFFFF)
    skey = (vo.to(tl.int64) << 32) | (4294967295 - idx)
    skey = tl.where(fin, skey, -9223372036854775807 - 1)
    skey = tl.sort(skey, dim=0, descending=True)
    so = (skey >> 32).to(tl.int32)
    sbits = so ^ ((so >> 31) & 0x7FFFFFFF)
    sv = sbits.to(tl.float32, bitcast=True)
    sidx = 4294967295 - (skey & 4294967295)
    sfin = skey != -9223372036854775807 - 1
    keep = sfin
    if HAS_K:
        if USE_SCALAR_K:
            kk_val = k_scalar.to(tl.int32)
        else:
            kk_val = tl.load(k_ptr + row)
        keep = keep & (offs < kk_val)
    if HAS_P:
        if USE_SCALAR_P:
            pp = p_scalar.to(tl.float32)
        else:
            pp = tl.load(p_ptr + row)
        mx = tl.max(tl.where(keep, sv, float("-inf")), axis=0)
        e = tl.where(keep, tl.exp(sv - mx), 0.0)
        tot = tl.sum(e, axis=0)
        cum = tl.cumsum(e, axis=0)
        # Keep i while the mass before i is below p: the smallest prefix reaching p
        # (compared as the Triton filter's tiers do: cumsum - w < p * total).
        keep = keep & (((cum - e) < pp * tot) | (offs == 0) | (pp >= 1.0))
    drop = sfin & (~keep)
    sidx = tl.minimum(tl.maximum(sidx, 0), vocab - 1)
    tl.store(logits_ptr + row * stride_l + sidx, float("-inf"), mask=drop)


def d50_filter(keys, logits, k, p, scalar=False, raw_shape=None):
    """Mask logits[r] outside its top-k, then outside its top-p nucleus, looking only at the
    indices in keys[r] (every finite logit of a D39 row is one of them). In place.

    raw_shape=(rows, k_per_rank, tp) selects the D100_L4 raw dim=0 all-gather layout.
    scalar=True means k/p are Python scalars (or None) instead of device tensors.
    """
    assert keys.dtype == torch.int64 and logits.dtype == torch.float32
    if raw_shape is None:
        assert keys.stride(1) == 1 and keys.shape[0] == logits.shape[0]
        rows = keys.shape[0]
        n = keys.shape[1]
        k_per_rank_arg = 1
        raw_keys = False
        stride_k = keys.stride(0)
    else:
        rows, k_per_rank_arg, tp = raw_shape
        assert keys.is_contiguous() and keys.numel() == rows * k_per_rank_arg * tp
        n = k_per_rank_arg * tp
        raw_keys = True
        stride_k = 0
    assert logits.stride(1) == 1 and rows == logits.shape[0]
    empty_i = torch.empty(0, dtype=torch.int32, device=logits.device)
    empty_f = torch.empty(0, dtype=torch.float32, device=logits.device)
    if scalar:
        assert k is None or not torch.is_tensor(k)
        assert p is None or not torch.is_tensor(p)
        k_tensor = empty_i
        p_tensor = empty_f
        k_scalar = 0 if k is None else int(k)
        p_scalar = 0.0 if p is None else float(p)
        use_scalar_k = k is not None
        use_scalar_p = p is not None
    else:
        k_tensor = empty_i if k is None else k.to(torch.int32).contiguous()
        p_tensor = empty_f if p is None else p.to(torch.float32).contiguous()
        k_scalar = 0
        p_scalar = 0.0
        use_scalar_k = False
        use_scalar_p = False
    _d50_filter[(rows,)](
        keys, logits,
        k_tensor, p_tensor,
        n, stride_k, logits.stride(0), logits.shape[1],
        rows, k_per_rank_arg, k_scalar, p_scalar,
        HAS_K=k is not None, HAS_P=p is not None,
        USE_SCALAR_K=use_scalar_k, USE_SCALAR_P=use_scalar_p,
        RAW_KEYS=raw_keys,
        BLOCK=triton.next_power_of_2(n), num_warps=4,
    )
    return logits
