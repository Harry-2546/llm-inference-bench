# d100k.py: D100_L3 fused drafted/verified token counts.
import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _draft_counts_kernel(
    cu_num_logits_ptr,
    idx_mapping_ptr,
    draft_tokens_ptr,
    draft_tokens_stride,
    draft_tokens_rows,
    out_drafted_ptr,
    out_verified_ptr,
    num_reqs,
    num_bonus,
    K: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    if r < num_reqs:
        slot = tl.load(idx_mapping_ptr + r).to(tl.int64)
        # Match PyTorch advanced indexing for any negative placeholder slot.
        slot = tl.where(slot < 0, slot + draft_tokens_rows, slot)
        base = draft_tokens_ptr + slot * draft_tokens_stride
        d0 = 0
        for j in tl.static_range(K):
            t = tl.load(base + j)
            d0 += (t != -1).to(tl.int32)
        c0 = tl.load(cu_num_logits_ptr + r).to(tl.int64)
        c1 = tl.load(cu_num_logits_ptr + r + 1).to(tl.int64)
        v = tl.minimum(((c1 - c0) - num_bonus).to(tl.int64), d0.to(tl.int64))
        tl.store(out_drafted_ptr + r, d0.to(tl.int64))
        tl.store(out_verified_ptr + r, v)


def get_num_drafted_and_verified(
    draft_tokens: torch.Tensor,
    idx_mapping: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_bonus: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused equivalent of:
    draft_tokens = req_states.draft_tokens[idx_mapping]
    num_drafted = (draft_tokens != -1).sum(dim=-1)
    num_in_forward = cu_num_logits.diff() - num_bonus
    num_verified = torch.minimum(num_in_forward, num_drafted)
    """
    num_reqs = idx_mapping.shape[0]
    out_drafted = cu_num_logits.new_empty((num_reqs,), dtype=torch.int64)
    out_verified = cu_num_logits.new_empty((num_reqs,), dtype=torch.int64)
    if num_reqs == 0:
        return out_drafted, out_verified
    if draft_tokens.shape[1] == 0:
        num_drafted = torch.zeros(
            (num_reqs,), dtype=torch.int64, device=cu_num_logits.device
        )
        num_in_forward = cu_num_logits.diff() - int(num_bonus)
        return num_drafted, torch.minimum(num_in_forward, num_drafted)
    _draft_counts_kernel[(num_reqs,)](
        cu_num_logits,
        idx_mapping,
        draft_tokens,
        draft_tokens.stride(0),
        draft_tokens.shape[0],
        out_drafted,
        out_verified,
        num_reqs,
        int(num_bonus),
        K=draft_tokens.shape[1],
        num_warps=1,
    )
    return out_drafted, out_verified
