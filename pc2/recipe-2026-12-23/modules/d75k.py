# d75k.py: D100_M1/M2 draft sparse top-G sampling with dense-cache maintenance,
# and (D100_M2) fused update_draft_inputs.
import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    _log1p_neg_stable,
    murmur3_uniform32,
    spec_step_seed,
)

_DRAFT_SALT = tl.constexpr(1 << 30)
_INT32_MAX = tl.constexpr(2147483647)


@triton.jit
def _draft_sparse_core(
    keys_ptr,
    stride_keys,
    rows,
    k_per_rank,
    n_keys,
    vocab_size,
    G: tl.constexpr,
    BLOCK_KEYS: tl.constexpr,
    G_BLOCK: tl.constexpr,
    RAW_KEYS: tl.constexpr,
    cache_ptr,
    cache_stride_0,
    cache_stride_1,
    cache_col_ptr,
    prev_ptr,
    prev_stride_0,
    prev_stride_1,
    idx_mapping_ptr,
    seeds_ptr,
    pos_ptr,
    temp_ptr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_KEYS)
    m = offs < n_keys
    if RAW_KEYS:
        rank = offs // k_per_rank
        kk = offs - rank * k_per_rank
        k = tl.load(
            keys_ptr + (rank * rows + row) * k_per_rank + kk,
            mask=m,
            other=-9223372036854775807 - 1,
        )
    else:
        k = tl.load(
            keys_ptr + row * stride_keys + offs, mask=m,
            other=-9223372036854775807 - 1,
        )
    k = tl.sort(k, dim=0, descending=True)
    ordered = (k >> 32).to(tl.int32)
    bits = ordered ^ ((ordered >> 31) & 0x7FFFFFFF)
    v = bits.to(tl.float32, bitcast=True)
    idx = 4294967295 - (k & 4294967295)
    idx = tl.minimum(idx, vocab_size - 1)
    top = (offs < G) & m
    valid = top & (v > float("-inf"))

    req = tl.load(idx_mapping_ptr + row).to(tl.int64)
    is_valid = req >= 0
    temp = tl.load(temp_ptr + req, mask=is_valid, other=0.0).to(tl.float32)
    pos = tl.load(pos_ptr + row).to(tl.int64)
    seed = tl.load(seeds_ptr + req, mask=is_valid, other=0).to(tl.int64)
    col = tl.load(cache_col_ptr).to(tl.int64)
    seed = spec_step_seed(seed, col)

    val_cache = v.to(cache_ptr.dtype.element_ty)
    idx_i32 = idx.to(tl.int32)

    if is_valid:
        cache_base = req * cache_stride_0 + col * cache_stride_1
        # Clear this (row, step)'s previous top-G entries before writing the new ones.
        g_offs = tl.arange(0, G_BLOCK)
        old = tl.load(
            prev_ptr + req * prev_stride_0 + col * prev_stride_1 + g_offs,
            mask=g_offs < G,
            other=-1,
        ).to(tl.int64)
        old_mask = (g_offs < G) & (old >= 0)
        old_idx = tl.minimum(tl.maximum(old, 0), vocab_size - 1)
        neg_inf = tl.full((G_BLOCK,), float("-inf"), cache_ptr.dtype.element_ty)
        tl.store(cache_ptr + cache_base + old_idx, neg_inf, mask=old_mask)
        tl.debug_barrier()
        tl.store(cache_ptr + cache_base + idx, val_cache, mask=valid)
        tl.store(
            prev_ptr + req * prev_stride_0 + col * prev_stride_1 + offs,
            idx_i32,
            mask=top,
        )

    logits = tl.where(valid, val_cache.to(tl.float32), float("-inf"))
    if temp != 0.0:
        logits = logits / temp
        noise_pos = pos + _DRAFT_SALT
        u = murmur3_uniform32(seed, noise_pos, idx_i32)
        gumbel_noise = -tl.log(-_log1p_neg_stable(u))
        logits = tl.where(valid, logits + gumbel_noise, float("-inf"))

    best = tl.max(logits, axis=0)
    is_nan = valid & (logits != logits)
    has_nan = tl.max(is_nan.to(tl.int32), axis=0) > 0
    if has_nan:
        winner = tl.min(tl.where(is_nan, idx_i32, _INT32_MAX), axis=0)
    else:
        is_max = valid & (logits == best)
        has_any = tl.max(is_max.to(tl.int32), axis=0) > 0
        winner = tl.min(tl.where(is_max, idx_i32, _INT32_MAX), axis=0)
        winner = tl.where(has_any, winner, 0)
    return winner.to(tl.int64)


@triton.jit
def _draft_sparse_sample_kernel(
    keys_ptr,
    stride_keys,
    rows,
    k_per_rank,
    n_keys,
    vocab_size,
    cache_ptr,
    cache_stride_0,
    cache_stride_1,
    cache_col_ptr,
    prev_ptr,
    prev_stride_0,
    prev_stride_1,
    idx_mapping_ptr,
    seeds_ptr,
    pos_ptr,
    temp_ptr,
    sampled_ptr,
    G: tl.constexpr,
    BLOCK_KEYS: tl.constexpr,
    G_BLOCK: tl.constexpr,
    RAW_KEYS: tl.constexpr,
):
    winner = _draft_sparse_core(
        keys_ptr, stride_keys, rows, k_per_rank, n_keys, vocab_size,
        G, BLOCK_KEYS, G_BLOCK, RAW_KEYS,
        cache_ptr, cache_stride_0, cache_stride_1, cache_col_ptr,
        prev_ptr, prev_stride_0, prev_stride_1,
        idx_mapping_ptr, seeds_ptr, pos_ptr, temp_ptr,
    )
    row = tl.program_id(0).to(tl.int64)
    tl.store(sampled_ptr + row, winner)


@triton.jit
def _draft_sparse_sample_update_kernel(
    keys_ptr,
    stride_keys,
    rows,
    k_per_rank,
    n_keys,
    vocab_size,
    cache_ptr,
    cache_stride_0,
    cache_stride_1,
    cache_col_ptr,
    prev_ptr,
    prev_stride_0,
    prev_stride_1,
    idx_mapping_ptr,
    seeds_ptr,
    pos_ptr,
    temp_ptr,
    sampled_ptr,
    out_draft_tokens_ptr,
    out_draft_tokens_stride,
    next_input_hidden_states_ptr,
    next_input_hidden_states_stride,
    input_ids_ptr,
    positions_ptr,
    sample_src_positions_ptr,
    seq_lens_ptr,
    draft_tokens_ptr,
    current_draft_step_ptr,
    hidden_states_ptr,
    hidden_states_stride,
    hidden_size,
    max_model_len_ptr,
    num_speculative_steps,
    G: tl.constexpr,
    BLOCK_KEYS: tl.constexpr,
    G_BLOCK: tl.constexpr,
    RAW_KEYS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ADVANCE_DRAFT_POSITIONS: tl.constexpr,
):
    winner = _draft_sparse_core(
        keys_ptr, stride_keys, rows, k_per_rank, n_keys, vocab_size,
        G, BLOCK_KEYS, G_BLOCK, RAW_KEYS,
        cache_ptr, cache_stride_0, cache_stride_1, cache_col_ptr,
        prev_ptr, prev_stride_0, prev_stride_1,
        idx_mapping_ptr, seeds_ptr, pos_ptr, temp_ptr,
    )
    req_idx = tl.program_id(0).to(tl.int64)
    tl.store(sampled_ptr + req_idx, winner)
    # Order the core's reads (pos/temp/seed/cache) before the input updates.
    tl.debug_barrier()
    step = tl.load(current_draft_step_ptr)
    tl.store(
        out_draft_tokens_ptr + req_idx * out_draft_tokens_stride + step,
        winner,
    )
    if step >= num_speculative_steps - 1:
        return
    sample_position = tl.load(sample_src_positions_ptr + req_idx)
    tl.store(sample_src_positions_ptr + req_idx, sample_position + 1)
    tl.store(input_ids_ptr + req_idx, winner)
    for i in range(0, hidden_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < hidden_size
        hidden_states = tl.load(
            hidden_states_ptr + req_idx * hidden_states_stride + block,
            mask=mask,
        )
        tl.store(
            next_input_hidden_states_ptr
            + req_idx * next_input_hidden_states_stride
            + block,
            hidden_states,
            mask=mask,
        )
    if ADVANCE_DRAFT_POSITIONS:
        max_model_len = tl.load(max_model_len_ptr)
        position = tl.load(positions_ptr + req_idx)
        position = tl.minimum(position + 1, max_model_len - 1)
        tl.store(positions_ptr + req_idx, position)
        seq_len = tl.load(seq_lens_ptr + req_idx)
        seq_len = tl.minimum(seq_len + 1, max_model_len)
        tl.store(seq_lens_ptr + req_idx, seq_len)


def _prepare(dv, sample_hidden_states, sample_src_positions, idx_mapping, temperature,
             seeds, draft_step, draft_logits, prev_idx, g):
    keys, rows, k, tp, raw_shape, static_dtype = dv.d100_sparse_keys(sample_hidden_states)
    cache = draft_logits.values
    if static_dtype != cache.dtype:
        raise RuntimeError(
            f"D100 sparse draft: static logits dtype {static_dtype} != cache dtype {cache.dtype}"
        )
    idx_mapping = idx_mapping.contiguous()
    pos = sample_src_positions.contiguous()
    draft_step = draft_step.contiguous()
    sampled = keys.new_empty(rows, dtype=torch.int64)
    n_keys = k * tp
    raw = raw_shape is not None
    if rows == 0:
        return sampled, None, keys, rows, k, tp, n_keys, raw, cache, idx_mapping, pos, draft_step
    args = (
        keys, keys.stride(0), rows, k, n_keys, cache.shape[-1],
        cache, cache.stride(0), cache.stride(1), draft_step,
        prev_idx, prev_idx.stride(0), prev_idx.stride(1),
        idx_mapping, seeds, pos, temperature,
    )
    meta = (keys, rows, k, tp, n_keys, raw, cache, idx_mapping, pos, draft_step)
    return sampled, args, *meta


def draft_sparse_sample(dv, sample_hidden_states, sample_src_positions, idx_mapping,
                        temperature, seeds, draft_step, draft_logits, prev_idx, g):
    sampled, args, *meta = _prepare(
        dv, sample_hidden_states, sample_src_positions, idx_mapping, temperature,
        seeds, draft_step, draft_logits, prev_idx, g,
    )
    if args is None:
        return sampled
    (keys, rows, k, tp, n_keys, raw, cache, idx_mapping, pos, draft_step) = meta
    _draft_sparse_sample_kernel[(rows,)](
        *args,
        sampled,
        G=g,
        BLOCK_KEYS=triton.next_power_of_2(n_keys),
        G_BLOCK=triton.next_power_of_2(g),
        RAW_KEYS=raw,
        num_warps=4,
    )
    return sampled


def draft_sparse_sample_and_update(
    dv,
    sample_hidden_states,
    sample_src_positions,
    idx_mapping,
    temperature,
    seeds,
    draft_step,
    draft_logits,
    prev_idx,
    g,
    feedback_hidden_states,
    output_draft_tokens,
    next_input_hidden_states,
    input_buffers,
    sample_src_positions_out,
    num_reqs,
    max_model_len,
    num_speculative_steps,
    advance_draft_positions=True,
):
    sampled, args, *meta = _prepare(
        dv, sample_hidden_states, sample_src_positions, idx_mapping, temperature,
        seeds, draft_step, draft_logits, prev_idx, g,
    )
    if args is None:
        return sampled
    (keys, rows, k, tp, n_keys, raw, cache, idx_mapping, pos, draft_step) = meta
    assert rows == num_reqs
    _, hidden_size = feedback_hidden_states.shape
    _draft_sparse_sample_update_kernel[(rows,)](
        *args,
        sampled,
        output_draft_tokens,
        output_draft_tokens.stride(0),
        next_input_hidden_states,
        next_input_hidden_states.stride(0),
        input_buffers.input_ids,
        input_buffers.positions,
        sample_src_positions_out,
        input_buffers.seq_lens,
        keys,  # draft_tokens_ptr is the sampled token source in the old kernel
        draft_step,
        feedback_hidden_states,
        feedback_hidden_states.stride(0),
        hidden_size,
        max_model_len,
        num_speculative_steps,
        G=g,
        BLOCK_KEYS=triton.next_power_of_2(n_keys),
        G_BLOCK=triton.next_power_of_2(g),
        RAW_KEYS=raw,
        BLOCK_SIZE=1024,
        ADVANCE_DRAFT_POSITIONS=advance_draft_positions,
        num_warps=4,
    )
    return sampled
