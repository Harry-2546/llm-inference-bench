"""D73: FlashInfer CuTe-DSL warp split-K bf16 GEMM for the MTP draft layer.

`torch.ops.d73.bf16_lin(x, w)` computes ``y = x @ w.T`` with:
  * x: row-major bf16 (M, K)
  * w: row-major bf16 (N, K), the same layout as vLLM/F.linear's weight
The kernel receives ``w.t()`` as a column-major (K, N) view, so no transposed
weight copy is ever made (extra weight memory: 0 bytes).

Covered shapes are the MTP draft layer's TP4 self_attn linears:
    qkv_proj: N=4224, K=2560
    o_proj:   N=2560, K=1536
for M=1..32 (and any other shape falls back to torch.nn.functional.linear).
The tactic assumes RTX 5090 / SM120 with 170 SMs and 99 KiB per-CTA shared
memory, matching FlashInfer main's warp_splitk default_tactic() for these shapes.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

_MAX_M = max(1, min(32, int(os.environ.get("D73_MAX_M", "32"))))

# (N, K) -> ((max_m, (output_tile, token_tile, k_tile, stages, b_loader_warps)), ...)
# Exactly the no-autotune default_tactic() chosen by gemm_base.py at
# e9882df2a584b8b130be7d33338441ba1223a360 (SM120 prefers warp split-K over
# direct for both shapes; only the token tile / stages change with M).
_TACTICS = {
    (4224, 2560): (
        (8, (32, 8, 256, 4, 2)),
        (16, (32, 16, 256, 3, 2)),
        (32, (32, 32, 256, 2, 2)),
    ),
    (2560, 1536): (
        (8, (16, 8, 256, 6, 1)),
        (16, (16, 16, 256, 5, 2)),
        (32, (16, 32, 256, 3, 2)),
    ),
}

_kernel_mod = None
_tactic_objs: dict = {}
_arch_ok_cache: dict = {}


def _arch_ok(device: torch.device) -> bool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ok = _arch_ok_cache.get(idx)
    if ok is None:
        ok = torch.cuda.get_device_capability(idx) == (12, 0)
        _arch_ok_cache[idx] = ok
    return ok


def _kernel():
    global _kernel_mod
    if _kernel_mod is None:
        from d73k import dense_bf16_gemm_warp_splitk as mod

        _kernel_mod = mod
    return _kernel_mod


def covered(n: int, k: int) -> bool:
    return (n, k) in _TACTICS


def _resolve(m: int, n: int, k: int):
    table = _TACTICS.get((n, k))
    if table is None or not (1 <= m <= _MAX_M):
        return None
    for max_m, fields in table:
        if m <= max_m:
            return fields
    return None


def _tactic_obj(n: int, k: int, fields):
    key = (n, k, fields)
    obj = _tactic_objs.get(key)
    if obj is None:
        obj = _kernel().WarpSplitKTactic(*fields)
        _tactic_objs[key] = obj
    return obj


@torch.library.custom_op("d73::bf16_lin", mutates_args=())
def bf16_lin_op(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if x.ndim != 2 or w.ndim != 2:
        return F.linear(x, w)
    m, k = x.shape
    n = w.shape[0]
    fields = _resolve(m, n, k)
    if (
        fields is None
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or x.device.type != "cuda"
        or w.device != x.device
        or not _arch_ok(x.device)
        or w.shape[1] != k
        or x.stride() != (k, 1)
        or w.stride() != (k, 1)
        or x.data_ptr() % 32
        or w.data_ptr() % 32
    ):
        return F.linear(x, w)
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    # pdl=False matches our L2-cold microbenchmark measurements.
    _kernel().run_warp_splitk_dense(x, w.t(), y, False, _tactic_obj(n, k, fields))
    return y


@bf16_lin_op.register_fake
def _(x, w):
    return x.new_empty((*x.shape[:-1], w.shape[0]))
