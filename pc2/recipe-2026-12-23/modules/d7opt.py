# Local test patch (2026-12-07): small-M decode kernels for Qwen4Exp on SM120.
# Env switches (all default off):
#   D7_HCFP8=1    HC down/up projections read FP8 (per-row scale) weights
#   D7_ROUTER=1   router logits via split-K GEMV instead of cuBLAS
#   D7_SHGATE=1   shared-expert gate GEMV + sigmoid + mul in one kernel
#   D7_SHPAD=1    SiluAndMul writes the zero-padded b12x down input directly
import os

import torch
import triton
import triton.language as tl

HCFP8 = os.environ.get("D7_HCFP8", "0") == "1"
ROUTER = os.environ.get("D7_ROUTER", "0") == "1"
SHGATE = os.environ.get("D7_SHGATE", "0") == "1"
SHPAD = os.environ.get("D7_SHPAD", "0") == "1"
MAX_M = int(os.environ.get("D7_MAX_M", "32"))
PDL = os.environ.get("D7_PDL", "0") == "1"
FP8 = torch.float8_e4m3fn


def _bm(m: int) -> int:
    return max(16, triton.next_power_of_2(m))


# ---------------------------------------------------------------------------
# Split-K GEMV: out[M, N] = x[M, K] @ (w[N, K] * scale[N])^T, bf16 out.
# The last CTA of each N tile sums the partials in fixed order and resets the
# tile counter, so no zeroing pass is needed and results are deterministic.
# EPI 0: plain bf16 round. EPI 1: HC down epilogue, SiLU(x / HC) on cols < RANK
# after the bf16 round (same boundary as the CuTe kernel).
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["M"])
def _splitk_kernel(
    x_ptr, w_ptr, s_ptr, out_ptr, part_ptr, cnt_ptr,
    M, stride_x, stride_o,
    N: tl.constexpr, K: tl.constexpr, S: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    HAS_SCALE: tl.constexpr, EPI: tl.constexpr, RANK: tl.constexpr, HC: tl.constexpr,
    launch_pdl: tl.constexpr = False,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    KS: tl.constexpr = K // S
    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mmask = rm < M
    nmask = rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k0 = pid_s * KS
    for kb in range(0, KS, BK):
        k = k0 + kb + rk
        x = tl.load(x_ptr + rm[:, None] * stride_x + k[None, :], mask=mmask[:, None], other=0.0)
        w = tl.load(w_ptr + rn[:, None] * K + k[None, :], mask=nmask[:, None], other=0.0)
        acc = tl.dot(x.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)), acc)
    if HAS_SCALE:
        sc = tl.load(s_ptr + rn, mask=nmask, other=0.0)
        acc = acc * sc[None, :]
    poffs = (pid_s * BM + rm[:, None]) * N + rn[None, :]
    pmask = mmask[:, None] & nmask[None, :]
    tl.store(part_ptr + poffs, acc, mask=pmask)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.debug_barrier()
    old = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel")
    if old == S - 1:
        tot = tl.zeros((BM, BN), dtype=tl.float32)
        for s in tl.static_range(S):
            p = tl.load(part_ptr + (s * BM + rm[:, None]) * N + rn[None, :], mask=pmask,
                        other=0.0, cache_modifier=".cg")
            tot += p
        y = tot.to(tl.bfloat16).to(tl.float32)
        if EPI == 1:
            z = y / HC
            act = z * tl.sigmoid(z)
            y = tl.where((rn < RANK)[None, :], act, y)
        tl.store(out_ptr + rm[:, None] * stride_o + rn[None, :], y.to(tl.bfloat16), mask=pmask)
        tl.atomic_xchg(cnt_ptr + pid_n, 0)


class SplitKGemv:
    """Owns the partial and counter buffers for one weight (fixed addresses)."""

    def __init__(self, n: int, k: int, bn: int, s: int, device, max_m: int = MAX_M):
        assert k % s == 0
        self.n, self.k, self.bn, self.s = n, k, bn, s
        self.bk = 128 if (k // s) % 128 == 0 else 64
        assert (k // s) % self.bk == 0
        self.tiles = triton.cdiv(n, bn)
        self.max_bm = _bm(max_m)
        self.part = torch.empty(s * self.max_bm * n, dtype=torch.float32, device=device)
        self.cnt = torch.zeros(self.tiles, dtype=torch.int32, device=device)

    def __call__(self, x, w, scale=None, epi=0, rank=0, hc=1, out=None):
        m = x.shape[0]
        assert m <= MAX_M and x.stride(1) == 1
        if out is None:
            out = torch.empty((m, self.n), dtype=torch.bfloat16, device=x.device)
        bm = _bm(m)
        _splitk_kernel[(self.tiles, self.s)](
            x, w, scale if scale is not None else w, out, self.part, self.cnt,
            m, x.stride(0), out.stride(0),
            N=self.n, K=self.k, S=self.s, BM=bm, BN=self.bn, BK=self.bk,
            HAS_SCALE=scale is not None, EPI=epi, RANK=rank, HC=hc,
            num_warps=4,
        )
        return out


# ---------------------------------------------------------------------------
# HC up + sigmoid + 4-stream mean with FP8 weights.
# out[m, h] = 1/HC * sum_s sigmoid(bf16(low[m] . w[s*H+h] * sc[s*H+h])) * xn[m, s*H+h]
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["M"])
def _hc_up_fp8_kernel(
    low_ptr, xn_ptr, w_ptr, s_ptr, out_ptr,
    M, stride_low, stride_xn, stride_o,
    H: tl.constexpr, R: tl.constexpr, HC: tl.constexpr,
    BM: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rh = pid * BH + tl.arange(0, BH)
    rk = tl.arange(0, BK)
    mmask = rm < M
    out = tl.zeros((BM, BH), dtype=tl.float32)
    for st in tl.static_range(HC):
        rows = st * H + rh
        acc = tl.zeros((BM, BH), dtype=tl.float32)
        for kb in tl.static_range(0, R, BK):
            k = kb + rk
            a = tl.load(low_ptr + rm[:, None] * stride_low + k[None, :], mask=mmask[:, None], other=0.0)
            w = tl.load(w_ptr + rows[:, None] * R + k[None, :])
            acc = tl.dot(a.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)), acc)
        sc = tl.load(s_ptr + rows)
        g = tl.sigmoid((acc * sc[None, :]).to(tl.bfloat16).to(tl.float32))
        x = tl.load(xn_ptr + rm[:, None] * stride_xn + rows[None, :], mask=mmask[:, None], other=0.0)
        out = tl.fma(g, x.to(tl.float32), out)
    out = out / HC
    tl.store(out_ptr + rm[:, None] * stride_o + rh[None, :], out.to(tl.bfloat16), mask=mmask[:, None])


def hc_up_fp8(low, xn, w8, sc, hidden, hc=4):
    m, r = low.shape
    assert low.stride(1) == 1 and xn.stride(1) == 1
    out = torch.empty((m, hidden), dtype=torch.bfloat16, device=low.device)
    bh = 16
    _hc_up_fp8_kernel[(hidden // bh,)](
        low, xn, w8, sc, out, m, low.stride(0), xn.stride(0), out.stride(0),
        H=hidden, R=r, HC=hc, BM=_bm(m), BH=bh, BK=64, num_warps=4,
    )
    return out


def quant_rows_fp8(w: torch.Tensor):
    """Per-output-row e4m3 quantization. Returns (fp8 [N, K], fp32 scale [N])."""
    wf = w.float()
    amax = wf.abs().amax(dim=1).clamp(min=1e-12)
    sc = amax / 448.0
    q = (wf / sc[:, None]).clamp(-448.0, 448.0).to(FP8).contiguous()
    sc = sc.contiguous()
    if os.environ.get("D54_EMPTY", "0") == "1":
        # D54: give the load-time temporaries back to the driver. The caching allocator
        # otherwise keeps ~0.5 GB per GPU that raw cudaMalloc users (PCIe IPC) cannot get.
        del wf
        torch.cuda.empty_cache()
    return q, sc


# ---------------------------------------------------------------------------
# Shared expert gate: y = bf16(bf16(sigmoid(bf16(x . wg))) * y), one kernel.
# Each program recomputes the 1-wide dot product for its row (K = 2560).
# ---------------------------------------------------------------------------
@triton.jit
def _shgate_kernel(x_ptr, wg_ptr, y_ptr, out_ptr, stride_x, stride_y, stride_o,
                   K: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
                   launch_pdl: tl.constexpr = False):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BK,), dtype=tl.float32)
    for kb in tl.static_range(0, K, BK):
        k = kb + rk
        x = tl.load(x_ptr + row * stride_x + k, mask=k < K, other=0.0).to(tl.float32)
        w = tl.load(wg_ptr + k, mask=k < K, other=0.0).to(tl.float32)
        acc += x * w
    g = tl.sum(acc, axis=0).to(tl.bfloat16).to(tl.float32)
    s = tl.sigmoid(g).to(tl.bfloat16).to(tl.float32)
    rd = blk * BD + tl.arange(0, BD)
    dm = rd < D
    y = tl.load(y_ptr + row * stride_y + rd, mask=dm, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * stride_o + rd, (s * y).to(tl.bfloat16), mask=dm)


def shared_gate(x, wg, y):
    m, k = x.shape
    d = y.shape[1]
    out = torch.empty_like(y)
    bd = 512
    _shgate_kernel[(m, triton.cdiv(d, bd))](
        x, wg, y, out, x.stride(0), y.stride(0), out.stride(0),
        K=k, BK=512, D=d, BD=bd, num_warps=4, launch_pdl=PDL,
    )
    return out


# ---------------------------------------------------------------------------
# SiluAndMul into a zero-padded buffer for b12x (in_features % 128 != 0).
# Matches vllm act_and_mul: bf16(silu) then bf16(silu * up).
# ---------------------------------------------------------------------------
@triton.jit
def _silu_mul_pad_kernel(x_ptr, o_ptr, stride_x, stride_o,
                         I: tl.constexpr, P: tl.constexpr, BP: tl.constexpr,
                         launch_pdl: tl.constexpr = False):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BP)
    valid = c < I
    g = tl.load(x_ptr + row * stride_x + c, mask=valid, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + row * stride_x + I + c, mask=valid, other=0.0).to(tl.float32)
    a = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
    y = tl.where(valid, a * u, 0.0)
    tl.store(o_ptr + row * stride_o + c, y.to(tl.bfloat16), mask=c < P)


def silu_mul_pad(x, padded: int):
    m, two_i = x.shape
    i = two_i // 2
    buf = torch.empty((m, padded), dtype=torch.bfloat16, device=x.device)
    _silu_mul_pad_kernel[(m,)](x, buf, x.stride(0), buf.stride(0),
                               I=i, P=padded, BP=triton.next_power_of_2(padded), num_warps=2, launch_pdl=PDL)
    view = buf[:, :i]
    view._d7_padded = buf
    return view


# ---------------------------------------------------------------------------
# Integration: HC split-stream up kernel, opaque custom ops, shared buffers.
# HC calls run in order on one stream, so one buffer set serves every layer.
# The router runs on the MoE aux stream, so it gets its own set.
# ---------------------------------------------------------------------------
HCDOWN = os.environ.get("D7_HCDOWN", "0") == "1"
HCUP = os.environ.get("D7_HCUP", "0") == "1"


@triton.jit(do_not_specialize=["M"])
def _hc_up2_kernel(low_ptr, xn_ptr, w_ptr, out_ptr, part_ptr, cnt_ptr, M,
                   stride_low, stride_xn, stride_o,
                   H: tl.constexpr, R: tl.constexpr, HC: tl.constexpr,
                   BM: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, launch_pdl: tl.constexpr = False):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0)
    st = tl.program_id(1)
    rm = tl.arange(0, BM)
    rh = pid * BH + tl.arange(0, BH)
    rk = tl.arange(0, BK)
    mmask = rm < M
    rows = st * H + rh
    acc = tl.zeros((BM, BH), dtype=tl.float32)
    for kb in tl.static_range(0, R, BK):
        k = kb + rk
        a = tl.load(low_ptr + rm[:, None] * stride_low + k[None, :],
                    mask=mmask[:, None] & (k < R)[None, :], other=0.0)
        w = tl.load(w_ptr + rows[:, None] * R + k[None, :], mask=(k < R)[None, :], other=0.0)
        acc = tl.dot(a, tl.trans(w), acc)
    g = tl.sigmoid(acc.to(tl.bfloat16).to(tl.float32))
    x = tl.load(xn_ptr + rm[:, None] * stride_xn + rows[None, :], mask=mmask[:, None],
                other=0.0).to(tl.float32)
    pm = mmask[:, None]
    tl.store(part_ptr + ((st * BM + rm[:, None]) * H + rh[None, :]), g * x, mask=pm)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.debug_barrier()
    old = tl.atomic_add(cnt_ptr + pid, 1, sem="acq_rel")
    if old == HC - 1:
        o = tl.zeros((BM, BH), dtype=tl.float32)
        for s in tl.static_range(HC):
            o += tl.load(part_ptr + ((s * BM + rm[:, None]) * H + rh[None, :]), mask=pm,
                         other=0.0, cache_modifier=".cg")
        o = o / HC
        tl.store(out_ptr + rm[:, None] * stride_o + rh[None, :], o.to(tl.bfloat16), mask=pm)
        tl.atomic_xchg(cnt_ptr + pid, 0)


_BUF: dict = {}


def _buf(name, numel, dtype, zero):
    key = (name, torch.cuda.current_device())
    t = _BUF.get(key)
    if t is None or t.numel() < numel:
        t = (torch.zeros if zero else torch.empty)(numel, dtype=dtype, device="cuda")
        _BUF[key] = t
    return t


def prealloc(hidden=2560, hc=4, n_down=336, router_n=512):
    """Allocate shared buffers before CUDA graph capture."""
    bm = _bm(MAX_M)
    _buf("down_part", 8 * bm * n_down, torch.float32, False)
    _buf("down_cnt", 64, torch.int32, True)
    _buf("up_part", hc * bm * hidden, torch.float32, False)
    _buf("up_cnt", hidden // 16, torch.int32, True)
    _buf("rt_part", 5 * bm * router_n, torch.float32, False)
    _buf("rt_cnt", 64, torch.int32, True)


def _splitk_call(x, w, n, k, bn, s, epi, rank, hc, part, cnt):
    m = x.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    bk = 128 if (k // s) % 128 == 0 else 64
    _splitk_kernel[(triton.cdiv(n, bn), s)](
        x, w, w, out, part, cnt, m, x.stride(0), out.stride(0),
        N=n, K=k, S=s, BM=_bm(m), BN=bn, BK=bk,
        HAS_SCALE=False, EPI=epi, RANK=rank, HC=hc, num_warps=4, launch_pdl=PDL)
    return out


@torch.library.custom_op("d7::hc_down", mutates_args=())
def hc_down_op(x: torch.Tensor, w: torch.Tensor, rank: int, hc: int) -> torch.Tensor:
    n, k = w.shape
    return _splitk_call(x, w, n, k, 16, 8, 1, rank, hc,
                        _buf("down_part", 8 * _bm(MAX_M) * n, torch.float32, False),
                        _buf("down_cnt", 64, torch.int32, True))


@hc_down_op.register_fake
def _(x, w, rank, hc):
    return x.new_empty((x.shape[0], w.shape[0]))


@torch.library.custom_op("d7::hc_up", mutates_args=())
def hc_up_op(low: torch.Tensor, xn: torch.Tensor, w: torch.Tensor, hc: int) -> torch.Tensor:
    m, r = low.shape
    hidden = w.shape[0] // hc
    out = torch.empty((m, hidden), dtype=torch.bfloat16, device=low.device)
    bh = 32 if m <= 16 else 16
    part = _buf("up_part", hc * _bm(MAX_M) * hidden, torch.float32, False)
    cnt = _buf("up_cnt", hidden // 16, torch.int32, True)
    _hc_up2_kernel[(hidden // bh, hc)](
        low, xn, w, out, part, cnt, m, low.stride(0), xn.stride(0), out.stride(0),
        H=hidden, R=r, HC=hc, BM=_bm(m), BH=bh, BK=64, num_warps=4, launch_pdl=PDL)
    return out


@hc_up_op.register_fake
def _(low, xn, w, hc):
    return low.new_empty((low.shape[0], w.shape[0] // hc))


def router_gemv(x, w):
    n, k = w.shape
    s = 5 if k % (5 * 64) == 0 else 4
    return _splitk_call(x, w, n, k, 16, s, 0, 0, 1,
                        _buf("rt_part", 5 * _bm(MAX_M) * n, torch.float32, False),
                        _buf("rt_cnt", 64, torch.int32, True))


@torch.library.custom_op("d7::router", mutates_args=())
def router_op(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return router_gemv(x, w)


@router_op.register_fake
def _(x, w):
    return x.new_empty((x.shape[0], w.shape[0]))


# ---------------------------------------------------------------------------
# D7_SMALLLIN: small MXFP8 linears (weight <= D7_SMALLLIN_MAXW elements) keep an
# exact bf16 dequantized copy and run decode through the split-K GEMV with
# bf16 activations (no activation quant kernel, no K padding).
# ---------------------------------------------------------------------------
SMALLLIN = os.environ.get("D7_SMALLLIN", "0") == "1"
SMALLLIN_MAXW = int(os.environ.get("D7_SMALLLIN_MAXW", str(2560 * 400)))
_SL_SEEN = set()


def mxfp8_dequant_bf16(weight, weight_scale, in_features):
    n = weight.shape[0]
    sk = in_features // 32
    sc = weight_scale[:n, :sk]
    if sc.dtype == torch.uint8:
        sc = torch.exp2(sc.to(torch.float32) - 127.0)
    else:
        sc = sc.to(torch.float32)
    w = weight[:n, :in_features].to(torch.float32) * sc.repeat_interleave(32, dim=1)
    return w.to(torch.bfloat16).contiguous()


def _sl_cfg(n, k):
    tiles = triton.cdiv(n, 16)
    best = None
    for s in (1, 2, 4, 5, 8, 10, 16, 20, 32, 40, 64, 80):
        if k % s:
            continue
        ks = k // s
        if ks % 32:
            continue
        ctas = tiles * s
        score = abs(ctas - 160)
        if best is None or score < best[0]:
            best = (score, s)
    return best[1]


def small_gemv(x, w):
    m, k = x.shape
    n = w.shape[0]
    s = _sl_cfg(n, k)
    ks = k // s
    bk = 128 if ks % 128 == 0 else (64 if ks % 64 == 0 else 32)
    sid = torch.cuda.current_stream().cuda_stream
    part = _buf(("sl_part", sid), max(s * _bm(MAX_M) * n, 1 << 18), torch.float32, False)
    cnt = _buf(("sl_cnt", sid), 1024, torch.int32, True)
    if (n, k) not in _SL_SEEN:
        _SL_SEEN.add((n, k))
        print(f"[d7] small_gemv N={n} K={k} S={s} BK={bk}", flush=True)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _splitk_kernel[(triton.cdiv(n, 16), s)](
        x, w, w, out, part, cnt, m, x.stride(0), out.stride(0),
        N=n, K=k, S=s, BM=_bm(m), BN=16, BK=bk,
        HAS_SCALE=False, EPI=0, RANK=0, HC=1, num_warps=4, launch_pdl=PDL)
    return out


# ---------------------------------------------------------------------------
# D7_SMALLLIN: small MXFP8 linears (weight <= D7_SMALLLIN_MAXW elements) keep an
# exact bf16 dequantized copy and run decode through the split-K GEMV with
# bf16 activations (no activation quant kernel, no K padding).
# ---------------------------------------------------------------------------
SMALLLIN = os.environ.get("D7_SMALLLIN", "0") == "1"
SMALLLIN_MAXW = int(os.environ.get("D7_SMALLLIN_MAXW", str(2560 * 400)))
_SL_SEEN = set()


def mxfp8_dequant_bf16(weight, weight_scale, in_features):
    n = weight.shape[0]
    sk = in_features // 32
    sc = weight_scale[:n, :sk]
    if sc.dtype == torch.uint8:
        sc = torch.exp2(sc.to(torch.float32) - 127.0)
    else:
        sc = sc.to(torch.float32)
    w = weight[:n, :in_features].to(torch.float32) * sc.repeat_interleave(32, dim=1)
    return w.to(torch.bfloat16).contiguous()


def _sl_cfg(n, k):
    tiles = triton.cdiv(n, 16)
    best = None
    for s in (1, 2, 4, 5, 8, 10, 16, 20, 32, 40, 64, 80):
        if k % s:
            continue
        ks = k // s
        if ks % 32:
            continue
        ctas = tiles * s
        score = abs(ctas - 160)
        if best is None or score < best[0]:
            best = (score, s)
    return best[1]


def small_gemv(x, w):
    m, k = x.shape
    n = w.shape[0]
    s = _sl_cfg(n, k)
    ks = k // s
    bk = 128 if ks % 128 == 0 else (64 if ks % 64 == 0 else 32)
    sid = torch.cuda.current_stream().cuda_stream
    part = _buf(("sl_part", sid), max(s * _bm(MAX_M) * n, 1 << 18), torch.float32, False)
    cnt = _buf(("sl_cnt", sid), 1024, torch.int32, True)
    if (n, k) not in _SL_SEEN:
        _SL_SEEN.add((n, k))
        print(f"[d7] small_gemv N={n} K={k} S={s} BK={bk}", flush=True)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _splitk_kernel[(triton.cdiv(n, 16), s)](
        x, w, w, out, part, cnt, m, x.stride(0), out.stride(0),
        N=n, K=k, S=s, BM=_bm(m), BN=16, BK=bk,
        HAS_SCALE=False, EPI=0, RANK=0, HC=1, num_warps=4, launch_pdl=PDL)
    return out


# ---------------------------------------------------------------------------
# D7_HC8: HC down/up with FP8 (per-row scale) weights for 1 <= M <= D7_HC8_MAXM.
# Weight tiles are loaded before gdc_wait so they overlap the previous kernel.
# ---------------------------------------------------------------------------
from d7pre import _sk_pre, _up_pre, _sk_pre_bk  # noqa: E402

HC8 = os.environ.get("D7_HC8", "0") == "1"
HC8_MAXM = int(os.environ.get("D7_HC8_MAXM", "16"))
HC8_PDL = os.environ.get("D7_HC8_PDL", "1") == "1"
# D7_HC8PRE: keep only the FP8 HC weights. The bf16 weight of every HC layer is a view of one
# shared scratch buffer per shape, refilled from FP8 (fp32 scale) before each non-FP8 use.
HC8PRE = HC8 and os.environ.get("D7_HC8PRE", "0") == "1"


def hc8pre_scratch(name, w):
    t = _buf(name + str(tuple(w.shape)), w.numel(), w.dtype, False)
    return t[: w.numel()].view(w.shape)


@triton.jit
def _deq_rows_kernel(q_ptr, sc_ptr, o_ptr, K, BK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BK + tl.arange(0, BK)
    m = col < K
    s = tl.load(sc_ptr + row)
    v = tl.load(q_ptr + row * K + col, mask=m).to(tl.float32) * s
    tl.store(o_ptr + row * K + col, v.to(tl.bfloat16), mask=m)


def deq_rows_fp8(q, sc, out):
    n, k = q.shape
    bk = 2048
    _deq_rows_kernel[(n, triton.cdiv(k, bk))](q, sc, out, k, BK=bk, num_warps=4)


def prealloc_hc8(hidden=2560, hc=4, n_down=336):
    bm = _bm(HC8_MAXM)
    _buf("d8_part", 20 * bm * n_down, torch.float32, False)
    _buf("d8_cnt", 64, torch.int32, True)
    _buf("u8_part", hc * bm * hidden, torch.float32, False)
    _buf("u8_cnt", hidden // 16, torch.int32, True)


# D75 (12-23): HC down (_sk_pre) and up (_up_pre_q) use 8 warps above D75_M rows. L2-cold sweep
# (our kernel sweep): M=32 down 7.35 -> 6.18 us, up 6.07 -> 5.62 us, bit-identical output;
# at M=4 8 warps is slower, so small batches keep 4.
D75 = os.environ.get("D75_NW8", "0") == "1"
D75_M = int(os.environ.get("D75_M", "16"))

# D76 (12-23): at M <= D75_M (16) use the K-loop HC kernels from the L2-cold sweep
# (hcsweep, section G): down _sk_pre_bk BK=256 (3.91 -> 3.78 us at M=4), up _up_pre_q_bk
# BK=128, BH=32, G=1 (4.45 -> 3.94 us at M=4), both num_warps=4, num_stages=3, PDL on,
# bit-identical outputs. Larger M and M > D75_M keep the existing kernels. Default off.
D76 = os.environ.get("D76_SMALLBK", "0") == "1"


def _d75_nw(m: int) -> int:
    return 8 if D75 and m > D75_M else 4


@torch.library.custom_op("d7::hc_down8", mutates_args=())
def hc_down8_op(x: torch.Tensor, w8: torch.Tensor, sc: torch.Tensor, rank: int, hc: int) -> torch.Tensor:
    m = x.shape[0]
    n, k = w8.shape
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    bn, s = 32, 20
    part = _buf("d8_part", 20 * _bm(HC8_MAXM) * n, torch.float32, False)
    cnt = _buf("d8_cnt", 64, torch.int32, True)
    if D76 and m <= D75_M:
        _sk_pre_bk[(triton.cdiv(n, bn), s)](
            x, w8, sc, out, part, cnt,
            m, x.stride(0), out.stride(0),
            N=n, K=k, S=s, BM=_bm(m), BN=bn, BK=256, HAS_SCALE=True, EPI=1, RANK=rank, HC=hc,
            num_warps=4, num_stages=3, launch_pdl=HC8_PDL)
    else:
        _sk_pre[(triton.cdiv(n, bn), s)](
            x, w8, sc, out, part, cnt,
            m, x.stride(0), out.stride(0),
            N=n, K=k, S=s, BM=_bm(m), BN=bn, HAS_SCALE=True, EPI=1, RANK=rank, HC=hc,
            num_warps=_d75_nw(m), launch_pdl=HC8_PDL)
    return out


@hc_down8_op.register_fake
def _(x, w8, sc, rank, hc):
    return x.new_empty((x.shape[0], w8.shape[0]))


@torch.library.custom_op("d7::hc_up8", mutates_args=())
def hc_up8_op(low: torch.Tensor, xn: torch.Tensor, w8: torch.Tensor, sc: torch.Tensor, hc: int) -> torch.Tensor:
    m, r = low.shape
    hidden = w8.shape[0] // hc
    out = torch.empty((m, hidden), dtype=torch.bfloat16, device=low.device)
    bh = 32
    _up_pre[(hidden // bh, hc)](
        low, xn, w8, sc, out,
        _buf("u8_part", hc * _bm(HC8_MAXM) * hidden, torch.float32, False),
        _buf("u8_cnt", hidden // 16, torch.int32, True),
        m, low.stride(0), xn.stride(0), out.stride(0),
        H=hidden, R=r, RP=triton.next_power_of_2(r), HC=hc, BM=_bm(m), BH=bh,
        HAS_SCALE=True, num_warps=4, launch_pdl=HC8_PDL)
    return out


@hc_up8_op.register_fake
def _(low, xn, w8, sc, hc):
    return low.new_empty((low.shape[0], w8.shape[0] // hc))



# ---------------------------------------------------------------------------
# D20_UPQ: the FP8 HC up kernel also emits its BF16 output as MXFP8 (values + MMA scales).
# pq_set keeps (out, values, scales) and a reference to `out`, so no other tensor can take its
# address before the next pq_set. A b12x MXFP8 linear whose BF16 input is that `out` runs on the
# prequantized pair (b12x FixedBlockscaledQuery, source_scale_form "mma") instead of quantizing.
# ---------------------------------------------------------------------------
from d7pre import _up_pre_q, _up_pre_q_bk  # noqa: E402

UPQ = HC8 and os.environ.get("D20_UPQ", "0") == "1"
UPQ_M = frozenset(
    int(t) for t in os.environ.get("D20_UPQ_M", "1,2,3,4,5,6,8,12,16,24,32").split(",") if t
)
_PQ: list = [None]


@torch.library.custom_op("d7::hc_up8q", mutates_args=())
def hc_up8q_op(
    low: torch.Tensor, xn: torch.Tensor, w8: torch.Tensor, sc: torch.Tensor, hc: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, r = low.shape
    hidden = w8.shape[0] // hc
    out = torch.empty((m, hidden), dtype=torch.bfloat16, device=low.device)
    vals = torch.empty((m, hidden), dtype=torch.float8_e4m3fn, device=low.device)
    kt = hidden // 128
    q = torch.empty((((m + 127) // 128) * kt * 512,), dtype=torch.uint8, device=low.device)
    part = _buf("u8_part", hc * _bm(HC8_MAXM) * hidden, torch.float32, False)
    cnt = _buf("u8_cnt", hidden // 16, torch.int32, True)
    if D76 and m <= D75_M:
        _up_pre_q_bk[(hidden // 32, hc)](
            low, xn, w8, sc, out, part, cnt, vals, q,
            m, low.stride(0), xn.stride(0), out.stride(0),
            H=hidden, R=r, RP=triton.next_power_of_2(r), HC=hc, BM=_bm(m),
            BH=32, BK=128, G=1, KT=kt,
            num_warps=4, num_stages=3, launch_pdl=HC8_PDL)
    else:
        _up_pre_q[(hidden // 32, hc)](
            low, xn, w8, sc, out, part, cnt, vals, q,
            m, low.stride(0), xn.stride(0), out.stride(0),
            H=hidden, R=r, RP=triton.next_power_of_2(r), HC=hc, BM=_bm(m), KT=kt,
            num_warps=_d75_nw(m), launch_pdl=HC8_PDL)
    return out, vals, q


@hc_up8q_op.register_fake
def _(low, xn, w8, sc, hc):
    m = low.shape[0]
    hidden = w8.shape[0] // hc
    kt = hidden // 128
    return (low.new_empty((m, hidden)),
            low.new_empty((m, hidden), dtype=torch.float8_e4m3fn),
            low.new_empty((((m + 127) // 128) * kt * 512,), dtype=torch.uint8))


def pq_set(out, vals, q):
    m, k = out.shape
    mt, kt = (m + 127) // 128, k // 128
    sc6 = torch.as_strided(q, (32, 4, mt, 4, kt, 1), (16, 4, kt * 512, 1, 512, 1))
    _PQ[0] = (out, vals, sc6)


def pq_get(x):
    """(values, scales) if `x` is the BF16 output registered by the last pq_set, else None."""
    e = _PQ[0]
    if e is None:
        return None
    out = e[0]
    if (
        x.data_ptr() == out.data_ptr()
        and x.dtype == out.dtype
        and x.numel() == out.numel()
        and x.shape[-1] == out.shape[-1]
        and x.is_contiguous()
    ):
        return e[1], e[2]
    return None


_UPQ_PLANS: dict = {}


def upq_plans(packed):
    """Fixed prequantized b12x plans {m: plan} for a packed MXFP8 weight, or None."""
    k, kp, n = int(packed.in_features), int(packed.padded_in_features), int(packed.out_features)
    if k != kp or k % 128:
        return None
    from vllm.utils.b12x import get_b12x_blockscaled

    bs = get_b12x_blockscaled()
    out = {}
    for m in sorted(UPQ_M):
        key = (n, k, m)
        if key not in _UPQ_PLANS:
            _UPQ_PLANS[key] = bs.plan(bs.FixedBlockscaledQuery(
                recipe="mxfp8", call_kind="packed", max_rows=m, in_features=k,
                padded_in_features=kp, out_features=n, input_dtype="float8_e4m3fn",
                output_dtype="bfloat16", expected_m=m, source_scale_form="mma"))
        out[m] = _UPQ_PLANS[key]
    return out

# ---------------------------------------------------------------------------
# D26: MXFP8-weight GEMV for small-M linears. bf16 activations (no activation quantization),
# e4m3 weights x 2^(E8M0 - 127) per 32-wide K group, dequantized to bf16 in the kernel, tl.dot
# with fp32 accumulation, one program per BN output columns over the whole K.
D26 = os.environ.get("D26_GEMV", "0") == "1"
D26_MAX_M = int(os.environ.get("D26_MAX_M", "32"))
D26_SHAPES = frozenset(
    tuple(int(v) for v in s.split("x"))
    for s in os.environ.get("D26_SHAPES", "2560x1536").split(",")
    if s
)


@triton.jit
def _mxgemv_kernel(x_ptr, w_ptr, s_ptr, y_ptr, M, N, stride_x, stride_w, stride_s, stride_y,
                   K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    n = pid * BN + tl.arange(0, BN)
    nm = n < N
    rm = tl.arange(0, BM)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + tl.arange(0, BK)
        w = tl.load(w_ptr + n[:, None] * stride_w + kk[None, :], mask=nm[:, None], other=0.0)
        g = k0 // 32 + tl.arange(0, BK // 32)
        s = tl.load(s_ptr + n[:, None] * stride_s + g[None, :], mask=nm[:, None], other=127)
        sf = (s.to(tl.int32) << 23).to(tl.float32, bitcast=True)  # 2^(s - 127); s=0 gives 0
        wf = tl.reshape(tl.reshape(w.to(tl.float32), (BN, BK // 32, 32)) * sf[:, :, None], (BN, BK))
        x = tl.load(x_ptr + rm[:, None] * stride_x + kk[None, :], mask=rm[:, None] < M, other=0.0)
        acc = tl.dot(x, tl.trans(wf.to(tl.bfloat16)), acc)
    tl.store(y_ptr + rm[:, None] * stride_y + n[None, :], acc.to(tl.bfloat16),
             mask=(rm[:, None] < M) & nm[None, :])


def _d26_cfg(m, k):
    """(BM, BN, BK, warps, stages), measured for N=2560, K=1536 on RTX 5090 (t28.py)."""
    if m <= 12:
        cfg = (16, 32, 256, 4, 3)
    elif m <= 16:
        # D58: BK=256 measured 5.00 vs 5.61 us with L2-cold weights (t58.py, 48 copies)
        cfg = (16, 32, 256, 4, 3) if os.environ.get("D58_BK", "0") == "1" else (16, 32, 128, 4, 3)
    elif m <= 24:
        cfg = (32, 16, 256, 4, 4)
    else:
        cfg = (32, 16, 128, 4, 3)
    bk = cfg[2]
    while k % bk:
        bk //= 2
    return cfg[0], cfg[1], bk, cfg[3], cfg[4]


@torch.library.custom_op("d7::mxgemv", mutates_args=())
def mxgemv_op(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    n = s.shape[0]
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    bm, bn, bk, nw, ns = _d26_cfg(m, k)
    assert k % bk == 0 and bk >= 32 and m <= bm
    assert w.dtype == torch.float8_e4m3fn and w.shape[0] >= n and w.shape[1] >= k
    assert s.dtype == torch.uint8 and s.shape[1] * 32 == k and s.is_contiguous()
    _mxgemv_kernel[(triton.cdiv(n, bn),)](
        x, w, s, y, m, n, x.stride(0), w.stride(0), s.stride(0), y.stride(0),
        K=k, BM=bm, BN=bn, BK=bk, num_warps=nw, num_stages=ns)
    return y


@mxgemv_op.register_fake
def _(x, w, s):
    return x.new_empty((x.shape[0], s.shape[0]))


# ---------------------------------------------------------------------------
# D35: tensor-parallel PLE kv_proj for decode (slice of the replicated weight + all-gather).
D35 = os.environ.get("D35_PLETP", "0") == "1"
D35_MAX_M = int(os.environ.get("D35_MAX_M", "32"))


@torch.library.custom_op("d7::ple_kv", mutates_args=())
def ple_kv_op(x: torch.Tensor, w: torch.Tensor, rank: int, tp: int) -> torch.Tensor:
    m = x.shape[0]
    if not (1 <= m <= D35_MAX_M):
        return torch.nn.functional.linear(x, w)
    from vllm.distributed import tensor_model_parallel_all_gather

    n = w.shape[0] // tp
    y = torch.nn.functional.linear(x, w[rank * n:(rank + 1) * n])
    return tensor_model_parallel_all_gather(y.contiguous(), dim=-1)


@ple_kv_op.register_fake
def _(x, w, rank, tp):
    return x.new_empty((x.shape[0], w.shape[0]))


# ---------------------------------------------------------------------------
# D73: FlashInfer CuTe-DSL warp split-K bf16 GEMM for the MTP draft layer's
# unquantized bf16 self_attn qkv_proj / o_proj (see d73.py / d73k/).
#   D73_LIN=1                      enable
#   D73_PATTERNS=regex,regex       layer prefixes (re.search). Default: MTP
#                                  draft self_attn qkv/o_proj (target's are
#                                  MXFP8 and never match)
#   D73_MAX_M=32                   covered decode row counts (1..32)
# Mirrors D33: after weight loading, each matching UnquantizedLinearMethod
# layer's own method object is switched to a subclass that calls
# d73::bf16_lin (F.linear fallback for larger M / uncovered shapes).
D73 = os.environ.get("D73_LIN", "0") == "1"
D73_PATTERNS = [
    p for p in os.environ.get("D73_PATTERNS", r"self_attn\.(qkv|o)_proj$").split(",") if p
]
_D73_DONE: list = []
_D73_CLS: list = [None]


def _d73_cls():
    """Subclass of UnquantizedLinearMethod: isinstance checks elsewhere keep working."""
    if _D73_CLS[0] is None:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod

        class D73LinearMethod(UnquantizedLinearMethod):
            def apply(self, layer, x, bias=None):
                if bias is not None or x.dtype != torch.bfloat16:
                    return super().apply(layer, x, bias)
                x2 = x.reshape(-1, x.shape[-1])
                y = torch.ops.d73.bf16_lin(x2, layer.weight)
                return y.view(*x.shape[:-1], y.shape[-1])

        _D73_CLS[0] = D73LinearMethod
    return _D73_CLS[0]


def d73_attach(module, name):
    import re

    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

    if not isinstance(module, LinearBase):
        return
    qm = getattr(module, "quant_method", None)
    prefix = getattr(module, "prefix", "") or name
    if not any(re.search(p, prefix) for p in D73_PATTERNS) or prefix.endswith(".gate"):
        return
    w = getattr(module, "weight", None)
    if w is None or w.dtype != torch.bfloat16 or w.dim() != 2:
        return
    n, k = map(int, w.shape)

    import d73 as _d73

    if not _d73.covered(n, k):
        return
    cls = _d73_cls()
    if type(qm) is cls:
        return
    if type(qm) is not UnquantizedLinearMethod:
        # A subclass (e.g. a low-latency GEMM method) owns this layer; keep it, but say so.
        print(f"D73 skipped {prefix}: quant_method is {type(qm).__name__}", flush=True)
        return
    if torch.cuda.get_device_capability(w.device) != (12, 0):
        return
    if w.stride() != (k, 1) or w.data_ptr() % 32:
        print(f"D73 skipped {prefix}: unsupported weight layout stride={w.stride()}", flush=True)
        return
    # Compile every covered decode row count now (eager, at load), never
    # during CUDA graph capture. On failure keep the parent's cuBLAS path.
    try:
        with torch.no_grad():
            for m in range(1, _d73._MAX_M + 1):
                torch.ops.d73.bf16_lin(
                    torch.zeros((m, k), dtype=torch.bfloat16, device=w.device), w.data)
        torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001 -- serving must still start without D73
        print(
            f"D73 warmup failed for {prefix} ({n}x{k}): {type(exc).__name__}: {exc}; "
            "keeping cuBLAS",
            flush=True,
        )
        return
    qm.__class__ = cls  # this layer's own method object (one per layer)
    _D73_DONE.append((prefix, n, k))
