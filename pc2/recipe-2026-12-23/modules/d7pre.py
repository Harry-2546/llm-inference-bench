# Weight-preloading (PDL) variants: each CTA loads its whole weight tile before gdc_wait.
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["M"])
def _sk_pre(x_ptr, w_ptr, s_ptr, out_ptr, part_ptr, cnt_ptr, M, stride_x, stride_o,
            N: tl.constexpr, K: tl.constexpr, S: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
            HAS_SCALE: tl.constexpr, EPI: tl.constexpr, RANK: tl.constexpr, HC: tl.constexpr,
            launch_pdl: tl.constexpr = False):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    KS: tl.constexpr = K // S
    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    k = pid_s * KS + tl.arange(0, KS)
    nmask = rn < N
    w = tl.load(w_ptr + rn[:, None] * K + k[None, :], mask=nmask[:, None], other=0.0)
    if HAS_SCALE:
        sc = tl.load(s_ptr + rn, mask=nmask, other=0.0)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    mmask = rm < M
    x = tl.load(x_ptr + rm[:, None] * stride_x + k[None, :], mask=mmask[:, None], other=0.0)
    acc = tl.dot(x.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)))
    if HAS_SCALE:
        acc = acc * sc[None, :]
    pmask = mmask[:, None] & nmask[None, :]
    tl.store(part_ptr + (pid_s * BM + rm[:, None]) * N + rn[None, :], acc, mask=pmask)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.debug_barrier()
    old = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel")
    if old == S - 1:
        tot = tl.zeros((BM, BN), dtype=tl.float32)
        for s in tl.static_range(S):
            tot += tl.load(part_ptr + (s * BM + rm[:, None]) * N + rn[None, :], mask=pmask,
                           other=0.0, cache_modifier=".cg")
        y = tot.to(tl.bfloat16).to(tl.float32)
        if EPI == 1:
            z = y / HC
            y = tl.where((rn < RANK)[None, :], z * tl.sigmoid(z), y)
        tl.store(out_ptr + rm[:, None] * stride_o + rn[None, :], y.to(tl.bfloat16), mask=pmask)
        tl.atomic_xchg(cnt_ptr + pid_n, 0)


@triton.jit(do_not_specialize=["M"])
def _up_pre(low_ptr, xn_ptr, w_ptr, s_ptr, out_ptr, part_ptr, cnt_ptr, M, stride_low, stride_xn, stride_o,
            H: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, HC: tl.constexpr, BM: tl.constexpr,
            BH: tl.constexpr, HAS_SCALE: tl.constexpr, launch_pdl: tl.constexpr = False):
    pid = tl.program_id(0)
    st = tl.program_id(1)
    rm = tl.arange(0, BM)
    rh = pid * BH + tl.arange(0, BH)
    rk = tl.arange(0, RP)
    kmask = rk < R
    rows = st * H + rh
    w = tl.load(w_ptr + rows[:, None] * R + rk[None, :], mask=kmask[None, :], other=0.0)
    if HAS_SCALE:
        sc = tl.load(s_ptr + rows)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    mmask = rm < M
    a = tl.load(low_ptr + rm[:, None] * stride_low + rk[None, :],
                mask=mmask[:, None] & kmask[None, :], other=0.0)
    acc = tl.dot(a, tl.trans(w.to(tl.bfloat16)))
    if HAS_SCALE:
        acc = acc * sc[None, :]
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
        tl.store(out_ptr + rm[:, None] * stride_o + rh[None, :], (o / HC).to(tl.bfloat16), mask=pm)
        tl.atomic_xchg(cnt_ptr + pid, 0)


@triton.jit(do_not_specialize=["M"])
def _up_pre_q(low_ptr, xn_ptr, w_ptr, s_ptr, out_ptr, part_ptr, cnt_ptr, v_ptr, q_ptr, M,
              stride_low, stride_xn, stride_o,
              H: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, HC: tl.constexpr,
              BM: tl.constexpr, KT: tl.constexpr, launch_pdl: tl.constexpr = False):
    # _up_pre with BH = 32 and FP8 weights, plus D20: the BF16 output is also written as MXFP8
    # (E4M3 values, UE8M0 scale per 32 columns) in the b12x dense-GEMM MMA scale layout. One
    # program owns exactly one 32-column scale group. Numerics follow b12x mxfp8_rows.
    BH: tl.constexpr = 32
    pid = tl.program_id(0)
    st = tl.program_id(1)
    rm = tl.arange(0, BM)
    rh = pid * BH + tl.arange(0, BH)
    rk = tl.arange(0, RP)
    kmask = rk < R
    rows = st * H + rh
    w = tl.load(w_ptr + rows[:, None] * R + rk[None, :], mask=kmask[None, :], other=0.0)
    sc = tl.load(s_ptr + rows)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    mmask = rm < M
    a = tl.load(low_ptr + rm[:, None] * stride_low + rk[None, :],
                mask=mmask[:, None] & kmask[None, :], other=0.0)
    acc = tl.dot(a, tl.trans(w.to(tl.bfloat16)))
    acc = acc * sc[None, :]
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
        ob = (o / HC).to(tl.bfloat16)
        tl.store(out_ptr + rm[:, None] * stride_o + rh[None, :], ob, mask=pm)
        xf = ob.to(tl.float32)
        amax = tl.max(tl.abs(xf), axis=1)
        bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
        bumped = tl.where((bits & 0x7FFFFF) != 0, (bits + 0x800000) & 0x7F800000, bits)
        byte = (bumped >> 23) & 0xFF
        byte = tl.where(amax == 0.0, 127, byte)
        # b12x ue8m0_to_output_scale: 2^(127 - byte), and 0 for byte 0.
        inv = tl.where(byte == 0, 0.0,
                       (tl.maximum(254 - byte, 0) << 23).to(tl.float32, bitcast=True))
        v = (xf * inv[:, None]).to(tl.float8e4nv)
        tl.store(v_ptr + rm[:, None] * H + rh[None, :], v, mask=pm)
        off = (rm % 32) * 16 + ((rm // 32) % 4) * 4 + (rm // 128) * (KT * 512) \
            + (pid % 4) + (pid // 4) * 512
        tl.store(q_ptr + off, byte.to(tl.uint8), mask=mmask)
        tl.atomic_xchg(cnt_ptr + pid, 0)


def bm(m):
    return max(16, triton.next_power_of_2(m))


def down_pre(x, w, sc, rank, hc, part, cnt, S=20, BN=16, pdl=True, nw=4):
    m = x.shape[0]
    n, k = w.shape
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _sk_pre[(triton.cdiv(n, BN), S)](
        x, w, sc if sc is not None else w, out, part, cnt, m, x.stride(0), out.stride(0),
        N=n, K=k, S=S, BM=bm(m), BN=BN, HAS_SCALE=sc is not None, EPI=1, RANK=rank, HC=hc,
        num_warps=nw, launch_pdl=pdl)
    return out


def up_pre(low, xn, w, sc, part, cnt, hc=4, BH=16, pdl=True, nw=4):
    m, r = low.shape
    hidden = w.shape[0] // hc
    out = torch.empty((m, hidden), dtype=torch.bfloat16, device=low.device)
    _up_pre[(hidden // BH, hc)](
        low, xn, w, sc if sc is not None else w, out, part, cnt, m, low.stride(0), xn.stride(0),
        out.stride(0), H=hidden, R=r, RP=triton.next_power_of_2(r), HC=hc, BM=bm(m), BH=BH,
        HAS_SCALE=sc is not None, num_warps=nw, launch_pdl=pdl)
    return out


# ---------------------------------------------------------------------------
# D76: K-loop variants of _sk_pre / _up_pre_q from the L2-cold sweep
# (our kernel sweep). Same numerics/dot order as the
# production kernels; used for small M (D76_SMALLBK=1, M <= D75_M) with
# _sk_pre_bk BK=256 (down) and _up_pre_q_bk BK=128, G=1 (up).
#
# PDL: all weight chunks that fit are loaded before gdc_wait (the sweep copies
# loaded only the first chunk). Two preloaded chunks cover the D76 down config
# (KS=512, BK=256); up to three cover the D76 up config (R=320, BK=128). Other
# split counts keep the sweep behaviour (first chunk preloaded, rest looped).
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["M"])
def _sk_pre_bk(x_ptr, w_ptr, s_ptr, out_ptr, part_ptr, cnt_ptr, M, stride_x, stride_o,
               N: tl.constexpr, K: tl.constexpr, S: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
               BK: tl.constexpr, HAS_SCALE: tl.constexpr, EPI: tl.constexpr, RANK: tl.constexpr,
               HC: tl.constexpr, launch_pdl: tl.constexpr = False):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    KS: tl.constexpr = K // S
    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    nmask = rn < N
    mmask = rm < M
    pmask = mmask[:, None] & nmask[None, :]

    if BK == KS:
        k = pid_s * KS + tl.arange(0, KS)
        w = tl.load(w_ptr + rn[:, None] * K + k[None, :], mask=nmask[:, None], other=0.0)
        if HAS_SCALE:
            sc = tl.load(s_ptr + rn, mask=nmask, other=0.0)
        if launch_pdl:
            tl.extra.cuda.gdc_wait()
        x = tl.load(x_ptr + rm[:, None] * stride_x + k[None, :], mask=mmask[:, None], other=0.0)
        acc = tl.dot(x.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)))
        if HAS_SCALE:
            acc = acc * sc[None, :]
    else:
        rk = tl.arange(0, BK)
        kbase = pid_s * KS
        k0 = kbase + rk
        w0 = tl.load(w_ptr + rn[:, None] * K + k0[None, :], mask=nmask[:, None], other=0.0)
        if KS == 2 * BK:
            k1 = kbase + BK + rk
            w1 = tl.load(w_ptr + rn[:, None] * K + k1[None, :], mask=nmask[:, None], other=0.0)
        if HAS_SCALE:
            sc = tl.load(s_ptr + rn, mask=nmask, other=0.0)
        if launch_pdl:
            tl.extra.cuda.gdc_wait()
        x0 = tl.load(x_ptr + rm[:, None] * stride_x + k0[None, :], mask=mmask[:, None], other=0.0)
        acc = tl.dot(x0.to(tl.bfloat16), tl.trans(w0.to(tl.bfloat16)))
        if KS == 2 * BK:
            x1 = tl.load(x_ptr + rm[:, None] * stride_x + k1[None, :], mask=mmask[:, None], other=0.0)
            acc = tl.dot(x1.to(tl.bfloat16), tl.trans(w1.to(tl.bfloat16)), acc)
        else:
            for kb in tl.static_range(BK, KS, BK):
                k = kbase + kb + rk
                w = tl.load(w_ptr + rn[:, None] * K + k[None, :], mask=nmask[:, None], other=0.0)
                x = tl.load(x_ptr + rm[:, None] * stride_x + k[None, :], mask=mmask[:, None], other=0.0)
                acc = tl.dot(x.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)), acc)
        if HAS_SCALE:
            acc = acc * sc[None, :]

    tl.store(part_ptr + (pid_s * BM + rm[:, None]) * N + rn[None, :], acc, mask=pmask)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.debug_barrier()
    old = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel")
    if old == S - 1:
        tot = tl.zeros((BM, BN), dtype=tl.float32)
        for s in tl.static_range(S):
            tot += tl.load(
                part_ptr + (s * BM + rm[:, None]) * N + rn[None, :],
                mask=pmask, other=0.0, cache_modifier=".cg",
            )
        y = tot.to(tl.bfloat16).to(tl.float32)
        if EPI == 1:
            z = y / HC
            y = tl.where((rn < RANK)[None, :], z * tl.sigmoid(z), y)
        tl.store(out_ptr + rm[:, None] * stride_o + rn[None, :], y.to(tl.bfloat16), mask=pmask)
        tl.atomic_xchg(cnt_ptr + pid_n, 0)


@triton.jit(do_not_specialize=["M"])
def _up_pre_q_bk(
    low_ptr, xn_ptr, w_ptr, s_ptr, out_ptr, part_ptr, cnt_ptr, v_ptr, q_ptr, M,
    stride_low, stride_xn, stride_o,
    H: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, HC: tl.constexpr,
    BM: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, G: tl.constexpr,
    KT: tl.constexpr, launch_pdl: tl.constexpr = False,
):
    NG: tl.constexpr = BH // 32
    KEND: tl.constexpr = ((R + BK - 1) // BK) * BK
    KCH: tl.constexpr = (R + BK - 1) // BK
    pid_h = tl.program_id(0)
    pid_g = tl.program_id(1)
    rm = tl.arange(0, BM)
    rh = pid_h * BH + tl.arange(0, BH)
    mmask = rm < M

    if G == 1:
        rows = pid_g * H + rh
        if BK == RP:
            rk = tl.arange(0, RP)
            kmask = rk < R
            w = tl.load(w_ptr + rows[:, None] * R + rk[None, :], mask=kmask[None, :], other=0.0)
            sc = tl.load(s_ptr + rows)
            if launch_pdl:
                tl.extra.cuda.gdc_wait()
            a = tl.load(
                low_ptr + rm[:, None] * stride_low + rk[None, :],
                mask=mmask[:, None] & kmask[None, :], other=0.0,
            )
            acc = tl.dot(a, tl.trans(w.to(tl.bfloat16)))
            acc = acc * sc[None, :]
        else:
            rk = tl.arange(0, BK)
            kmask0 = rk < R
            w0 = tl.load(w_ptr + rows[:, None] * R + rk[None, :], mask=kmask0[None, :], other=0.0)
            if KCH == 2:
                k1 = BK + rk
                km1 = k1 < R
                w1 = tl.load(w_ptr + rows[:, None] * R + k1[None, :], mask=km1[None, :], other=0.0)
            elif KCH == 3:
                k1 = BK + rk
                km1 = k1 < R
                w1 = tl.load(w_ptr + rows[:, None] * R + k1[None, :], mask=km1[None, :], other=0.0)
                k2 = 2 * BK + rk
                km2 = k2 < R
                w2 = tl.load(w_ptr + rows[:, None] * R + k2[None, :], mask=km2[None, :], other=0.0)
            sc = tl.load(s_ptr + rows)
            if launch_pdl:
                tl.extra.cuda.gdc_wait()
            a0 = tl.load(
                low_ptr + rm[:, None] * stride_low + rk[None, :],
                mask=mmask[:, None] & kmask0[None, :], other=0.0,
            )
            acc = tl.dot(a0, tl.trans(w0.to(tl.bfloat16)))
            if KCH == 2:
                a1 = tl.load(
                    low_ptr + rm[:, None] * stride_low + k1[None, :],
                    mask=mmask[:, None] & km1[None, :], other=0.0,
                )
                acc = tl.dot(a1, tl.trans(w1.to(tl.bfloat16)), acc)
            elif KCH == 3:
                a1 = tl.load(
                    low_ptr + rm[:, None] * stride_low + k1[None, :],
                    mask=mmask[:, None] & km1[None, :], other=0.0,
                )
                acc = tl.dot(a1, tl.trans(w1.to(tl.bfloat16)), acc)
                a2 = tl.load(
                    low_ptr + rm[:, None] * stride_low + k2[None, :],
                    mask=mmask[:, None] & km2[None, :], other=0.0,
                )
                acc = tl.dot(a2, tl.trans(w2.to(tl.bfloat16)), acc)
            else:
                for kb in tl.static_range(BK, KEND, BK):
                    k = kb + rk
                    km = k < R
                    w = tl.load(w_ptr + rows[:, None] * R + k[None, :], mask=km[None, :], other=0.0)
                    a = tl.load(
                        low_ptr + rm[:, None] * stride_low + k[None, :],
                        mask=mmask[:, None] & km[None, :], other=0.0,
                    )
                    acc = tl.dot(a, tl.trans(w.to(tl.bfloat16)), acc)
            acc = acc * sc[None, :]

        g = tl.sigmoid(acc.to(tl.bfloat16).to(tl.float32))
        x = tl.load(
            xn_ptr + rm[:, None] * stride_xn + rows[None, :],
            mask=mmask[:, None], other=0.0,
        ).to(tl.float32)
        pm = mmask[:, None]
        tl.store(part_ptr + ((pid_g * BM + rm[:, None]) * H + rh[None, :]), g * x, mask=pm)
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()
        tl.debug_barrier()
        old = tl.atomic_add(cnt_ptr + pid_h, 1, sem="acq_rel")
        if old == HC - 1:
            o = tl.zeros((BM, BH), dtype=tl.float32)
            for s in tl.static_range(HC):
                o += tl.load(
                    part_ptr + ((s * BM + rm[:, None]) * H + rh[None, :]),
                    mask=pm, other=0.0, cache_modifier=".cg",
                )
            o_final = o / HC
            ob = o_final.to(tl.bfloat16)
            tl.store(out_ptr + rm[:, None] * stride_o + rh[None, :], ob, mask=pm)
            xf = ob.to(tl.float32)
            if NG == 1:
                amax = tl.max(tl.abs(xf), axis=1)
                bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
                bumped = tl.where((bits & 0x7FFFFF) != 0, (bits + 0x800000) & 0x7F800000, bits)
                byte = (bumped >> 23) & 0xFF
                byte = tl.where(amax == 0.0, 127, byte)
                inv = tl.where(
                    byte == 0, 0.0,
                    (tl.maximum(254 - byte, 0) << 23).to(tl.float32, bitcast=True),
                )
                v = (xf * inv[:, None]).to(tl.float8e4nv)
                tl.store(v_ptr + rm[:, None] * H + rh[None, :], v, mask=pm)
                off = (rm % 32) * 16 + ((rm // 32) % 4) * 4 + (rm // 128) * (KT * 512) \
                    + (pid_h % 4) + (pid_h // 4) * 512
                tl.store(q_ptr + off, byte.to(tl.uint8), mask=mmask)
            else:
                xf3 = tl.reshape(xf, (BM, NG, 32))
                amax = tl.max(tl.abs(xf3), axis=2)
                bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
                bumped = tl.where((bits & 0x7FFFFF) != 0, (bits + 0x800000) & 0x7F800000, bits)
                byte = (bumped >> 23) & 0xFF
                byte = tl.where(amax == 0.0, 127, byte)
                inv = tl.where(
                    byte == 0, 0.0,
                    (tl.maximum(254 - byte, 0) << 23).to(tl.float32, bitcast=True),
                )
                v = tl.reshape(xf3 * inv[:, :, None], (BM, BH)).to(tl.float8e4nv)
                tl.store(v_ptr + rm[:, None] * H + rh[None, :], v, mask=pm)
                rg = pid_h * NG + tl.arange(0, NG)
                off = (rm[:, None] % 32) * 16 + ((rm[:, None] // 32) % 4) * 4 \
                    + (rm[:, None] // 128) * (KT * 512) \
                    + (rg[None, :] % 4) + (rg[None, :] // 4) * 512
                tl.store(q_ptr + off, byte.to(tl.uint8), mask=mmask[:, None])
            tl.atomic_xchg(cnt_ptr + pid_h, 0)

    elif G == 2:
        st0 = pid_g * 2
        rows0 = st0 * H + rh
        rows1 = (st0 + 1) * H + rh
        rk = tl.arange(0, RP)
        kmask = rk < R
        w0 = tl.load(w_ptr + rows0[:, None] * R + rk[None, :], mask=kmask[None, :], other=0.0)
        sc0 = tl.load(s_ptr + rows0)
        w1 = tl.load(w_ptr + rows1[:, None] * R + rk[None, :], mask=kmask[None, :], other=0.0)
        sc1 = tl.load(s_ptr + rows1)
        if launch_pdl:
            tl.extra.cuda.gdc_wait()
        a = tl.load(
            low_ptr + rm[:, None] * stride_low + rk[None, :],
            mask=mmask[:, None] & kmask[None, :], other=0.0,
        )
        acc0 = tl.dot(a, tl.trans(w0.to(tl.bfloat16))) * sc0[None, :]
        g0 = tl.sigmoid(acc0.to(tl.bfloat16).to(tl.float32))
        x0 = tl.load(
            xn_ptr + rm[:, None] * stride_xn + rows0[None, :],
            mask=mmask[:, None], other=0.0,
        ).to(tl.float32)
        o = g0 * x0
        acc1 = tl.dot(a, tl.trans(w1.to(tl.bfloat16))) * sc1[None, :]
        g1 = tl.sigmoid(acc1.to(tl.bfloat16).to(tl.float32))
        x1 = tl.load(
            xn_ptr + rm[:, None] * stride_xn + rows1[None, :],
            mask=mmask[:, None], other=0.0,
        ).to(tl.float32)
        o += g1 * x1
        pm = mmask[:, None]
        tl.store(part_ptr + ((pid_g * BM + rm[:, None]) * H + rh[None, :]), o, mask=pm)
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()
        tl.debug_barrier()
        old = tl.atomic_add(cnt_ptr + pid_h, 1, sem="acq_rel")
        if old == (HC // G) - 1:
            tot = tl.zeros((BM, BH), dtype=tl.float32)
            for s in tl.static_range(HC // G):
                tot += tl.load(
                    part_ptr + ((s * BM + rm[:, None]) * H + rh[None, :]),
                    mask=pm, other=0.0, cache_modifier=".cg",
                )
            o_final = tot / HC
            ob = o_final.to(tl.bfloat16)
            tl.store(out_ptr + rm[:, None] * stride_o + rh[None, :], ob, mask=pm)
            xf = ob.to(tl.float32)
            if NG == 1:
                amax = tl.max(tl.abs(xf), axis=1)
                bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
                bumped = tl.where((bits & 0x7FFFFF) != 0, (bits + 0x800000) & 0x7F800000, bits)
                byte = (bumped >> 23) & 0xFF
                byte = tl.where(amax == 0.0, 127, byte)
                inv = tl.where(
                    byte == 0, 0.0,
                    (tl.maximum(254 - byte, 0) << 23).to(tl.float32, bitcast=True),
                )
                v = (xf * inv[:, None]).to(tl.float8e4nv)
                tl.store(v_ptr + rm[:, None] * H + rh[None, :], v, mask=pm)
                off = (rm % 32) * 16 + ((rm // 32) % 4) * 4 + (rm // 128) * (KT * 512) \
                    + (pid_h % 4) + (pid_h // 4) * 512
                tl.store(q_ptr + off, byte.to(tl.uint8), mask=mmask)
            else:
                xf3 = tl.reshape(xf, (BM, NG, 32))
                amax = tl.max(tl.abs(xf3), axis=2)
                bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
                bumped = tl.where((bits & 0x7FFFFF) != 0, (bits + 0x800000) & 0x7F800000, bits)
                byte = (bumped >> 23) & 0xFF
                byte = tl.where(amax == 0.0, 127, byte)
                inv = tl.where(
                    byte == 0, 0.0,
                    (tl.maximum(254 - byte, 0) << 23).to(tl.float32, bitcast=True),
                )
                v = tl.reshape(xf3 * inv[:, :, None], (BM, BH)).to(tl.float8e4nv)
                tl.store(v_ptr + rm[:, None] * H + rh[None, :], v, mask=pm)
                rg = pid_h * NG + tl.arange(0, NG)
                off = (rm[:, None] % 32) * 16 + ((rm[:, None] // 32) % 4) * 4 \
                    + (rm[:, None] // 128) * (KT * 512) \
                    + (rg[None, :] % 4) + (rg[None, :] // 4) * 512
                tl.store(q_ptr + off, byte.to(tl.uint8), mask=mmask[:, None])
            tl.atomic_xchg(cnt_ptr + pid_h, 0)

    else:  # G == 4 (HC == 4, grid dim 1 is 1)
        st0 = pid_g * 4
        rows0 = st0 * H + rh
        rows1 = (st0 + 1) * H + rh
        rows2 = (st0 + 2) * H + rh
        rows3 = (st0 + 3) * H + rh
        rk = tl.arange(0, RP)
        kmask = rk < R
        w0 = tl.load(w_ptr + rows0[:, None] * R + rk[None, :], mask=kmask[None, :], other=0.0)
        sc0 = tl.load(s_ptr + rows0)
        w1 = tl.load(w_ptr + rows1[:, None] * R + rk[None, :], mask=kmask[None, :], other=0.0)
        sc1 = tl.load(s_ptr + rows1)
        w2 = tl.load(w_ptr + rows2[:, None] * R + rk[None, :], mask=kmask[None, :], other=0.0)
        sc2 = tl.load(s_ptr + rows2)
        w3 = tl.load(w_ptr + rows3[:, None] * R + rk[None, :], mask=kmask[None, :], other=0.0)
        sc3 = tl.load(s_ptr + rows3)
        if launch_pdl:
            tl.extra.cuda.gdc_wait()
        a = tl.load(
            low_ptr + rm[:, None] * stride_low + rk[None, :],
            mask=mmask[:, None] & kmask[None, :], other=0.0,
        )
        acc0 = tl.dot(a, tl.trans(w0.to(tl.bfloat16))) * sc0[None, :]
        g0 = tl.sigmoid(acc0.to(tl.bfloat16).to(tl.float32))
        x0 = tl.load(
            xn_ptr + rm[:, None] * stride_xn + rows0[None, :],
            mask=mmask[:, None], other=0.0,
        ).to(tl.float32)
        o = g0 * x0
        acc1 = tl.dot(a, tl.trans(w1.to(tl.bfloat16))) * sc1[None, :]
        g1 = tl.sigmoid(acc1.to(tl.bfloat16).to(tl.float32))
        x1 = tl.load(
            xn_ptr + rm[:, None] * stride_xn + rows1[None, :],
            mask=mmask[:, None], other=0.0,
        ).to(tl.float32)
        o += g1 * x1
        acc2 = tl.dot(a, tl.trans(w2.to(tl.bfloat16))) * sc2[None, :]
        g2 = tl.sigmoid(acc2.to(tl.bfloat16).to(tl.float32))
        x2 = tl.load(
            xn_ptr + rm[:, None] * stride_xn + rows2[None, :],
            mask=mmask[:, None], other=0.0,
        ).to(tl.float32)
        o += g2 * x2
        acc3 = tl.dot(a, tl.trans(w3.to(tl.bfloat16))) * sc3[None, :]
        g3 = tl.sigmoid(acc3.to(tl.bfloat16).to(tl.float32))
        x3 = tl.load(
            xn_ptr + rm[:, None] * stride_xn + rows3[None, :],
            mask=mmask[:, None], other=0.0,
        ).to(tl.float32)
        o += g3 * x3
        o_final = o / HC
        pm = mmask[:, None]
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()
        ob = o_final.to(tl.bfloat16)
        tl.store(out_ptr + rm[:, None] * stride_o + rh[None, :], ob, mask=pm)
        xf = ob.to(tl.float32)
        if NG == 1:
            amax = tl.max(tl.abs(xf), axis=1)
            bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
            bumped = tl.where((bits & 0x7FFFFF) != 0, (bits + 0x800000) & 0x7F800000, bits)
            byte = (bumped >> 23) & 0xFF
            byte = tl.where(amax == 0.0, 127, byte)
            inv = tl.where(
                byte == 0, 0.0,
                (tl.maximum(254 - byte, 0) << 23).to(tl.float32, bitcast=True),
            )
            v = (xf * inv[:, None]).to(tl.float8e4nv)
            tl.store(v_ptr + rm[:, None] * H + rh[None, :], v, mask=pm)
            off = (rm % 32) * 16 + ((rm // 32) % 4) * 4 + (rm // 128) * (KT * 512) \
                + (pid_h % 4) + (pid_h // 4) * 512
            tl.store(q_ptr + off, byte.to(tl.uint8), mask=mmask)
        else:
            xf3 = tl.reshape(xf, (BM, NG, 32))
            amax = tl.max(tl.abs(xf3), axis=2)
            bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
            bumped = tl.where((bits & 0x7FFFFF) != 0, (bits + 0x800000) & 0x7F800000, bits)
            byte = (bumped >> 23) & 0xFF
            byte = tl.where(amax == 0.0, 127, byte)
            inv = tl.where(
                byte == 0, 0.0,
                (tl.maximum(254 - byte, 0) << 23).to(tl.float32, bitcast=True),
            )
            v = tl.reshape(xf3 * inv[:, :, None], (BM, BH)).to(tl.float8e4nv)
            tl.store(v_ptr + rm[:, None] * H + rh[None, :], v, mask=pm)
            rg = pid_h * NG + tl.arange(0, NG)
            off = (rm[:, None] % 32) * 16 + ((rm[:, None] // 32) % 4) * 4 \
                + (rm[:, None] // 128) * (KT * 512) \
                + (rg[None, :] % 4) + (rg[None, :] // 4) * 512
            tl.store(q_ptr + off, byte.to(tl.uint8), mask=mmask[:, None])
