"""MegaKDA TP8 on Ascend 950DT 9582. One fused 32-AIC / 64-AIV launch.

Build with e.g. BATCH=64 STEPS=1 python mega_kda_tp.py. The default is
B128 S6. Each image specializes the global request count and sequence length.
The local compute schedule is adapted from MegaKDA 366u (362t).

Each rank owns 12 heads and batch/8 requests. Inputs and outputs are rank-major
BF16 [batch/8 * steps, 7168]. The caller provides rank-ordered int32 metadata
and IPC arenas (zero the first 1536 bytes for signals before first use).
The device performs MXFP8 quantization, AllGather, ReplaySSM, KDA, and
FP32-accumulating ReduceScatter. Use pending lengths in 0..steps.
"""
import os
import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_l0c_layout, make_ascend_major_k_layout, make_ascend_sf_layout

H, N, D, STEPS, WIDTH, BLOCKS = 7168, 12, 128, 6, 224, 32
LOCAL = 16 * STEPS * H  # Module constants describe the default B128 S6 image.
X_BASE = 1536
SCALE_BASE = X_BASE + 8 * LOCAL
PARTIAL_BASE = SCALE_BASE + 8 * LOCAL // 32
ARENA_BYTES = PARTIAL_BASE + 8 * LOCAL * 2

SUPPORTED_SHAPES = ((64, 1), (128, 1), (256, 1), (64, 6), (128, 6), (256, 6))


def arena_bytes(batch=128, steps=6):
    """Required IPC bytes per rank, including signals, X, scales and partial Y."""
    tokens = batch * steps
    return X_BASE + tokens * (3 * H + H // 32)


@T.macro
def quantize_rows(src, data, scales, alg, extent=8):
    """Each scale word holds four adjacent E8M0 bytes in K order."""
    with T.SimdVF():
        all16 = S.pset(16, "PAT_ALL")
        all32 = S.pset(32, "PAT_ALL")
        one32 = S.pset(32, "PAT_VL1")
        indices = T.reinterpret(S.vci(0, "int16"), "uint16x128")
        even = S.vshls(indices, 1, all16)
        odd = S.vadds(even, T.uint16(1), all16)
        zero = S.vdup(T.uint16(0), "uint16")
        mag = S.vdup(T.uint16(32767), "uint16")
        mantissa = S.vdup(T.uint16(127), "uint16")
        eight = S.vdup(T.uint16(8), "uint16")
        flag = S.vdup(T.Cast("uint16", alg), "uint16")
        for r in range(extent):
            bits = T.reinterpret(S.vld(src[r, 0], "NORM"), "uint16x128")
            per16 = S.vcgmax(S.vand(bits, mag, all16), all16)
            # vcgmax reduces a 32-byte block. Join adjacent pairs for 32 BF16s.
            peak = S.vmax(S.vselr(per16, even), S.vselr(per16, odd), all16)
            exp = S.vshrs(peak, 7, all16)
            large = S.vcmps(S.vand(peak, mantissa, all16), T.uint16(96), all16, "gt")
            regular = S.vcmps(exp, T.uint16(254), all16, "lt")
            inc = S.vsel(flag, zero, S.pand(large, regular, all16))
            e = S.vmax(S.vadd(exp, inc, all16), eight, all16)
            invalid = S.vcmps(e, T.uint16(255), all16, "eq")
            ue = S.vsel(S.vdup(T.uint16(255), "uint16"), S.vsub(e, eight, all16), invalid)
            S.vsts(scales[r], T.reinterpret(S.vpack(ue), "uint32x64"), one32, "ONEPT_B32")
            reciprocal = S.vshls(S.vsub(S.vdup(T.uint16(262), "uint16"), e, all16), 7, all16)
            tiny = S.vcmps(e, T.uint16(8), all16, "eq")
            rec = S.vsel(zero, reciprocal, S.por(tiny, invalid, all16))
            for half in T.Unroll(2,explicit=True):
                lut = S.vadds(S.vshrs(indices, 6, all16), T.Cast("uint16", half*2), all16)
                inv = T.reinterpret(S.vselr(rec, lut), "bfloat16x128")
                x = S.vcvt(S.vld(src[r, half*64], "UNPK_B16"), "float32", all32)
                scaled = S.vmul(x, S.vcvt(inv, "float32", all32), all32)
                # The emitted 9582 cast alone returns 0x7f for over-range lanes.
                bounded = S.vmins(S.vmaxs(scaled, T.float32(-448.), all32), T.float32(448.), all32)
                q = S.vcvt(bounded, "float8_e4m3fn", all32, round="ROUND_R", sat=True)
                S.vsts(data[r, half*64], q, all32, "PK4_B32")


@T.macro
def event(kind):
    T.ascend_set_flag(kind, 2)
    T.ascend_wait_flag(kind, 2)


@T.macro
def wait_pair(pipe, tag):
    T.ascend_cross_core_wait_flag(4, pipe, tag)
    T.ascend_cross_core_wait_flag(4, pipe, tag + 16)


@T.macro
def recurrence(matrix, acts, decay, beta, t, lane, y, scale, emit):
    """One FP32 [value, key] update. Replay has no query and produces no output."""
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        full = S.pset(32, "PAT_ALL")
        one = S.pset(32, "PAT_VL1")
        lo = S.vcvt(S.vld(acts[1, t, 0], "UNPK_B16"), "float32", full)
        hi = S.vcvt(S.vld(acts[1, t, 64], "UNPK_B16"), "float32", full)
        squares = S.vadd(S.vmul(lo, lo, full), S.vmul(hi, hi, full), full)
        norm = S.vsqrt(S.vadds(S.vdupv(S.vcadd(squares, full), full), T.float32(1.e-6), full), full)
        k0 = S.vdiv(lo, norm, full)
        k1 = S.vdiv(hi, norm, full)
        if emit:
            left = S.vcvt(S.vld(acts[0, t, 0], "UNPK_B16"), "float32", full)
            right = S.vcvt(S.vld(acts[0, t, 64], "UNPK_B16"), "float32", full)
            sq = S.vadd(S.vmul(left, left, full), S.vmul(right, right, full), full)
            denom = S.vsqrt(S.vadds(S.vdupv(S.vcadd(sq, full), full), T.float32(1.e-6), full), full)
            q0 = S.vdiv(left, denom, full)
            q1 = S.vdiv(right, denom, full)
        e0 = S.vexp(S.vld(decay[t, 0], "NORM"), full)
        e1 = S.vexp(S.vld(decay[t, 64], "NORM"), full)
        step_size = S.vld(beta[lane], "BRC_B32")
        for v in range(128):
            s0 = S.vmul(S.vld(matrix[v*128], "NORM"), e0, full)
            s1 = S.vmul(S.vld(matrix[v*128+64], "NORM"), e1, full)
            prod = S.vadd(S.vmul(s0, k0, full), S.vmul(s1, k1, full), full)
            prediction = S.vdupv(S.vcadd(prod, full), full)
            observed = S.vcvt(S.vld(acts[2, t, v], "BRC_B16"), "float32", full)
            delta = S.vmul(S.vsub(observed, prediction, full), step_size, full)
            next0 = S.vadd(s0, S.vmul(delta, k0, full), full)
            next1 = S.vadd(s1, S.vmul(delta, k1, full), full)
            S.vsts(matrix[v*128], next0, full, "NORM_B32")
            S.vsts(matrix[v*128+64], next1, full, "NORM_B32")
            if emit:
                inner = S.vadd(S.vmul(next0, q0, full), S.vmul(next1, q1, full), full)
                S.vsts(y[t, v], S.vmuls(S.vcadd(inner, full), scale, one), one, "ONEPT_B32")


@T.macro
def clear_tile(tile):
    with T.SimdVF():
        full = S.pset(16, "PAT_VL128")
        zero = S.vdup(T.float32(0.), "float32")
        for t in range(8):
            S.vsts(tile[t, 0], T.reinterpret(zero, "bfloat16x128"), full, "NORM_B16")


@T.macro
def decompress_state(packed, matrix):
    with T.SimdVF():
        full = S.pset(32, "PAT_ALL")
        for r in range(256):
            S.vsts(matrix[r*64], S.vcvt(S.vld(packed[r*64], "UNPK_B16"), "float32", full), full, "NORM_B32")


@T.macro
def write_state(matrix, packed, state, slot, step, h):
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        full = S.pset(32, "PAT_ALL")
        for r in range(256):
            x = S.vcvt(S.vld(matrix[r*64], "NORM"), "bfloat16", full)
            S.vsts(packed[r*64], x, full, "PK_B32")
    event("V_MTE3")
    T.copy(packed[:], state[slot, step, h, :])
    event("MTE3_V")
    event("MTE3_MTE2")


@T.macro
def unpack_aux(src16, dst32, halves):
    with T.SimdVF():
        mask = S.pset(32, "PAT_ALL")
        for half in range(halves):
            val = S.vcvt(S.vld(src16[half*64], "UNPK_B16"), "float32", mask)
            S.vsts(dst32[half*64], val, mask, "NORM_B32")


@T.macro
def load_aux(vec, vec16, dest, tmp, start, size, use_bf16):
    if use_bf16 != 0:
        event("V_MTE2")
        T.copy(vec16[start:start+size], tmp[:size])
        event("MTE2_V")
        unpack_aux(tmp, dest, 2)
        T.ascend_pipe_barrier("PIPE_V")
    else:
        T.copy(vec[start:start+size], dest[:size])
        event("MTE2_V")


@T.macro
def load_filter(wconv, wconv32, tmp, flat, filters, filter_layout, fp32_filter, filter_stride, part, head, dest):
    # Physical storage is tap-major, head-major, shared, or interleaved K=4.
    # Resolve the offset in the original tensor. No staging on the host.
    base = part*filter_stride + T.if_then_else(filter_layout == 2, 0, head*512)
    event("V_MTE2")
    if fp32_filter != 0:
        if filter_layout == 1:
            for j in T.serial(4):
                idx = (3*j+part)*filter_stride + head*128
                T.copy(wconv32[idx:idx+128], flat[j*128:j*128+128])
        else:
            T.copy(wconv32[base:base+512], flat[:])
        event("MTE2_V")
    else:
        if filter_layout == 1:
            for j in T.serial(4):
                idx = (3*j+part)*filter_stride + head*128
                T.copy(wconv[idx:idx+128], tmp[j*128:j*128+128])
        else:
            T.copy(wconv[base:base+512], tmp[:])
        event("MTE2_V")
        unpack_aux(tmp, flat, 8)
        T.ascend_pipe_barrier("PIPE_V")
    if filter_layout == 3:
        # Two stages of even/odd separation turn [128,4] into [4,128].
        with T.SimdVF():
            mask = S.pset(32, "PAT_ALL")
            for half in range(2):
                a, b = S.vdintlv(S.vld(flat[half*256], "NORM"), S.vld(flat[half*256+64], "NORM"))
                c, d = S.vdintlv(S.vld(flat[half*256+128], "NORM"), S.vld(flat[half*256+192], "NORM"))
                k0, k2 = S.vdintlv(a, c)
                k1, k3 = S.vdintlv(b, d)
                S.vsts(filters[dest+0, half*64], k0, mask, "NORM_B32")
                S.vsts(filters[dest+1, half*64], k1, mask, "NORM_B32")
                S.vsts(filters[dest+2, half*64], k2, mask, "NORM_B32")
                S.vsts(filters[dest+3, half*64], k3, mask, "NORM_B32")
    else:
        with T.SimdVF():
            mask = S.pset(32, "PAT_ALL")
            for j in range(4):
                for half in range(2):
                    S.vsts(filters[dest+j, half*64], S.vld(flat[j*128+half*64], "NORM"), mask, "NORM_B32")
    T.ascend_pipe_barrier("PIPE_V")


@T.macro
def restore(matrix, packed, state, slot, step, h):
    T.copy(state[slot, step, h, :], packed[:])
    event("MTE2_V")
    decompress_state(packed, matrix)


@T.macro
def replay_prefix(matrix, packed, state, slot, h, ring, length, accepted, track, at,
                  nstate, pad, values, keys, rates, betas, previous, old_g, old_beta, y):
    for t in T.serial(accepted):
        T.copy(values[ring, h, t, :], previous[2, 0, :])
        T.copy(keys[ring, h, t, :], previous[1, 0, :])
        T.copy(rates[ring, h, t, :], old_g[0, :])
        T.copy(betas[ring, h, (t//8)*8:(t//8)*8+8], old_beta[:])
        event("MTE2_V")
        recurrence(matrix, previous, old_g, old_beta, 0, t%8, y, T.float32(0.), False)
        event("V_MTE2")
        if track >= 0 and track > pad and track < nstate and at == t:
            write_state(matrix, packed, state, track, 0, h)
    if accepted > 0:
        write_state(matrix, packed, state, slot, 0, h)
        # Start the new verification interval at checkpoint precision.
        decompress_state(packed, matrix)


# UNPK_B16 puts each BF16 in the low half of a 32-bit lane. Shifting
# those bits into the high half represents the exact same value in FP32.
# This leaves the conversion pipe free for FP32 to BF16 and E4M3.
@T.macro
def factors(acts, g, beta, reduced, dual, split, coefficients, cube, row_base, keep_local):
    """Build the two 16x128 panels and the strictly causal K / causal Q factors."""
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        full = S.pset(32,"PAT_ALL")
        if cube:
            wide = S.pset(16,"PAT_VL128")
            zero = S.vdup(T.float32(0.),"float32")
            for row in range(4):
                S.vsts(split[row*8+6,0],T.reinterpret(zero,"bfloat16x128"),wide,"NORM_B16")
                S.vsts(split[row*8+7,0],T.reinterpret(zero,"bfloat16x128"),wide,"NORM_B16")
        d = S.alloc_local(2,"float32")
        d[0] = S.vdup(T.float32(1.),"float32")
        d[1] = S.vdup(T.float32(1.),"float32")
        for t in range(6):
            d[0] = S.vmul(d[0],S.vexp(S.vld(g[t,0],"NORM"),full),full)
            d[1] = S.vmul(d[1],S.vexp(S.vld(g[t,64],"NORM"),full),full)
            for kind in T.Unroll(2,explicit=True):
                a = T.reinterpret(S.vshls(T.reinterpret(S.vld(acts[1-kind,t,0],"UNPK_B16"),"uint32x64"),16,full),"float32x64")
                b = T.reinterpret(S.vshls(T.reinterpret(S.vld(acts[1-kind,t,64],"UNPK_B16"),"uint32x64"),16,full),"float32x64")
                sq = S.vadd(S.vmul(a,a,full),S.vmul(b,b,full),full)
                norm = S.vsqrt(S.vadds(S.vdupv(S.vcadd(sq,full),full),T.float32(1.e-6),full),full)
                v0 = S.vdiv(a,norm,full, precision="ftz_true")
                v1 = S.vdiv(b,norm,full, precision="ftz_true")
                if kind==0:
                    S.vsts(dual[t,0],S.vdiv(v0,d[0],full, precision="ftz_true"),full,"NORM_B32")
                    S.vsts(dual[t,64],S.vdiv(v1,d[1],full, precision="ftz_true"),full,"NORM_B32")
                left = S.vmul(v0,d[0],full)
                right = S.vmul(v1,d[1],full)
                S.vsts(reduced[kind,t,0],left,full,"NORM_B32")
                S.vsts(reduced[kind,t,64],right,full,"NORM_B32")
                if cube:
                    hi0 = S.vcvt(left,"bfloat16",full)
                    hi1 = S.vcvt(right,"bfloat16",full)
                    lo0 = S.vsub(left,S.vcvt(hi0,"float32",full),full)
                    lo1 = S.vsub(right,S.vcvt(hi1,"float32",full),full)
                    S.vsts(split[kind*8+t,0],hi0,full,"PK_B32")
                    S.vsts(split[kind*8+t,64],hi1,full,"PK_B32")
                    S.vsts(split[16+kind*8+t,0],S.vcvt(lo0,"bfloat16",full),full,"PK_B32")
                    S.vsts(split[16+kind*8+t,64],S.vcvt(lo1,"bfloat16",full),full,"PK_B32")
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        full = S.pset(32,"PAT_ALL")
        first = S.pset(32,"PAT_VL1")
        for t in range(6):
            u0 = S.vld(reduced[0,t,0],"NORM")
            u1 = S.vld(reduced[0,t,64],"NORM")
            q0 = S.vld(reduced[1,t,0],"NORM")
            q1 = S.vld(reduced[1,t,64],"NORM")
            for j in range(t+1 if keep_local else 6):
                r0 = S.vld(dual[j,0],"NORM")
                r1 = S.vld(dual[j,64],"NORM")
                p = S.vadd(S.vmul(r0,u0,full),S.vmul(r1,u1,full),full)
                s = S.vadd(S.vmul(r0,q0,full),S.vmul(r1,q1,full),full)
                S.vsts(coefficients[row_base+t,j],S.vcadd(p,full),first,"ONEPT_B32")
                S.vsts(coefficients[row_base+t,j+6],S.vcadd(s,full),first,"ONEPT_B32")
            S.vsts(coefficients[row_base+t,12],S.vld(beta[t],"BRC_B32"),first,"ONEPT_B32")
            if not keep_local:
                for j in range(3):
                    S.vsts(coefficients[t,13+j],S.vdup(T.float32(0.),"float32"),first,"ONEPT_B32")


@T.macro
def solve(uv, coefficients, acts, y, scale, slot, row_base):
    """Forward substitution in FP32, each vector holds 64 independent V rows."""
    with T.SimdVF():
        full = S.pset(32,"PAT_ALL")
        for half in range(2):
            deltas = S.alloc_local(6,"float32")
            totals = S.alloc_local(2,"float32")
            for t in T.Unroll(6,explicit=True):
                totals[0] = S.vld(uv[slot,t,half*64],"NORM")
                totals[1] = S.vld(uv[slot,t+8,half*64],"NORM")
                for j in T.Unroll(6,explicit=True):
                    if j<t:
                        S.vmula(totals[0],deltas[j],S.vld(coefficients[row_base+t,j],"BRC_B32"),full)
                        S.vmula(totals[1],deltas[j],S.vld(coefficients[row_base+t,j+6],"BRC_B32"),full)
                v = T.reinterpret(S.vshls(T.reinterpret(S.vld(acts[slot*128+t,half*64],"UNPK_B16"),"uint32x64"),16,full),"float32x64")
                step = S.vld(coefficients[row_base+t,12],"BRC_B32")
                deltas[t] = S.vmul(S.vsub(v,totals[0],full),step,full)
                S.vmula(totals[1],deltas[t],S.vld(coefficients[row_base+t,t+6],"BRC_B32"),full)
                S.vsts(y[t,half*64],S.vmuls(totals[1],scale,full),full,"NORM_B32")


@T.macro
def replay_three(packed, previous, old_g, old_beta, slot, scratch, dots, tri):
    """Three accepted updates as a strictly lower triangular FP32 solve.

    Projection t uses the key multiplied by all decays through t. A delta
    added at j receives only decays j+1..t. Keep that product explicit so
    there is no reciprocal or division by a small cumulative decay.
    """
    with T.SimdVF():
        mask = S.pset(32,"PAT_ALL")
        first = S.pset(32,"PAT_VL1")
        keys = S.alloc_local(6,"float32")
        decay = S.alloc_local(6,"float32")
        for t in T.Unroll(3,explicit=True):
            lo = T.reinterpret(S.vshls(T.reinterpret(S.vld(previous[slot,0,t,0],"UNPK_B16"),"uint32x64"),16,mask),"float32x64")
            hi = T.reinterpret(S.vshls(T.reinterpret(S.vld(previous[slot,0,t,64],"UNPK_B16"),"uint32x64"),16,mask),"float32x64")
            sq = S.vadd(S.vmul(lo,lo,mask),S.vmul(hi,hi,mask),mask)
            norm = S.vsqrt(S.vadds(S.vdupv(S.vcadd(sq,mask),mask),T.float32(1.e-6),mask),mask)
            keys[2*t] = S.vdiv(lo,norm,mask, precision="ftz_true")
            keys[2*t+1] = S.vdiv(hi,norm,mask, precision="ftz_true")
            decay[2*t] = S.vexp(S.vld(old_g[slot,t,0],"NORM"),mask)
            decay[2*t+1] = S.vexp(S.vld(old_g[slot,t,64],"NORM"),mask)

        pre = S.alloc_local(6,"float32")
        inner = S.alloc_local(6,"float32")
        for half in T.Unroll(2,explicit=True):
            d01 = S.vmul(decay[half],decay[2+half],mask)
            total = S.vmul(d01,decay[4+half],mask)
            pre[half] = S.vmul(keys[half],decay[half],mask)
            pre[2+half] = S.vmul(keys[2+half],d01,mask)
            pre[4+half] = S.vmul(keys[4+half],total,mask)
            k01 = S.vmul(keys[half],decay[2+half],mask)
            k02 = S.vmul(k01,decay[4+half],mask)
            k12 = S.vmul(keys[2+half],decay[4+half],mask)
            inner[half] = S.vmul(k01,keys[2+half],mask)
            inner[2+half] = S.vmul(k02,keys[4+half],mask)
            inner[4+half] = S.vmul(k12,keys[4+half],mask)
            S.vsts(scratch[0,0,half*64],k02,mask,"NORM_B32")
            S.vsts(scratch[0,1,half*64],k12,mask,"NORM_B32")
            S.vsts(scratch[0,2,half*64],keys[4+half],mask,"NORM_B32")
            S.vsts(scratch[0,3,half*64],total,mask,"NORM_B32")
        for i in T.Unroll(3,explicit=True):
            dot = S.vcadd(S.vadd(inner[2*i],inner[2*i+1],mask),mask)
            S.vsts(tri[0,i],dot,first,"ONEPT_B32")

        # Three independent predictions per input row. No intermediate
        # checkpoint is materialized or rounded.
        for group in range(64):
            for v in T.Unroll(2,explicit=True):
                r = group*2+v
                left = T.reinterpret(S.vshls(T.reinterpret(S.vld(packed[slot,r*128],"UNPK_B16"),"uint32x64"),16,mask),"float32x64")
                right = T.reinterpret(S.vshls(T.reinterpret(S.vld(packed[slot,r*128+64],"UNPK_B16"),"uint32x64"),16,mask),"float32x64")
                for t in T.Unroll(3,explicit=True):
                    prod = S.alloc_local(1,"float32")
                    prod[0] = S.vmul(pre[2*t],left,mask)
                    S.vmula(prod[0],pre[2*t+1],right,mask)
                    S.vsts(dots[t,r],S.vcadd(prod[0],mask),first,"ONEPT_B32")

    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        mask = S.pset(32,"PAT_ALL")
        for half in T.Unroll(2,explicit=True):
            delta = S.alloc_local(3,"float32")
            prediction = S.alloc_local(3,"float32")
            for t in T.Unroll(3,explicit=True):
                prediction[t] = S.vld(dots[t,half*64],"NORM")
                for j in T.Unroll(2,explicit=True):
                    if j<t:
                        S.vmula(prediction[t],delta[j],S.vld(tri[0,t-1+j],"BRC_B32"),mask)
                value = T.reinterpret(S.vshls(T.reinterpret(S.vld(previous[slot,1,t,half*64],"UNPK_B16"),"uint32x64"),16,mask),"float32x64")
                delta[t] = S.vmul(S.vsub(value,prediction[t],mask),S.vld(old_beta[slot,t],"BRC_B32"),mask)
                S.vsts(dots[3+t,half*64],delta[t],mask,"NORM_B32")

    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        mask = S.pset(32,"PAT_ALL")
        post = S.alloc_local(8,"float32")
        for i in T.Unroll(8,explicit=True):
            post[i] = S.vld(scratch[0,i//2,i%2*64],"NORM")
        for group in range(32):
            state = S.alloc_local(8,"float32")
            for v in T.Unroll(4,explicit=True):
                r = group*4+v
                for half in T.Unroll(2,explicit=True):
                    old = T.reinterpret(S.vshls(T.reinterpret(S.vld(packed[slot,r*128+half*64],"UNPK_B16"),"uint32x64"),16,mask),"float32x64")
                    state[2*v+half] = S.vmul(old,post[6+half],mask)
            for t in T.Unroll(3,explicit=True):
                for v in T.Unroll(4,explicit=True):
                    change = S.vld(dots[3+t,group*4+v],"BRC_B32")
                    S.vmula(state[2*v],change,post[2*t],mask)
                    S.vmula(state[2*v+1],change,post[2*t+1],mask)
            for i in T.Unroll(8,explicit=True):
                S.vsts(packed[slot,group*512+i*64],S.vcvt(state[i],"bfloat16",mask),mask,"PK_B32")


@T.macro
def replay_one(packed, previous, old_g, old_beta, slot):
    """Advance one checkpoint directly from BF16 and pack once."""
    with T.SimdVF():
        mask = S.pset(32,"PAT_ALL")
        lo = T.reinterpret(S.vshls(T.reinterpret(S.vld(previous[slot,0,0,0],"UNPK_B16"),"uint32x64"),16,mask),"float32x64")
        hi = T.reinterpret(S.vshls(T.reinterpret(S.vld(previous[slot,0,0,64],"UNPK_B16"),"uint32x64"),16,mask),"float32x64")
        sq = S.vadd(S.vmul(lo,lo,mask),S.vmul(hi,hi,mask),mask)
        norm = S.vsqrt(S.vadds(S.vdupv(S.vcadd(sq,mask),mask),T.float32(1.e-6),mask),mask)
        k0 = S.vdiv(lo,norm,mask, precision="ftz_true")
        k1 = S.vdiv(hi,norm,mask, precision="ftz_true")
        e0 = S.vexp(S.vld(old_g[slot,0,0],"NORM"),mask)
        e1 = S.vexp(S.vld(old_g[slot,0,64],"NORM"),mask)
        beta = S.vld(old_beta[slot,0],"BRC_B32")
        for block in range(32):
            for i in T.Unroll(4,explicit=True):
                r = block*4+i
                state = S.alloc_local(3,"float32")
                a = T.reinterpret(S.vshls(T.reinterpret(S.vld(packed[slot,r*128],"UNPK_B16"),"uint32x64"),16,mask),"float32x64")
                b = T.reinterpret(S.vshls(T.reinterpret(S.vld(packed[slot,r*128+64],"UNPK_B16"),"uint32x64"),16,mask),"float32x64")
                state[0] = S.vmul(a,e0,mask)
                state[1] = S.vmul(b,e1,mask)
                state[2] = S.vmul(state[0],k0,mask)
                S.vmula(state[2],state[1],k1,mask)
                prediction = S.vdupv(S.vcadd(state[2],mask),mask)
                value = S.vcvt(S.vld(previous[slot,1,0,r],"BRC_B16"),"float32",mask)
                delta = S.vmul(S.vsub(value,prediction,mask),beta,mask)
                S.vmula(state[0],delta,k0,mask)
                S.vmula(state[1],delta,k1,mask)
                S.vsts(packed[slot,r*128],S.vcvt(state[0],"bfloat16",mask),mask,"PK_B32")
                S.vsts(packed[slot,r*128+64],S.vcvt(state[1],"bfloat16",mask),mask,"PK_B32")


@T.macro
def neutral_tail(previous, old_g, old_beta, start, stop, slot):
    """Unused slots may contain NaNs. Supply an exact identity in UB."""
    if start<stop:
        with T.SimdVF():
            mask = S.pset(32,"PAT_ALL")
            single = S.pset(32,"PAT_VL1")
            zero = S.vdup(T.float32(0.),"float32")
            all16 = S.pset(16,"PAT_VL128")
            zero16 = T.reinterpret(zero,"bfloat16x128")
            for i in range(stop-start):
                t = start+i
                S.vsts(previous[slot,0,t,0],zero16,all16,"NORM_B16")
                S.vsts(previous[slot,1,t,0],zero16,all16,"NORM_B16")
                S.vsts(old_g[slot,t,0],zero,mask,"NORM_B32")
                S.vsts(old_g[slot,t,64],zero,mask,"NORM_B32")
                S.vsts(old_beta[slot,t],zero,single,"ONEPT_B32")
        T.ascend_pipe_barrier("PIPE_V")


@T.macro
def replay_six(packed, previous, old_g, old_beta, slot, scratch, dots, tri, run_steps, pipelined=True):
    """Fixed-length update with prefix products and a streaming triangular factor.

    At token t, post[j] is k_j decayed through token t. The same vectors
    first give the strict lower triangle, then the endpoint update.
    """
    row_block = 2 if pipelined else 1
    with T.SimdVF():
        mask = S.pset(32,"PAT_ALL")
        first = S.pset(32,"PAT_VL1")
        pre = S.alloc_local(2*run_steps,"float32")
        post = S.alloc_local(2*run_steps,"float32")
        total = S.alloc_local(2,"float32")
        total[0] = S.vdup(T.float32(1.),"float32")
        total[1] = S.vdup(T.float32(1.),"float32")
        for t in T.Unroll(run_steps,explicit=True):
            lo = T.reinterpret(S.vshls(T.reinterpret(S.vld(previous[slot,0,t,0],"UNPK_B16"),"uint32x64"),16,mask),"float32x64")
            hi = T.reinterpret(S.vshls(T.reinterpret(S.vld(previous[slot,0,t,64],"UNPK_B16"),"uint32x64"),16,mask),"float32x64")
            sq = S.vadd(S.vmul(lo,lo,mask),S.vmul(hi,hi,mask),mask)
            norm = S.vsqrt(S.vadds(S.vdupv(S.vcadd(sq,mask),mask),T.float32(1.e-6),mask),mask)
            post[2*t] = S.vdiv(lo,norm,mask, precision="ftz_true")
            post[2*t+1] = S.vdiv(hi,norm,mask, precision="ftz_true")
            e0 = S.vexp(S.vld(old_g[slot,t,0],"NORM"),mask)
            e1 = S.vexp(S.vld(old_g[slot,t,64],"NORM"),mask)
            total[0] = S.vmul(total[0],e0,mask)
            total[1] = S.vmul(total[1],e1,mask)
            pre[2*t] = S.vmul(post[2*t],total[0],mask)
            pre[2*t+1] = S.vmul(post[2*t+1],total[1],mask)
            for j in T.Unroll(run_steps,explicit=True):
                if j<t:
                    post[2*j] = S.vmul(post[2*j],e0,mask)
                    post[2*j+1] = S.vmul(post[2*j+1],e1,mask)
                    partial = S.vadd(S.vmul(post[2*j],post[2*t],mask),S.vmul(post[2*j+1],post[2*t+1],mask),mask)
                    S.vsts(tri[0,t*(t-1)//2+j],S.vcadd(partial,mask),first,"ONEPT_B32")
        for i in T.Unroll(2*run_steps,explicit=True):
            S.vsts(scratch[0,i//2,i%2*64],post[i],mask,"NORM_B32")
        for half in T.Unroll(2,explicit=True):
            if pipelined:
                S.vsts(dots[12+half,0],total[half],mask,"NORM_B32")
            else:
                S.vsts(scratch[1,0,half*64],total[half],mask,"NORM_B32")
        if pipelined:
            for i in T.Unroll(2*run_steps,explicit=True):
                S.vsts(scratch[1,i//2,i%2*64],pre[i],mask,"NORM_B32")
        else:
            # Independent predictions per input row. No intermediate
            # checkpoint is materialized or rounded.
            for group in range(128):
                for v in T.Unroll(1,explicit=True):
                    r = group*1+v
                    left = T.reinterpret(S.vshls(T.reinterpret(S.vld(packed[slot,r*128],"UNPK_B16"),"uint32x64"),16,mask),"float32x64")
                    right = T.reinterpret(S.vshls(T.reinterpret(S.vld(packed[slot,r*128+64],"UNPK_B16"),"uint32x64"),16,mask),"float32x64")
                    for t in T.Unroll(run_steps,explicit=True):
                        prod = S.alloc_local(1,"float32")
                        prod[0] = S.vmul(pre[2*t],left,mask)
                        S.vmula(prod[0],pre[2*t+1],right,mask)
                        S.vsts(dots[t,r],S.vcadd(prod[0],mask),first,"ONEPT_B32")
    if pipelined:
        # Bound each vector function so the two state sweeps use hardware loops.
        event("V_MTE3")
        with T.SimdVF():
            mask = S.pset(32,"PAT_ALL")
            first = S.pset(32,"PAT_VL1")
            pre = S.alloc_local(2*run_steps,"float32")
            total = S.alloc_local(2,"float32")
            for i in T.Unroll(2*run_steps,explicit=True):
                pre[i] = S.vld(scratch[1,i//2,i%2*64],"NORM")
            for half in T.Unroll(2,explicit=True):
                total[half] = S.vld(dots[12+half,0],"NORM")
            # Independent predictions per input row. No intermediate
            # checkpoint is materialized or rounded.
            # Load the next row while reducing this row's six predictions.
            state = S.alloc_local(2,"float32")
            for half in T.Unroll(2,explicit=True):
                state[half] = T.reinterpret(S.vshls(T.reinterpret(S.vld(packed[slot,half*64],"UNPK_B16"),"uint32x64"),16,mask),"float32x64")
            for r in range(127):
                products = S.alloc_local(run_steps,"float32")
                for t in T.Unroll(run_steps,explicit=True):
                    products[t] = S.vmul(pre[2*t],state[0],mask)
                    S.vmula(products[t],pre[2*t+1],state[1],mask)
                for half in T.Unroll(2,explicit=True):
                    state[half] = T.reinterpret(S.vshls(T.reinterpret(S.vld(packed[slot,(r+1)*128+half*64],"UNPK_B16"),"uint32x64"),16,mask),"float32x64")
                for t in T.Unroll(run_steps,explicit=True):
                    S.vsts(dots[t,r],S.vcadd(products[t],mask),first,"ONEPT_B32")
            for t in T.Unroll(run_steps,explicit=True):
                prod = S.alloc_local(1,"float32")
                prod[0] = S.vmul(pre[2*t],state[0],mask)
                S.vmula(prod[0],pre[2*t+1],state[1],mask)
                S.vsts(dots[t,127],S.vcadd(prod[0],mask),first,"ONEPT_B32")
        event("V_MTE3")
    else:
        T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        mask = S.pset(32,"PAT_ALL")
        for half in T.Unroll(2,explicit=True):
            delta = S.alloc_local(run_steps,"float32")
            prediction = S.alloc_local(run_steps,"float32")
            for t in T.Unroll(run_steps,explicit=True):
                prediction[t] = S.vld(dots[t,half*64],"NORM")
                for j in T.Unroll(run_steps,explicit=True):
                    if j<t:
                        S.vmula(prediction[t],delta[j],S.vld(tri[0,t*(t-1)//2+j],"BRC_B32"),mask)
                value = T.reinterpret(S.vshls(T.reinterpret(S.vld(previous[slot,1,t,half*64],"UNPK_B16"),"uint32x64"),16,mask),"float32x64")
                delta[t] = S.vmul(S.vsub(value,prediction[t],mask),S.vld(old_beta[slot,t],"BRC_B32"),mask)
                S.vsts(dots[6+t,half*64],delta[t],mask,"NORM_B32")
    if pipelined:
        event("V_MTE3")
    else:
        T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        mask = S.pset(32,"PAT_ALL")
        post = S.alloc_local(2*run_steps+2,"float32")
        for i in T.Unroll(2*run_steps,explicit=True):
            post[i] = S.vld(scratch[0,i//2,i%2*64],"NORM")
        for half in T.Unroll(2,explicit=True):
            if pipelined:
                post[2*run_steps+half] = S.vld(dots[12+half,0],"NORM")
            else:
                post[2*run_steps+half] = S.vld(scratch[1,0,half*64],"NORM")
        for group in range(128 // row_block):
            state = S.alloc_local(2 * row_block,"float32")
            for v in T.Unroll(row_block,explicit=True):
                r = group*row_block+v
                for half in T.Unroll(2,explicit=True):
                    old = T.reinterpret(S.vshls(T.reinterpret(S.vld(packed[slot,r*128+half*64],"UNPK_B16"),"uint32x64"),16,mask),"float32x64")
                    state[2*v+half] = S.vmul(old,post[2*run_steps+half],mask)
            for t in T.Unroll(run_steps,explicit=True):
                for v in T.Unroll(row_block,explicit=True):
                    change = S.vld(dots[6+t,group*row_block+v],"BRC_B32")
                    S.vmula(state[2*v],change,post[2*t],mask)
                    S.vmula(state[2*v+1],change,post[2*t+1],mask)
            for i in T.Unroll(2 * row_block,explicit=True):
                S.vsts(packed[slot,group*(128 * row_block)+i*64],S.vcvt(state[i],"bfloat16",mask),mask,"PK_B32")


@T.macro
def snapshot_terms(acts, g, reduced, dual, coefficients, active, save):
    """Normalize each K/Q and bind this step's decay to both dot products.

    For the state H on entry, p = H @ (exp(g)*k), r = H @ (exp(g)*q).
    The updated readout is r + beta*(v-p)*(k @ q). All state and readout
    arithmetic is FP32 including the carry between successive snapshots.
    """
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        full = S.pset(32,"PAT_ALL")
        one = S.pset(32,"PAT_VL1")
        for t in range(active):
            normed = S.alloc_local(4,"float32")
            for kind in T.Unroll(2,explicit=True):
                a = T.reinterpret(S.vshls(T.reinterpret(S.vld(acts[1-kind,t,0],"UNPK_B16"),"uint32x64"),16,full),"float32x64")
                b = T.reinterpret(S.vshls(T.reinterpret(S.vld(acts[1-kind,t,64],"UNPK_B16"),"uint32x64"),16,full),"float32x64")
                sq = S.vadd(S.vmul(a,a,full),S.vmul(b,b,full),full)
                norm = S.vsqrt(S.vadds(S.vdupv(S.vcadd(sq,full),full),T.float32(1.e-6),full),full)
                normed[2*kind] = S.vdiv(a,norm,full,precision="ftz_true")
                normed[2*kind+1] = S.vdiv(b,norm,full,precision="ftz_true")
            dot = S.vadd(S.vmul(normed[0],normed[2],full),S.vmul(normed[1],normed[3],full),full)
            S.vsts(coefficients[t,0],S.vcadd(dot,full),one,"ONEPT_B32")
            for i in T.Unroll(2,explicit=True):
                d = S.vexp(S.vld(g[t,i*64],"NORM"),full)
                if save:
                    S.vsts(g[t,i*64],d,full,"NORM_B32")
                    S.vsts(dual[t,i*64],normed[i],full,"NORM_B32")
                S.vsts(reduced[0,t,i*64],S.vmul(normed[i],d,full),full,"NORM_B32")
                S.vsts(reduced[1,t,i*64],S.vmul(normed[2+i],d,full),full,"NORM_B32")


@T.macro
def snapshot_initial(initial, matrix, reduced, uv, bank, save):
    """Read H once, unpacking the checkpoint and evaluating p0,r0 together."""
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        full = S.pset(32,"PAT_ALL")
        one = S.pset(32,"PAT_VL1")
        k0 = S.vld(reduced[0,0,0],"NORM")
        k1 = S.vld(reduced[0,0,64],"NORM")
        q0 = S.vld(reduced[1,0,0],"NORM")
        q1 = S.vld(reduced[1,0,64],"NORM")
        for row in range(128):
            a = T.reinterpret(S.vshls(T.reinterpret(S.vld(initial[bank,row*128],"UNPK_B16"),"uint32x64"),16,full),"float32x64")
            b = T.reinterpret(S.vshls(T.reinterpret(S.vld(initial[bank,row*128+64],"UNPK_B16"),"uint32x64"),16,full),"float32x64")
            dots = S.alloc_local(2,"float32")
            dots[0] = S.vmul(a,k0,full)
            dots[1] = S.vmul(a,q0,full)
            S.vmula(dots[0],b,k1,full)
            S.vmula(dots[1],b,q1,full)
            if save:
                S.vsts(matrix[row*128],a,full,"NORM_B32")
                S.vsts(matrix[row*128+64],b,full,"NORM_B32")
            S.vsts(uv[0,row],S.vcadd(dots[0],full),one,"ONEPT_B32")
            S.vsts(uv[1,row],S.vcadd(dots[1],full),one,"ONEPT_B32")


@T.macro
def snapshot_delta(acts, beta, coefficients, uv, y, t, scale, save):
    # Two groups of 64 independent value channels. No scalar round-trip
    # between a horizontal reduction and the dependent state update.
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        full = S.pset(32,"PAT_ALL")
        gain = S.vld(beta[t],"BRC_B32")
        kq = S.vld(coefficients[t,0],"BRC_B32")
        for i in T.Unroll(2,explicit=True):
            val = T.reinterpret(S.vshls(T.reinterpret(S.vld(acts[2,t,64*i],"UNPK_B16"),"uint32x64"),16,full),"float32x64")
            delta = S.vmul(S.vsub(val,S.vld(uv[0,64*i],"NORM"),full),gain,full)
            z = S.vadd(S.vld(uv[1,64*i],"NORM"),S.vmul(delta,kq,full),full)
            if save:
                S.vsts(uv[2,64*i],delta,full,"NORM_B32")
            S.vsts(y[t,64*i],S.vmuls(z,scale,full),full,"NORM_B32")


@T.macro
def snapshot_rows(matrix, snapshots, g, reduced, dual, uv, t, more):
    """Fuse H_t, its rounded copy, and the two projections of H_t for t+1."""
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        full = S.pset(32,"PAT_ALL")
        one = S.pset(32,"PAT_VL1")
        k0 = S.vld(dual[t,0],"NORM")
        k1 = S.vld(dual[t,64],"NORM")
        e0 = S.vld(g[t,0],"NORM")
        e1 = S.vld(g[t,64],"NORM")
        if more:
            k2 = S.vld(reduced[0,t+1,0],"NORM")
            k3 = S.vld(reduced[0,t+1,64],"NORM")
            q2 = S.vld(reduced[1,t+1,0],"NORM")
            q3 = S.vld(reduced[1,t+1,64],"NORM")
        for row in range(128):
            d = S.vld(uv[2,row],"BRC_B32")
            h = S.alloc_local(2,"float32")
            h[0] = S.vmul(S.vld(matrix[row*128],"NORM"),e0,full)
            h[1] = S.vmul(S.vld(matrix[row*128+64],"NORM"),e1,full)
            S.vmula(h[0],d,k0,full)
            S.vmula(h[1],d,k1,full)
            if more:
                dots = S.alloc_local(2,"float32")
                dots[0] = S.vmul(h[0],k2,full)
                dots[1] = S.vmul(h[0],q2,full)
                S.vmula(dots[0],h[1],k3,full)
                S.vmula(dots[1],h[1],q3,full)
                S.vsts(matrix[row*128],h[0],full,"NORM_B32")
                S.vsts(matrix[row*128+64],h[1],full,"NORM_B32")
                S.vsts(uv[0,row],S.vcadd(dots[0],full),one,"ONEPT_B32")
                S.vsts(uv[1,row],S.vcadd(dots[1],full),one,"ONEPT_B32")
            S.vsts(snapshots[t%2,row*128],S.vcvt(h[0],"bfloat16",full),full,"PK_B32")
            S.vsts(snapshots[t%2,row*128+64],S.vcvt(h[1],"bfloat16",full),full,"PK_B32")

# UNPK_B16 and a 16-bit left shift expand each BF16 into its FP32 bits.
# Use the hardware division at the same points as the CCE math path.
# Avoid enabling unrelated fast-math transformations for the family.
@T.macro
def gate_output(y, norm_w, z, tile, eps, rows, base):
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        full = S.pset(32, "PAT_ALL")
        one = S.vdup(T.float32(1.), "float32")
        for t in range(rows):
            a = S.vld(y[t, 0], "NORM")
            b = S.vld(y[t, 64], "NORM")
            sq = S.vadd(S.vmul(a, a, full), S.vmul(b, b, full), full)
            mean = S.vmuls(S.vdupv(S.vcadd(sq, full), full), T.float32(1./128), full)
            denom = S.vsqrt(S.vadds(mean, eps, full), full)
            for half in range(2):
                raw = S.vld(y[t, half*64], "NORM")
                w = S.vld(norm_w[half*64], "NORM")
                v = S.vcvt(S.vld(z[base+t, half*64], "UNPK_B16"), "float32", full)
                gate = S.vdiv(one, S.vadd(one, S.vexp(S.vneg(v, full), full), full), full, precision="ftz_true")
                out = S.vmul(S.vmul(S.vdiv(raw, denom, full, precision="ftz_true"), w, full), gate, full)
                S.vsts(tile[t, half*64], S.vcvt(out, "bfloat16", full), full, "PK_B32")


@T.macro
def solve_gated_six(uv, coefficients, inputs, norm_w, tile, scale, eps, slot, record):
    """Process both halves of D together so the RMS reduction stays in registers."""
    with T.SimdVF():
        full = S.pset(32, "PAT_ALL")
        one = S.vdup(T.float32(1.), "float32")
        deltas = S.alloc_local(12, "float32")
        dots = S.alloc_local(4, "float32")
        for t in T.Unroll(6, explicit=True):
            for h in T.Unroll(2, explicit=True):
                dots[h] = S.vld(uv[slot,t,h*64], "NORM")
                dots[2+h] = S.vld(uv[slot,t+8,h*64], "NORM")
            for j in T.Unroll(6, explicit=True):
                if j<t:
                    a = S.vld(coefficients[128+record*6+t,j], "BRC_B32")
                    m = S.vld(coefficients[128+record*6+t,j+6], "BRC_B32")
                    for h in T.Unroll(2, explicit=True):
                        S.vmula(dots[h], deltas[2*j+h], a, full)
                        S.vmula(dots[2+h], deltas[2*j+h], m, full)
            step = S.vld(coefficients[128+record*6+t,12], "BRC_B32")
            diag = S.vld(coefficients[128+record*6+t,t+6], "BRC_B32")
            for h in T.Unroll(2, explicit=True):
                v = T.reinterpret(S.vshls(T.reinterpret(S.vld(inputs[slot*128+t,h*64],"UNPK_B16"),"uint32x64"),16,full),"float32x64")
                deltas[2*t+h] = S.vmul(S.vsub(v, dots[h], full), step, full)
                S.vmula(dots[2+h], deltas[2*t+h], diag, full)
                dots[h] = S.vmuls(dots[2+h], scale, full)
            sq = S.vadd(S.vmul(dots[0], dots[0], full), S.vmul(dots[1], dots[1], full), full)
            mean = S.vmuls(S.vdupv(S.vcadd(sq, full), full), T.float32(1./128), full)
            denom = S.vsqrt(S.vadds(mean, eps, full), full)
            for h in T.Unroll(2, explicit=True):
                w = S.vld(norm_w[h*64], "NORM")
                z = S.vcvt(S.vld(inputs[slot*128+8+t, h*64], "UNPK_B16"), "float32", full)
                gate = S.vdiv(one, S.vadd(one, S.vexp(S.vneg(z, full), full), full), full, precision="ftz_true")
                out = S.vmul(S.vmul(S.vdiv(dots[h], denom, full, precision="ftz_true"), w, full), gate, full)
                S.vsts(tile[t,h*64], S.vcvt(out,"bfloat16",full), full, "PK_B32")


@T.macro
def dense_conv(history, filters, acts, valid, base, span, filter_base):
    # Projected and history operands have the same BF16 representation.
    # Keep the tap weights in UB for the whole batch of this head.
    if valid:
        with T.SimdVF():
            full = S.pset(32,"PAT_ALL")
            one = S.vdup(T.float32(1.),"float32")
            for p in range(3):
                for half in range(2):
                    w0 = S.vld(filters[filter_base+p*4,half*64],"NORM")
                    w1 = S.vld(filters[filter_base+p*4+1,half*64],"NORM")
                    w2 = S.vld(filters[filter_base+p*4+2,half*64],"NORM")
                    w3 = S.vld(filters[filter_base+p*4+3,half*64],"NORM")
                    # Each 4-tap window retains the three shared samples.
                    # Keep the original pairwise FP32 summation and SiLU rounding.
                    x = S.alloc_local(3,"float32")
                    for i in T.Unroll(3,explicit=True):
                        x[i] = T.reinterpret(S.vshls(T.reinterpret(S.vld(history[base+p*9+i,half*64],"UNPK_B16"),"uint32x64"),16,full),"float32x64")
                    for t in range(span):
                        newest = T.reinterpret(S.vshls(T.reinterpret(S.vld(history[base+p*9+t+3,half*64],"UNPK_B16"),"uint32x64"),16,full),"float32x64")
                        a = S.vadd(S.vmul(x[0],w0,full),S.vmul(x[1],w1,full),full)
                        b = S.vadd(S.vmul(x[2],w2,full),S.vmul(newest,w3,full),full)
                        x[0] = x[1]
                        x[1] = x[2]
                        x[2] = newest
                        f = S.vadd(a,b,full)
                        den = S.vadd(one,S.vexp(S.vneg(f,full),full),full)
                        silu = S.vdiv(f,den,full, precision="ftz_true")
                        S.vsts(acts[p,t,half*64],S.vcvt(silu,"bfloat16",full),full,"PK_B32")
    else:
        with T.SimdVF():
            mask = S.pset(16,"PAT_VL128")
            zero = S.vdup(T.float32(0.),"float32")
            for p in range(3):
                for t in range(span):
                    S.vsts(acts[p,t,0],T.reinterpret(zero,"bfloat16x128"),mask,"NORM_B16")


@T.macro
def dense_decay(inputs, log_a, bias, g, beta, h, bound, base, span, bias_base):
    with T.SimdVF():
        full = S.pset(32,"PAT_ALL")
        one = S.vdup(T.float32(1.),"float32")
        rate = S.vneg(S.vexp(S.vld(log_a[h],"BRC_B32"),full),full)
        lower = S.vdup(bound,"float32")
        for t in range(span):
            for half in range(2):
                x = T.reinterpret(S.vshls(T.reinterpret(S.vld(inputs[base+32+t,half*64],"UNPK_B16"),"uint32x64"),16,full),"float32x64")
                f = S.vadd(x,S.vld(bias[bias_base+half*64],"NORM"),full)
                den = S.vadd(one,S.vexp(S.vmul(rate,f,full),full),full)
                S.vsts(g[t,half*64],S.vdiv(lower,den,full, precision="ftz_true"),full,"NORM_B32")
        # A single gather packs beta across time. The BF16 -> FP32
        # conversion consumes the even lanes. The two padding values
        # and the inactive S1 lanes must repeat the first physical row.
        lanes = S.pset(16,"PAT_ALL")
        row = S.vshrs(T.reinterpret(S.vci(0,"int16"),"uint16x128"),1,lanes)
        active = S.vcmps(row,T.uint16(span),lanes,"lt")
        safe = S.vsel(row,S.vdup(T.uint16(0),"uint16"),active)
        offsets = S.vadds(S.vshls(safe,7,lanes),T.Cast("uint16",h),lanes)
        src = S.vgather2(inputs[base+40,0],offsets,lanes)
        x = S.vcvt(src,"float32",full)
        den = S.vadd(one,S.vexp(S.vneg(x,full),full),full)
        eight = S.pset(32,"PAT_VL8")
        S.vsts(beta[0],S.vdiv(one,den,full, precision="ftz_true"),eight,"NORM_B32",extent=8)


def mega_kda_tp(bf16_input=True, *, batch=128, steps=6):
    """Build one shape. Preserve the original B128 S6 prequantized entry."""
    if (batch, steps) not in SUPPORTED_SHAPES:
        raise ValueError(f"Unsupported TP8 shape B{batch} S{steps}. Expected one of {SUPPORTED_SHAPES}")
    if not bf16_input and (batch, steps) != (128, 6):
        raise ValueError("Prequantized input is supported only for B128 S6")
    LOCAL = batch // 8 * steps * H
    SCALE_BASE = X_BASE + 8 * LOCAL
    PARTIAL_BASE = SCALE_BASE + 8 * LOCAL // 32
    ARENA_BYTES = arena_bytes(batch, steps)
    SEND = min(LOCAL // 56, 12288)
    STRIPE = 3072 if steps == 6 else min(LOCAL // 56, 2048)

    # S1 fits up to 128 requests in a tile. S6 always uses 32 x 6 rows.
    STEPS = steps
    single = steps == 1
    requests = min(batch, 128) if single else 32
    groups = batch // requests
    m = requests * steps
    total = batch * steps
    overlap = groups > 1
    # Pair 192-row tiles for the larger S6 batches. B128 additionally
    # permutes requests for quarter-wise ReduceScatter and keeps factors in UB.
    quarter_rs = (batch, steps) == (128, 6)
    burst = not single and batch >= 128
    fixed_rows = quarter_rs and bf16_input
    weight_hint = "NORMAL_LV" if burst else "NOTALLOC_KEEP"
    weight_hint_id = 1 if burst else 4
    depth = 2 if batch == 256 and not single else 3
    o_depth = 2 if quarter_rs else depth
    read_depth = 2
    waves = 1

    # Keep the accepted checkpoint in L2 until Cube reads it.
    ck_load = "NORMAL_LV" if quarter_rs else "NORMAL_FV"
    intermediate = "NORMAL_LV" if quarter_rs else "NOTALLOC_KEEP"
    ck_store = "NORMAL_LV" if quarter_rs else "NOTALLOC_KEEP"
    old_load = "NOTALLOC_KEEP" if quarter_rs else "NORMAL_FV"
    fused_fix = not single
    keep, update = 2, 3
    # With 32 sequences and 12 heads, eight units cover four requests
    # each for one three-head bundle. Keep this ownership in every phase.
    bundle = 3 if fused_fix else 1
    apairs = 2 if fused_fix else requests//2

    def aiv_head(pair):
        if fused_fix:
            return (pair//48)*3 + (pair%6)//2
        return pair//(requests//2)

    def aiv_row(core,pair,half):
        if fused_fix:
            return (core%8)*4 + (pair%2)*2 + half
        return pair%(requests//2)*2+half

    resident_a = not single
    aux_k = 128 if resident_a else 32
    # Split each K256 DMA into two K128 block-scaled MMADs.
    parts = 2
    k_tile = 128 * parts
    fragment_k = 128
    fragments = k_tile // fragment_k
    stripe_count = 4 * fragments
    lhs_type = "float8_e4m3fn"
    x_tiles = H // k_tile
    segment = N // parts
    o_start = waves
    workspace_n = 320 if quarter_rs else 336 if burst else 256

    def rank_row(row):
        if quarter_rs:
            return (row%32)//4*16 + row//32*4 + row%4
        return row

    @T.macro
    def quantize_and_send(local_x, scratch, offset, dst, size, capacity, local, p1, p2, p3, p4, p5, p6, p7):
        # UB holds capacity BF16 elements, then MXFP8 data and one scale per 32.
        data_at = 2 * capacity
        scales_at = 3 * capacity
        target = X_BASE + dst
        sc_target = SCALE_BASE + dst//32
        raw = T.view(scratch,(32768,),dtype="bfloat16")
        payload = T.view(scratch,(65536,),dtype="uint8")
        T.copy(local_x[offset:offset+size],raw[:size])
        event("MTE2_V")
        rows = T.view(raw,(256,128))
        q = T.make_tensor_from_addr(T.access_ptr(payload[data_at],"rw",extent=capacity),(capacity//128,128),"float8_e4m3fn",storage_scope="shared")
        scales = T.make_tensor_from_addr(T.access_ptr(payload[scales_at],"rw",extent=capacity//32),(capacity//128,),"uint32",storage_scope="shared")
        quantize_rows(rows,q,scales,0,size//128)
        event("V_MTE3")
        T.copy(payload[data_at:data_at+size],local[target:target+size],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[data_at:data_at+size],p1[target:target+size],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[data_at:data_at+size],p2[target:target+size],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[data_at:data_at+size],p3[target:target+size],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[data_at:data_at+size],p4[target:target+size],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[data_at:data_at+size],p5[target:target+size],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[data_at:data_at+size],p6[target:target+size],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[data_at:data_at+size],p7[target:target+size],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[scales_at:scales_at+size//32],local[sc_target:sc_target+size//32],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[scales_at:scales_at+size//32],p1[sc_target:sc_target+size//32],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[scales_at:scales_at+size//32],p2[sc_target:sc_target+size//32],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[scales_at:scales_at+size//32],p3[sc_target:sc_target+size//32],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[scales_at:scales_at+size//32],p4[sc_target:sc_target+size//32],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[scales_at:scales_at+size//32],p5[sc_target:sc_target+size//32],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[scales_at:scales_at+size//32],p6[sc_target:sc_target+size//32],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[scales_at:scales_at+size//32],p7[sc_target:sc_target+size//32],l2_cache_ctrl="NORMAL_LV")

    @T.macro
    def gather_wide(local_x, scratch, worker, rank, half, size, local, p1, p2, p3, p4, p5, p6, p7):
        if quarter_rs:
            # Send whole rows. A block never crosses a 24-row rank quarter.
            start = worker*size
            offset = half*(LOCAL//2) + start
            dst = (half*16+rank)* (LOCAL//4) + start + (start//(LOCAL//4))*7*(LOCAL//4)
        else:
            offset = (half*56+worker)*size
            dst = rank*LOCAL + offset
        quantize_and_send(local_x, scratch, offset, dst, size, 21504, local, p1, p2, p3, p4, p5, p6, p7)

    @T.macro
    def gather_k_slice(local_x, scratch, worker, rank, phase, local, p1, p2, p3, p4, p5, p6, p7):
        # The first projection can start with the first eight K tiles.
        # Each of 48 workers sends a contiguous slice of one 7168-wide row.
        half = 0
        start = worker*H+phase*2048
        size = 2048+phase*3072
        offset = start
        dst = (half*16+rank)* (LOCAL//4) + start + (start//(LOCAL//4))*7*(LOCAL//4)
        quantize_and_send(local_x, scratch, offset, dst, size, 6144, local, p1, p2, p3, p4, p5, p6, p7)

    @T.macro
    def gather_bf16(local_x, scratch, worker, rank, half, local, p1, p2, p3, p4, p5, p6, p7):
        # For each 168 KiB quarter, eight workers send 6 KiB each and
        # 24 workers send 5 KiB each. All scale DMAs stay 32B aligned.
        start = (worker//32)*(LOCAL//4) + (worker%32)*5120 + T.min(worker%32,8)*1024
        size = T.if_then_else(worker%32<8,6144,5120)
        offset = half*(LOCAL//2) + start
        dst = (half*16+rank)* (LOCAL//4) + start + (start//(LOCAL//4))*7*(LOCAL//4)
        quantize_and_send(local_x, scratch, offset, dst, size, 6144, local, p1, p2, p3, p4, p5, p6, p7)

    @T.macro
    def gather_prequantized(local_x, local_sc, scratch, worker, rank, half, local, p1, p2, p3, p4, p5, p6, p7):
        # One read per input stripe, eight independent writes, including self.
        payload = T.view(scratch, (65536,), dtype="uint8")
        offset = half*(LOCAL//2) + worker*5376
        target = X_BASE + (half*16+rank+worker//32*8)*(LOCAL//4) + worker%32*5376
        sc_start = half*(LOCAL//64) + worker*672
        sc_target = SCALE_BASE + (half*16+rank+worker//8*8)*(LOCAL//128) + worker%8*672
        T.copy(local_x[offset:offset+5376],payload[:5376])
        if worker < 16:
            T.copy(local_sc[sc_start:sc_start+672],payload[5376:6048])
        event("MTE2_MTE3")
        T.copy(payload[:5376],local[target:target+5376],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[:5376],p1[target:target+5376],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[:5376],p2[target:target+5376],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[:5376],p3[target:target+5376],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[:5376],p4[target:target+5376],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[:5376],p5[target:target+5376],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[:5376],p6[target:target+5376],l2_cache_ctrl="NORMAL_LV")
        T.copy(payload[:5376],p7[target:target+5376],l2_cache_ctrl="NORMAL_LV")
        if worker < 16:
            T.copy(payload[5376:6048],local[sc_target:sc_target+672],l2_cache_ctrl="NORMAL_LV")
            T.copy(payload[5376:6048],p1[sc_target:sc_target+672],l2_cache_ctrl="NORMAL_LV")
            T.copy(payload[5376:6048],p2[sc_target:sc_target+672],l2_cache_ctrl="NORMAL_LV")
            T.copy(payload[5376:6048],p3[sc_target:sc_target+672],l2_cache_ctrl="NORMAL_LV")
            T.copy(payload[5376:6048],p4[sc_target:sc_target+672],l2_cache_ctrl="NORMAL_LV")
            T.copy(payload[5376:6048],p5[sc_target:sc_target+672],l2_cache_ctrl="NORMAL_LV")
            T.copy(payload[5376:6048],p6[sc_target:sc_target+672],l2_cache_ctrl="NORMAL_LV")
            T.copy(payload[5376:6048],p7[sc_target:sc_target+672],l2_cache_ctrl="NORMAL_LV")

    @T.macro
    def rendezvous(worker, rank, phase, flags, ones, scratch, addresses, published=False):
        # Separate inbox lines per sender and phase. The opposite phase must
        # complete before a sender can reuse its line on the next graph replay.
        if not published:
            T.ascend_sync_inter_arrive("PIPE_MTE3", 14)
            T.ascend_sync_inter_wait("PIPE_S", 14)
        if worker < 8:
            stamp = T.view(scratch, (16384,), dtype="uint32")
            dst = phase*128 + rank*16
            src = phase*128 + worker*16
            event("S_MTE2")
            T.copy(ones[:],stamp[:8])
            event("MTE2_MTE3")
            inbox = T.make_tensor_from_addr(addresses[worker], (ARENA_BYTES//4,), "uint32")
            T.copy(stamp[:8],inbox[dst:dst+8],l2_cache_ctrl="NOTALLOC_CLEAN")
            event("MTE3_S")
            spins = T.alloc_var("int32", init=0)
            while T.call_extern("uint32","asc_load_dev",T.access_ptr(flags[src],"r",extent=1)) == 0 and spins < 1000000:
                spins += 1
            if spins == 1000000:
                T.evaluate(T.call_extern("void","asc_store_dev",T.access_ptr(flags[src+8],"w",extent=1),T.uint32(1)))
            T.evaluate(T.call_extern("void","asc_store_dev",T.access_ptr(flags[src],"w",extent=1),T.uint32(0)))
        # PIPE_S cannot issue SET_CROSS_CORE. Transfer ownership to MTE3.
        event("S_MTE3")
        T.ascend_sync_inter_arrive("PIPE_MTE3", 14)
        T.ascend_sync_inter_wait("PIPE_S", 14)
        event("S_MTE2")

    @T.macro
    def read_partials(recv, src, tag, local, p1, p2, p3, p4, p5, p6, p7):
        T.copy(T.view(local,(ARENA_BYTES//2,),dtype="bfloat16")[src:src+STRIPE],recv[0,:STRIPE],l2_cache_ctrl="NOTALLOC_CLEAN")
        T.copy(T.view(p1,(ARENA_BYTES//2,),dtype="bfloat16")[src:src+STRIPE],recv[1,:STRIPE],l2_cache_ctrl="NOTALLOC_CLEAN")
        T.copy(T.view(p2,(ARENA_BYTES//2,),dtype="bfloat16")[src:src+STRIPE],recv[2,:STRIPE],l2_cache_ctrl="NOTALLOC_CLEAN")
        T.copy(T.view(p3,(ARENA_BYTES//2,),dtype="bfloat16")[src:src+STRIPE],recv[3,:STRIPE],l2_cache_ctrl="NOTALLOC_CLEAN")
        T.copy(T.view(p4,(ARENA_BYTES//2,),dtype="bfloat16")[src:src+STRIPE],recv[4,:STRIPE],l2_cache_ctrl="NOTALLOC_CLEAN")
        T.copy(T.view(p5,(ARENA_BYTES//2,),dtype="bfloat16")[src:src+STRIPE],recv[5,:STRIPE],l2_cache_ctrl="NOTALLOC_CLEAN")
        T.copy(T.view(p6,(ARENA_BYTES//2,),dtype="bfloat16")[src:src+STRIPE],recv[6,:STRIPE],l2_cache_ctrl="NOTALLOC_CLEAN")
        T.copy(T.view(p7,(ARENA_BYTES//2,),dtype="bfloat16")[src:src+STRIPE],recv[7,:STRIPE],l2_cache_ctrl="NOTALLOC_CLEAN")
        T.ascend_set_flag("MTE2_V",tag)

    @T.macro
    def reduce_chunk(recv, result, offset, tag):
        T.ascend_wait_flag("MTE2_V",tag)
        with T.SimdVF():
            mask = S.pset(32,"PAT_ALL")
            for j in range(STRIPE//64):
                v0 = S.vcvt(S.vld(recv[0,j*64],"UNPK_B16"),"float32",mask)
                v1 = S.vcvt(S.vld(recv[1,j*64],"UNPK_B16"),"float32",mask)
                v2 = S.vcvt(S.vld(recv[2,j*64],"UNPK_B16"),"float32",mask)
                v3 = S.vcvt(S.vld(recv[3,j*64],"UNPK_B16"),"float32",mask)
                v4 = S.vcvt(S.vld(recv[4,j*64],"UNPK_B16"),"float32",mask)
                v5 = S.vcvt(S.vld(recv[5,j*64],"UNPK_B16"),"float32",mask)
                v6 = S.vcvt(S.vld(recv[6,j*64],"UNPK_B16"),"float32",mask)
                v7 = S.vcvt(S.vld(recv[7,j*64],"UNPK_B16"),"float32",mask)
                s1 = S.vadd(v0, v1, mask)
                s2 = S.vadd(s1, v2, mask)
                s3 = S.vadd(s2, v3, mask)
                s4 = S.vadd(s3, v4, mask)
                s5 = S.vadd(s4, v5, mask)
                s6 = S.vadd(s5, v6, mask)
                s7 = S.vadd(s6, v7, mask)
                S.vsts(result[offset+j*64],S.vcvt(s7,"bfloat16",mask),mask,"PK_B32")

    @T.macro
    def scatter(out, scratch, result, worker, rank, quarter, local, p1, p2, p3, p4, p5, p6, p7):
        a = T.view(scratch, (8,4096))
        row = (worker-8)*3072
        src = PARTIAL_BASE//2 + (quarter*8+rank)*(LOCAL//4) + row
        dst = quarter*(LOCAL//4) + row
        read_partials(a, src, 0, local, p1, p2, p3, p4, p5, p6, p7)
        reduce_chunk(a, result, 0, 0)
        event("V_MTE3")
        T.copy(result[:3072],out[dst:dst+3072])

    @T.macro
    def acquire(output=False):
        T.ascend_set_flag("M_MTE1",0)
        T.ascend_set_flag("M_MTE1",1)
        for slot_id in T.Unroll(o_depth if output else depth,explicit=True):
            T.ascend_set_flag("MTE1_MTE2",slot_id)

    @T.macro
    def drain(output=False):
        T.ascend_wait_flag("M_MTE1",0)
        T.ascend_wait_flag("M_MTE1",1)
        for slot_id in T.Unroll(o_depth if output else depth,explicit=True):
            T.ascend_wait_flag("MTE1_MTE2",slot_id)

    @T.macro
    def consume(i, a, b, sa, sb, a0, b0, sa0, sb0, acc):
        T.ascend_wait_flag("M_MTE1",i%2)
        T.copy(a,a0)
        T.copy(sa,sa0)
        T.copy(b,b0)
        T.copy(sb,sb0)
        event("MTE1_M")
        T.gemm_blockscaled(a0,b0,acc,sa0,sb0,transpose_B=True,clear_accum=i==0)
        T.ascend_set_flag("M_MTE1",i%2)

    scale_pitch = 128

    @T.macro
    def load_output_scales(sc, sf, head, first, count, dst):
        # Treat each head as a [m,2] DN matrix of uint16 scale pairs.
        # The matrix stride in GM is measured in bytes. In L1 each
        # following matrix starts two 32-byte blocks later in every C0.
        T.evaluate(T.call_intrin("void","tirx.call_extern","asc_set_gm2l1_nz_para",
            count,1,scale_pitch,2))
        T.evaluate(T.call_intrin("void","tirx.call_extern","copy_gm_to_cbuf_multi_dn2nz",
            T.access_ptr(sf[0,dst],"w",extent=((m//16-1)*scale_pitch+2*count)*16),
            T.access_ptr(sc[head,first,0],"r",extent=((count-1)*total+m)*2),
            0,T.uint64(4),T.uint8(0),2,m,T.uint64(4*total),False))

    @T.macro
    def stream_weight(rhs, row, n, k, nz, w, raw_w, dst=0):
        if nz != 0:
            # The GM operand is already FRACTAL_NZ. Each burst spans N
            # contiguous 32-byte stripes. The L1 slot has workspace_n rows
            # even if the live N is only 96, 128, or 224.
            T.evaluate(T.call_intrin("void","tirx.call_extern","copy_gm_to_cbuf_align_v2",
                T.access_ptr(raw_w[k%depth,0,dst,0],"w",extent=((stripe_count-1)*workspace_n+n)*(32)),
                T.access_ptr(T.view(rhs,(rhs.shape[1]//(32),rhs.shape[0],32),dtype="uint8")[k*stripe_count,row,0],"r",extent=((stripe_count-1)*rhs.shape[0]+n)*(32)),
                0,stripe_count,n*32,0,0,False,T.uint8(weight_hint_id),T.uint64(rhs.shape[0]*32),workspace_n*32))
        else:
            T.copy(rhs[row:row+n,k*k_tile:(k+1)*k_tile],w[k%depth,dst:dst+n,:],l2_cache_ctrl=weight_hint)

    @T.macro
    def linear(x, x_scale, rhs, sf, row, n, nz, lhs, w, raw_w, ws, a0, b0, sa0, sb0, acc, offset=0, extra=None, extra_sf=None, edge=None, edge_sf=None, edge_nz=0):
        cols = (208 if n==12 else 192) if quarter_rs else 16 if n==12 else 128
        edge_start = 4480 if n==12 else 4544
        T.copy(sf[row:row+n,:],ws[:n,:112],l2_cache_ctrl=weight_hint)
        if quarter_rs and n==12:
            # One X read and one 144-column MMAD per K step. The
            # leading 16 columns are padded Beta, followed by Fa.
            T.copy(extra_sf,ws[16:144,:112],l2_cache_ctrl=weight_hint)
        if quarter_rs:
            T.copy(edge_sf[edge_start:edge_start+64,:],ws[cols-64:cols,:112],l2_cache_ctrl=weight_hint)
        if quarter_rs:
            # An incomplete panel has one fixed set of padded rows.
            # Clear each input slot once before it receives its first K.
            active_x = T.int32(m) if fixed_rows else T.min(m,T.max(x.shape[0]-offset,0))
            if active_x<m:
                for bank in T.Unroll(depth,explicit=True):
                    T.clear(lhs[bank,:,:])
                T.ascend_pipe_barrier("PIPE_MTE2")
        acquire()
        for k in T.serial(x_tiles+depth-1):
            if k<x_tiles:
                T.ascend_wait_flag("MTE1_MTE2",k%depth)
                if quarter_rs:
                    if active_x>0:
                        T.copy(x[offset:offset+active_x,k*k_tile:(k+1)*k_tile],lhs[k%depth,:active_x,:])
                else:
                    T.copy(x[offset:offset+m,k*k_tile:(k+1)*k_tile],lhs[k%depth,:,:])
                stream_weight(rhs,row,n,k,nz,w,raw_w)
                if quarter_rs and n==12:
                    stream_weight(extra,0,128,k,nz,w,raw_w,16)
                if quarter_rs:
                    stream_weight(edge,edge_start,64,k,edge_nz,w,raw_w,cols-64)
                T.ascend_set_flag("MTE2_MTE1",k%depth)
            if k>=depth-1:
                tile_id = k-(depth-1)
                T.ascend_wait_flag("MTE2_MTE1",tile_id%depth)
                for frag in T.serial(fragments):
                    i = tile_id*fragments+frag
                    consume(i,lhs[tile_id%depth,:,frag*fragment_k:(frag+1)*fragment_k],
                            w[tile_id%depth,:cols,frag*fragment_k:(frag+1)*fragment_k],
                            x_scale[:,i*2:i*2+2],ws[:cols,i*2:i*2+2],
                            a0[i%2,:,:],b0[i%2,:cols,:],sa0[i%2,:,:],sb0[i%2,:cols,:],acc[:,:cols])
                T.ascend_set_flag("MTE1_MTE2",tile_id%depth)
        drain()

    @T.macro
    def publish_value(acts,projected,first,active,h):
        if burst:
            T.copy(acts[2,:active,:],T.view(projected,(total,5*N*D))[first:first+active,(2*N+h)*D:(2*N+h+1)*D],l2_cache_ctrl=intermediate)
        else:
            T.copy(acts[2,:active,:],projected[h,2,first:first+active,:],l2_cache_ctrl=intermediate)

    @T.macro
    def dual_rows(x, sx, rhs, sw, start, nz, xs, joint, raw, ws,
                  a0,b0,sa0,sb0,wide_acc,offset):
        # Eight NZ stripes per slot. The 384 X rows and 160 W rows
        # share one C1 stride, so neither changes the DMA setup.
        T.copy(sw[start:start+160,:],ws[:,:112],l2_cache_ctrl=weight_hint)
        active_x = T.int32(2*m) if fixed_rows else T.min(2*m,T.max(x.shape[0]-offset,0))
        if active_x<2*m:
            for bank in T.Unroll(3,explicit=True):
                T.clear(joint[bank,:,:])
            T.ascend_pipe_barrier("PIPE_MTE2")
        acquire()
        for k in T.serial(x_tiles+2):
            if k<x_tiles:
                T.ascend_wait_flag("MTE1_MTE2",k%3)
                if fixed_rows and offset==0 and k==8:
                    wait_pair("PIPE_MTE2",6)
                # Each scale half is live for eight K256 loads. Waiting for
                # the K-3 slot retires every reader of the K-16 half.
                if k%8==0:
                    if k==24:
                        T.copy(sx[offset:offset+2*m,96:112],xs[:,32:48])
                    else:
                        dst = k%16*4
                        T.copy(sx[offset:offset+2*m,k*4:k*4+32],xs[:,dst:dst+32])
                    T.evaluate(T.call_intrin("void","tirx.call_extern","asc_set_gm2l1_nz_para",1,1,544,0))
                if nz!=0:
                    T.evaluate(T.call_intrin("void","tirx.call_extern","copy_gm_to_cbuf_align_v2",
                        T.access_ptr(raw[k%3,0,384,0],"w",extent=(7*544+160)*32),
                        T.access_ptr(T.view(rhs,(H//32,3*N*D,32),dtype="uint8")[k*stripe_count,start,0],
                                     "r",extent=((stripe_count-1)*3*N*D+160)*32),
                        0,stripe_count,160*32,0,0,False,T.uint8(weight_hint_id),T.uint64(3*N*D*32),544*32))
                else:
                    T.evaluate(T.call_intrin("void","tirx.call_extern","copy_gm_to_cbuf_multi_nd2nz",
                        T.access_ptr(raw[k%3,0,384,0],"w",extent=(7*544+160)*32),
                        T.access_ptr(T.view(rhs,(3*N*D,H),dtype="uint8")[start,k*k_tile],"r",extent=159*H+k_tile),
                        0,T.uint64(H),T.uint8(weight_hint_id),160,k_tile,T.uint64(0),False))
                if active_x>0:
                    T.evaluate(T.call_intrin("void","tirx.call_extern","copy_gm_to_cbuf_multi_nd2nz",
                        T.access_ptr(raw[k%3,0,0,0],"w",extent=(7*544+384)*32),
                        T.access_ptr(T.view(x,(x.shape[0],H),dtype="uint8")[offset,k*k_tile],"r",
                                     extent=(active_x-1)*H+k_tile),
                        0,T.uint64(H),T.uint8(0),active_x,k_tile,T.uint64(0),False))
                T.ascend_set_flag("MTE2_MTE1",k%3)
            if k>=2:
                block = k-2
                T.ascend_wait_flag("MTE2_MTE1",block%3)
                for frag in T.serial(4):
                    i = block*4+frag
                    consume(i,joint[block%3,:384,frag*64:frag*64+64],
                            joint[block%3,384:,frag*64:frag*64+64],
                            xs[:,i%64:i%64+1],ws[:,i:i+1],
                            a0[i%2,:,:],b0[i%2,:,:],sa0[i%2,:,:],sb0[i%2,:,:],wide_acc)
                T.ascend_set_flag("MTE1_MTE2",block%3)
        drain()

    @T.macro
    def project_shard(x, xs, rhs, sw, start, count, nz, lhs, w, raw_w, ws,
                      a0,b0,sa0,sb0,wide_acc,offset):
        # Each of the two independent row groups assigns all 288 groups
        # of 16 columns to 14 cubes. Share one X load across 320/336
        # columns. Two disjoint MMADs fit in the normal 32 KiB B banks.
        T.copy(sw[start:start+count,:],ws[:count,:112],l2_cache_ctrl=weight_hint)
        if quarter_rs:
            # An incomplete panel has one fixed set of padded rows.
            # Clear each input slot once before it receives its first K.
            active_x = T.int32(m) if fixed_rows else T.min(m,T.max(x.shape[0]-offset,0))
            if active_x<m:
                for bank in T.Unroll(depth,explicit=True):
                    T.clear(lhs[bank,:,:])
                T.ascend_pipe_barrier("PIPE_MTE2")
        acquire()
        for k in T.serial(x_tiles+depth-1):
            if k<x_tiles:
                T.ascend_wait_flag("MTE1_MTE2",k%depth)
                if quarter_rs:
                    if active_x>0:
                        T.copy(x[offset:offset+active_x,k*k_tile:(k+1)*k_tile],lhs[k%depth,:active_x,:])
                else:
                    T.copy(x[offset:offset+m,k*k_tile:(k+1)*k_tile],lhs[k%depth,:,:])
                stream_weight(rhs,start,count,k,nz,w,raw_w)
                T.ascend_set_flag("MTE2_MTE1",k%depth)
            if k>=depth-1:
                slot = k-(depth-1)
                T.ascend_wait_flag("MTE2_MTE1",slot%depth)
                for frag in T.serial(2):
                    i = slot*2+frag
                    T.ascend_wait_flag("M_MTE1",0)
                    T.copy(lhs[slot%depth,:,frag*128:frag*128+128],a0[i%2,:,:])
                    T.copy(xs[:,i*2:i*2+2],sa0[i%2,:,:])
                    T.copy(w[slot%depth,:160,frag*128:frag*128+128],b0[0,:160,:])
                    T.copy(ws[:160,i*2:i*2+2],sb0[0,:160,:])
                    event("MTE1_M")
                    T.gemm_blockscaled(a0[i%2,:,:],b0[0,:160,:],wide_acc[:,:160],
                                       sa0[i%2,:,:],sb0[0,:160,:],transpose_B=True,clear_accum=i==0)
                    T.ascend_set_flag("M_MTE1",0)
                    T.ascend_wait_flag("M_MTE1",1)
                    T.copy(w[slot%depth,160:count,frag*128:frag*128+128],b0[1,:count-160,:])
                    T.copy(ws[160:count,i*2:i*2+2],sb0[1,:count-160,:])
                    event("MTE1_M")
                    dst = T.make_tensor_from_addr(T.access_ptr(wide_acc[0,160],"rw",extent=m*(count-160)),
                                                  (m,count-160),"float32",storage_scope="shared.l0c")
                    T.annotate_layout({dst:make_ascend_l0c_layout(dst)})
                    T.gemm_blockscaled(a0[i%2,:,:],b0[1,:count-160,:],dst,
                                       sa0[i%2,:,:],sb0[1,:count-160,:],transpose_B=True,clear_accum=i==0)
                    T.ascend_set_flag("M_MTE1",1)
                T.ascend_set_flag("MTE1_MTE2",slot%depth)
        drain()

    @T.macro
    def project_pair(x,x_scale,rhs,sf,row,nz,lhs,w,raw_w,ws,a0,b0,sa0,sb0,acc,offset=0):
        """Two adjacent heads of one projection share both X and its scales."""
        T.copy(sf[row:row+256,:],ws[:256,:112],l2_cache_ctrl=weight_hint)
        acquire()
        for k in T.serial(x_tiles+depth-1):
            if k<x_tiles:
                T.ascend_wait_flag("MTE1_MTE2",k%depth)
                T.copy(x[offset:offset+m,k*k_tile:(k+1)*k_tile],lhs[k%depth,:,:])
                stream_weight(rhs,row,256,k,nz,w,raw_w)
                T.ascend_set_flag("MTE2_MTE1",k%depth)
            if k>=depth-1:
                tile_id = k-(depth-1)
                T.ascend_wait_flag("MTE2_MTE1",tile_id%depth)
                for frag in T.serial(fragments):
                    i = tile_id*fragments+frag
                    consume(i,lhs[tile_id%depth,:,frag*128:(frag+1)*128],
                            w[tile_id%depth,:256,frag*128:(frag+1)*128],
                            x_scale[:,i*2:i*2+2],ws[:256,i*2:i*2+2],
                            a0[i%2,:,:],b0[i%2,:,:],sa0[i%2,:,:],sb0[i%2,:,:],acc)
                T.ascend_set_flag("MTE1_MTE2",tile_id%depth)
        drain()

    @T.macro
    def rank_in_l1(fa,acc,first=0):
        # Native FIX, FP32 -> BF16 (mode 16). The two strides count
        # BF16 elements and FP32 rows respectively. Keep NZ in L1.
        # FIX reads the left half of acc after M, then MTE1 owns fa.
        T.evaluate(T.call_intrin("void","tirx.call_extern","copy_matrix_cc_to_cbuf",
            T.access_ptr(fa[0,0],"w",extent=m*128),
            T.access_ptr(acc[0,first],"r",extent=m*128),
            0,128,m,m*16,m,0,0,0,16,0,False,False,0,0,
            False,False,False,False,False,False,False,False,False))
        event("FIX_MTE1")

    @T.macro
    def project_b_panel(weights,start,heads,out,part,is_nz,fa,w,a0,b0,acc,offset=0):
        # Fa/Ga are immutable after the auxiliary FIX. Keep one A tile in
        # L1 for the complete panel. Either weight slot may be refilled
        # after its last L0 load; FIX owns each accumulator until M waits.
        for slot in T.Unroll(2,explicit=True):
            T.ascend_set_flag("MTE1_MTE2",slot)
            T.ascend_set_flag("FIX_M",slot)
        for j in T.serial(heads+1):
            if j<heads:
                h = start+j
                T.ascend_wait_flag("MTE1_MTE2",j%2)
                if is_nz!=0:
                    T.copy(T.view(weights,(8,N*128,16))[:,h*128:h*128+128,:],
                           T.view(w,(3,8,128,16))[j%2,:,:,:])
                else:
                    T.copy(weights[h*128:h*128+128,:],w[j%2,:,:])
                T.ascend_set_flag("MTE2_MTE1",j%2)
            if j>0:
                pos = (j-1)%2
                T.ascend_wait_flag("MTE2_MTE1",pos)
                T.ascend_wait_flag("FIX_M",pos)
                for u in T.serial(128//aux_k):
                    if not resident_a:
                        T.copy(fa[:,u*aux_k:u*aux_k+aux_k],a0)
                    T.copy(w[pos,:,u*aux_k:u*aux_k+aux_k],b0)
                    event("MTE1_M")
                    T.gemm(a0,b0,acc[pos,:,:],transpose_B=True,clear_accum=u==0)
                    event("M_MTE1")
                T.ascend_set_flag("MTE1_MTE2",pos)
                event("M_FIX")
                if burst:
                    col = (part*N+start+j-1)*D
                    T.copy(acc[pos,:,:],T.view(out,(total,5*N*D))[offset:offset+m,col:col+D])
                else:
                    T.copy(acc[pos,:,:],out[start+j-1,part,offset:offset+m,:])
                T.ascend_set_flag("FIX_M",pos)
        for slot in T.Unroll(2,explicit=True):
            T.ascend_wait_flag("MTE1_MTE2",slot)
            T.ascend_wait_flag("FIX_M",slot)

    def window(req, loc, loc_n, lw, tokens, packed2d):
        # Offsets remain device values. In 3D only the difference is used.
        begin = T.if_then_else(req<loc_n,loc[req*lw],0)
        end = T.if_then_else(req<loc_n,loc[(req+1)*lw],0)
        first = T.if_then_else(packed2d!=0,T.max(0,T.min(tokens,begin)),req*STEPS)
        steps = T.if_then_else(loc_n<0,STEPS,T.max(0,T.min(STEPS,end-begin)))
        active = T.min(steps,tokens-first)
        count = T.if_then_else(packed2d!=0,active,STEPS)
        # In the B128 S6 static graph padding is encoded by slot -1.
        # Every physical row keeps its six-token pitch, including holes.
        return (req*6, T.int32(6), T.int32(6)) if fixed_rows else (first, active, count)

    @T.macro
    def publish_panel(tile, panel_q, words, stripes, pairs, staged, sc, h, first, count, alg, pipeline, group):
        if pipeline:
            T.ascend_wait_flag("MTE3_V",3)
        T.ascend_pipe_barrier("PIPE_V")
        quantize_rows(tile,panel_q,words,alg,6 if quarter_rs else 8)
        event("V_MTE3")
        if count>0:
            for stripe in T.serial(4):
                T.copy(stripes[:count,stripe*32:stripe*32+32],staged[group*N+h,stripe,first-group*m:first-group*m+count,:],l2_cache_ctrl=intermediate)
            T.copy(pairs[:count,:],sc[h,first:first+count,:],l2_cache_ctrl=intermediate)
        if pipeline:
            T.ascend_set_flag("MTE3_V",3)
        else:
            event("MTE3_V")
            event("V_MTE2")

    @T.macro
    def ready(panel):
        # All 64 AIVs publish nonoverlapping rows. The paired completion is
        # sent after the global rendezvous, including for all-empty requests.
        T.ascend_pipe_barrier("PIPE_MTE3")
        T.ascend_sync_inter_arrive("PIPE_MTE3",panel+(8 if burst else 7))
        T.ascend_sync_inter_wait("PIPE_S",panel+(8 if burst else 7))
        event("S_MTE3")
        T.ascend_cross_core_set_flag(4,"PIPE_MTE3",panel+(4 if burst else 3))

    @T.macro
    def restore_active(accepted,pre_state,pre_ring,pre_g,pre_beta,current,reduced,uv,coefficients):
        if accepted==1:
            replay_one(pre_state,pre_ring,pre_g,pre_beta,current)
        elif accepted==2:
            replay_six(pre_state,pre_ring,pre_g,pre_beta,current,reduced,uv,coefficients,2)
        elif accepted==3:
            replay_three(pre_state,pre_ring,pre_g,pre_beta,current,reduced,uv,coefficients)
        elif accepted==4:
            replay_six(pre_state,pre_ring,pre_g,pre_beta,current,reduced,uv,coefficients,4)
        elif accepted==5:
            replay_six(pre_state,pre_ring,pre_g,pre_beta,current,reduced,uv,coefficients,5)
        else:
            replay_six(pre_state,pre_ring,pre_g,pre_beta,current,reduced,uv,coefficients,6)

    @T.prim_func
    def mega_kda_tp8(
        rank: T.int32,
        local_x: T.Tensor((LOCAL,), "bfloat16" if bf16_input else "uint8"),
        # Only the original B128 S6 ABI has a scale argument.
        local_sc: T.Tensor((LOCAL//32,), "uint8") if quarter_rs else T.int32,
        local_out: T.Tensor((LOCAL,), "bfloat16"),
        ones: T.Tensor((8,), "uint32"),
        flags: T.Tensor((384,), "uint32"),
        addresses: T.Tensor((8,), "int64"),
        x8_ptr: T.handle, sx_ptr: T.handle, out_ptr: T.handle, loc_ptr: T.handle,
        tokens: T.int32, loc_n: T.int32, lw: T.int32, packed2d: T.int32,
        wqkv: T.Tensor((3*N*D,H),lhs_type),
        wfa: T.Tensor((128,H),lhs_type),
        wga: T.Tensor((128,H),lhs_type),
        wb: T.Tensor((16,H),lhs_type),
        wfb: T.Tensor((N*D,128),"bfloat16"),
        wgb: T.Tensor((N*D,128),"bfloat16"),
        wo: T.Tensor((H,N*D),lhs_type),
        sqkv: T.Tensor((3*N*D,H//64),"uint16"),
        sfa: T.Tensor((128,H//64),"uint16"),
        sga: T.Tensor((128,H//64),"uint16"),
        sbeta: T.Tensor((N,H//64),"uint16"),
        so: T.Tensor((H,N*2),"uint16"),
        mid: T.Tensor((3,total,128),"bfloat16"),
        projected: T.Tensor((N,5,total,128),"bfloat16"),
        staged: T.Tensor((groups*N,4,m,32),"uint8"),
        sc: T.Tensor((N,total,2),"uint16"),
        kq: T.Tensor((N,batch,32,128),"bfloat16"),
        # B128 S6 keeps the factors in UB and retains this argument for compatibility.
        factors_gm: T.Tensor((N,batch,6,16),"float32"),
        h0_ptr: T.handle, filter_ptr: T.handle, filter32_ptr: T.handle, conv_ptr: T.handle,
        log_ptr: T.handle, bias_ptr: T.handle, norm_ptr: T.handle,
        log16_ptr: T.handle, bias16_ptr: T.handle, norm16_ptr: T.handle,
        state_ptr: T.handle, initial16_ptr: T.handle, value_ptr: T.handle, key_ptr: T.handle,
        g_ptr: T.handle, rb_ptr: T.handle, conv_id: T.handle, slot_id: T.handle,
        init_id: T.handle, conv_acc: T.handle, acc_id: T.handle, ring_id: T.handle,
        track_id: T.handle, step_id: T.handle,
        mode: T.int32, pad: T.int32, pool_size: T.int32, nstate: T.int32, ninit: T.int32,
        nring: T.int32, length: T.int32, clen: T.int32, slen: T.int32,
        ci_n: T.int32, si_n: T.int32, ii_n: T.int32, ca_n: T.int32,
        ac_n: T.int32, ri_n: T.int32, tr_n: T.int32,
        cw: T.int32, sw: T.int32, iw: T.int32, caw: T.int32, aw: T.int32,
        rw: T.int32, tw: T.int32, pw: T.int32,
        cs: T.int64, ss: T.int64, st: T.int64, ins: T.int64, vs: T.int64,
        ks: T.int64, gs: T.int64, bs: T.int64,
        scale: T.float32, lower_bound: T.float32, eps: T.float32, alg: T.int32,
        main_nz: T.int32, fb_nz: T.int32, ga_nz: T.int32, gb_nz: T.int32,
        aux_flags: T.int32, filter_layout: T.int32, filter_stride: T.int64,
    ):
        x8 = T.match_buffer(x8_ptr,(tokens,H),"float8_e4m3fn")
        sx = T.match_buffer(sx_ptr,(tokens,H//64),"uint16")
        y_out = T.match_buffer(out_ptr,(tokens,H),"bfloat16")
        loc = T.match_buffer(loc_ptr,(T.max(loc_n+1,1)*lw,),"int32")
        span = T.if_then_else(filter_layout==1,12,3)*filter_stride
        wconv = T.match_buffer(filter_ptr,(span,),"bfloat16")
        wconv32 = T.match_buffer(filter32_ptr,(span,),"float32")
        conv = T.match_buffer(conv_ptr,(pool_size,clen,3*N*D),"bfloat16",strides=(cs,3*N*D,1))
        alog = T.match_buffer(log_ptr,(N,),"float32")
        dt = T.match_buffer(bias_ptr,(N*D,),"float32")
        norm = T.match_buffer(norm_ptr,(D,),"float32")
        alog16 = T.match_buffer(log16_ptr,(N,),"bfloat16")
        dt16 = T.match_buffer(bias16_ptr,(N*D,),"bfloat16")
        norm16 = T.match_buffer(norm16_ptr,(D,),"bfloat16")
        state = T.match_buffer(state_ptr,(nstate,slen,N,16384),"bfloat16",strides=(ss,st,16384,1))
        h0 = T.match_buffer(h0_ptr,(nstate,N//bundle,128*bundle,128),"bfloat16",strides=(ss,16384*bundle,128,1))
        initial16 = T.match_buffer(initial16_ptr,(ninit,N,16384),"bfloat16",strides=(ins,16384,1))
        values = T.match_buffer(value_ptr,(nring,N,length,128),"bfloat16",strides=(vs,length*128,128,1))
        keys = T.match_buffer(key_ptr,(nring,N,length,128),"bfloat16",strides=(ks,length*128,128,1))
        rates = T.match_buffer(g_ptr,(nring,N,length,128),"float32",strides=(gs,length*128,128,1))
        betas = T.match_buffer(rb_ptr,(nring,N,length),"float32",strides=(bs,length,1))
        conv_ids = T.match_buffer(conv_id,(T.max(ci_n,1)*cw,),"int32")
        slots = T.match_buffer(slot_id,(T.max(si_n,1)*sw,),"int32")
        init_ids = T.match_buffer(init_id,(T.max(ii_n,1)*iw,),"int32")
        conv_accepts = T.match_buffer(conv_acc,(T.max(ca_n,1)*caw,),"int32")
        accepts = T.match_buffer(acc_id,(T.max(ac_n,1)*aw,),"int32")
        rings = T.match_buffer(ring_id,(T.max(ri_n,1)*rw,),"int32")
        tracks = T.match_buffer(track_id,(T.max(tr_n,1)*tw,),"int32")
        track_steps = T.match_buffer(step_id,(T.max(tr_n,1)*pw,),"int32")
        with T.Kernel(BLOCKS) as bx:
            if quarter_rs:
                # In 16 KiB pages, projection W is [0,15), SW [15,20)
                # and X [20,29). SX has a separate 3-page allocation.
                # After projection drains, H0 and KQ can reuse W and X.
                # O reuses [0,22) for W and its scale, [22,28) for X.
                banks = T.alloc_l1((29,64,256),"float8_e4m3fn")
                # Only regular QKV cores use this alias. All four rank
                # producers retain their own original L1 interpretation.
                # Main path uses 408 KiB of joint X/W, then 40 KiB
                # of W scales starting at 416 KiB. SX reuses sf.
                dual_w = T.make_tensor_from_addr(T.access_ptr(banks[0,0,0],"rw",extent=3*544*k_tile),
                            (3,544,k_tile),lhs_type,storage_scope="shared.l1")
                dual_raw = T.view(dual_w,(3,stripe_count,544,32),dtype="uint8")
                dual_ws = T.make_tensor_from_addr(T.access_ptr(banks[26,0,0],"rw",extent=160*128*2),
                            (160,128),"uint16",storage_scope="shared.l1")
                T.annotate_layout({dual_w:make_ascend_major_k_layout(dual_w),
                                   dual_raw:make_ascend_major_k_layout(dual_raw),dual_ws:make_ascend_sf_layout(dual_ws)})
                lhs = T.make_tensor_from_addr(T.access_ptr(banks[20,0,0],"rw",extent=depth*m*k_tile),
                            (depth,m,k_tile),lhs_type,storage_scope="shared.l1")
                o_lhs = T.make_tensor_from_addr(T.access_ptr(banks[22,0,0],"rw",extent=o_depth*m*k_tile),
                            (o_depth,m,k_tile),lhs_type,storage_scope="shared.l1")
                T.annotate_layout({lhs:make_ascend_major_k_layout(lhs),o_lhs:make_ascend_major_k_layout(o_lhs)})
            else:
                lhs = T.alloc_l1((depth,m,k_tile),lhs_type)
            raw_lhs = T.view(o_lhs if quarter_rs else lhs,(o_depth if quarter_rs else depth,m*stripe_count,32),dtype="uint8")
            sf = T.alloc_l1((m,scale_pitch),"uint16")
            if quarter_rs:
                dual_xs = T.make_tensor_from_addr(T.access_ptr(sf[0,0],"rw",extent=2*m*64),
                            (2*m,64),"uint16",storage_scope="shared.l1")
                T.annotate_layout({dual_xs:make_ascend_sf_layout(dual_xs)})
                w = T.make_tensor_from_addr(T.access_ptr(banks[0,0,0],"rw",extent=depth*workspace_n*k_tile),
                        (depth,workspace_n,k_tile),lhs_type,storage_scope="shared.l1")
                packed_h = T.make_tensor_from_addr(T.access_ptr(banks[0,0,0],"rw",extent=12*64*256),
                        (2,384,128),"bfloat16",storage_scope="shared.l1")
                o_weight = T.make_tensor_from_addr(T.access_ptr(banks[0,0,0],"rw",extent=WIDTH*N*D),
                        (WIDTH,N*D),lhs_type,storage_scope="shared.l1")
                o_scales = T.make_tensor_from_addr(T.access_ptr(banks[21,0,0],"rw",extent=WIDTH*32*2),
                        (WIDTH,32),"uint16",storage_scope="shared.l1")
                T.annotate_layout({w:make_ascend_major_k_layout(w),packed_h:make_ascend_major_k_layout(packed_h),
                                   o_weight:make_ascend_major_k_layout(o_weight),o_scales:make_ascend_sf_layout(o_scales)})
            elif fused_fix:
                # Shape the backing allocation for the longest lifetime.
                # Retire all QKV MTE1 consumers before aliasing W as H0.
                packed_h = T.alloc_l1((2,384,128),"bfloat16")
                w = T.make_tensor_from_addr(T.access_ptr(packed_h[0,0,0],"rw",extent=depth*workspace_n*k_tile//2),
                        (depth,workspace_n,k_tile),lhs_type,storage_scope="shared.l1")
                T.annotate_layout({w:make_ascend_major_k_layout(w),packed_h:make_ascend_major_k_layout(packed_h)})
            else:
                w = T.alloc_l1((depth,workspace_n,k_tile),lhs_type)
            raw_w = T.view(w,(depth,stripe_count,workspace_n,32),dtype="uint8")
            T.annotate_layout({raw_w:make_ascend_major_k_layout(raw_w)})
            ws = (T.make_tensor_from_addr(T.access_ptr(banks[15,0,0],"rw",extent=workspace_n*128*2),
                    (workspace_n,128),"uint16",storage_scope="shared.l1") if quarter_rs else
                  T.alloc_l1((workspace_n,192),"uint16"))
            # The auxiliary cores finish reading X scales before reusing
            # that bank for Fa/Ga. Only after the three H0 panels drain
            # can the W bank change back from BF16 to output scales.
            fa = T.view(sf,(m,128),dtype="bfloat16")
            if quarter_rs:
                # Beta clears only 4096 bytes before projection. The
                # full BF16 bank is used once X, W and SW have retired.
                w16 = T.make_tensor_from_addr(T.access_ptr(banks[15,0,0],"rw",extent=3*32768),
                         (3,128,128),"bfloat16",storage_scope="shared.l1")
            else:
                w16 = T.make_tensor_from_addr(T.access_ptr(ws[0,0],"rw",extent=3*128*128),
                    (3,128,128),"bfloat16",storage_scope="shared.l1") if burst else T.view(ws,(3,128,128),dtype="bfloat16")
            T.annotate_layout({ws:make_ascend_sf_layout(ws),sf:make_ascend_sf_layout(sf),
                               fa:make_ascend_major_k_layout(fa),w16:make_ascend_major_k_layout(w16)})
            a0 = T.alloc_l0a((2,m,fragment_k),lhs_type)
            b0 = T.alloc_l0b((2,256,fragment_k),lhs_type)
            if quarter_rs:
                # Two K64 banks per operand. The 384x160 accumulator
                # holds all rows of the macro group through one FIX.
                aq = T.make_tensor_from_addr(T.access_ptr(a0[0,0,0],"rw",extent=4*m*64),
                                             (2,2*m,64),lhs_type,storage_scope="shared.l0a")
                bq = T.make_tensor_from_addr(T.access_ptr(b0[0,0,0],"rw",extent=2*160*64),
                                             (2,160,64),lhs_type,storage_scope="shared.l0b")
                saq = T.alloc_l0a_sf(aq)
                sbq = T.alloc_l0b_sf(bq)
            sa0 = T.alloc_l0a_sf(a0)
            sb0 = T.alloc_l0b_sf(b0)
            if resident_a:
                # Both input banks have retired after the rank projection.
                # One BF16 rank remains resident until the last head.
                a16 = T.make_tensor_from_addr(T.access_ptr(a0[0,0,0],"rw",extent=m*256),
                                               (m,128),"bfloat16",storage_scope="shared.l0a")
            else:
                a16 = T.alloc_l0a((m,aux_k),"bfloat16")
            # drain() has retired both MX M->MTE1 events before any
            # BF16 read. Reuse one 32 KiB bank, keeping SF bound to b0.
            # BF16 reads finish before the output projection starts.
            b16 = T.make_tensor_from_addr(T.access_ptr(b0[0,0,0],"rw",extent=32768),
                                           (128,128),"bfloat16",storage_scope="shared.l0b")
            if quarter_rs:
                h_a = T.make_tensor_from_addr(T.access_ptr(a0[0,0,0],"rw",extent=2*8192),
                        (2,2,16,128),"bfloat16",storage_scope="shared.l0a")
                h_b = T.make_tensor_from_addr(T.access_ptr(b0[0,0,0],"rw",extent=2*32768),
                        (2,128,128),"bfloat16",storage_scope="shared.l0b")
            # The QKV L0A tile is idle throughout the readout phase.
            read_a = (T.make_tensor_from_addr(T.access_ptr(a0[0,0,0],"rw",extent=2*16*128*2),
                       (2,16,128),"bfloat16",storage_scope="shared.l0a")
                       if fused_fix else T.alloc_l0a((16,128),"bfloat16"))
            acc = T.alloc_l0c((m,336 if burst else 256),"float32")
            # In the paired TP8 pipeline, QKV, the two low-rank projections,
            # H0 and O occupy disjoint time intervals on a given Cube.
            qk_acc = (T.make_tensor_from_addr(T.access_ptr(acc[0,0],"rw",extent=m*256),
                (2,m,128),"float32",storage_scope="shared.l0c") if burst else T.view(acc,(2,m,128)))
            T.annotate_layout({qk_acc:make_ascend_l0c_layout(qk_acc)})
            # At most two groups of four requests are live. Wait for FIX
            # at the end of the second group even if every slot was padded.
            h_banks = 24 if quarter_rs else 8
            h0_acc = (T.make_tensor_from_addr(T.access_ptr(acc[0,0],"rw",extent=h_banks*16*128),
                (h_banks,16,128),"float32",storage_scope="shared.l0c") if burst else
                T.alloc_l0c((8,16,128) if fused_fix else (16,128),"float32"))
            if burst:
                T.annotate_layout({h0_acc:make_ascend_l0c_layout(h0_acc)})
            if quarter_rs:
                full_m = T.make_tensor_from_addr(T.access_ptr(acc[0,0],"rw",extent=2*m*160),
                                                (2*m,160),"float32",storage_scope="shared.l0c")
                T.annotate_layout({full_m:make_ascend_l0c_layout(full_m)})
            if quarter_rs:
                triples = T.view(h0_acc,(8,16,384))
                T.annotate_layout({triples:make_ascend_l0c_layout(triples)})
            if fused_fix:
                kq_l1 = T.make_tensor_from_addr(T.access_ptr(lhs[0,0,0],"rw",extent=2*96*128*2),
                        (2,96,128),"bfloat16",storage_scope="shared.l1")
                T.annotate_layout({kq_l1:make_ascend_major_k_layout(kq_l1)})
            else:
                kq_l1 = (T.alloc_l1((read_depth,32,128),"bfloat16"))
            reduced = T.alloc_shared((2,6,128),"float32")
            dual = T.alloc_shared((6,128),"float32")
            split = T.alloc_shared((32,128),"bfloat16")
            uv = T.alloc_shared((16,128),"float32")
            coefficients = T.alloc_shared((6,16),"float32")
            tile = T.alloc_shared((8,128),"bfloat16")
            panel_q = T.alloc_shared((8,128),"float8_e4m3fn")
            stripes = T.view(panel_q,(8,128),dtype="uint8")
            words = T.alloc_shared((8,),"uint32")
            pairs = T.view(words,(8,2),dtype="uint16")
            filters = T.alloc_shared((36 if quarter_rs else 12,128),"float32")
            tmp16 = T.alloc_shared((512,),"bfloat16")
            flat32 = T.alloc_shared((512,),"float32")
            acts = T.alloc_shared((3,8,128),"bfloat16")
            log_a = T.alloc_shared((128,),"float32")
            bias = T.alloc_shared((128,),"float32")
            norm_w = T.alloc_shared((128,),"float32")
            g = T.alloc_shared((8,128),"float32")
            beta = T.alloc_shared((8,),"float32")
            # Three-step replay stages the old checkpoint and ring in
            # alternating slots. Keep one copy per in-flight head only.
            pre_state = T.alloc_shared((2,16384),"bfloat16")
            replay_rows = 3 if single else 6
            pre_ring = T.alloc_shared((2,2,replay_rows,128),"bfloat16")
            pre_g = T.alloc_shared((2,replay_rows,128),"float32")
            bias_cache = T.view(pre_g,(2*replay_rows*128,))
            pre_beta = T.alloc_shared((2,8),"float32")
            previous = T.alloc_shared((3,8,128),"bfloat16")
            old_g = T.alloc_shared((8,128),"float32")
            old_beta = T.alloc_shared((8,),"float32")
            matrix = T.alloc_shared((16384,),"float32")
            # Replay has drained its state buffers when the H0 readouts arrive.
            # Each half of matrix starts with a 16 x 128 FP32 readout.
            # Use the corresponding BF16 half of pre_state for V and gate.
            read_uv = T.view(matrix,(2,64,128))
            if quarter_rs:
                # Keep 24 triangular systems on their producing AIV. Rows
                # [128,272) are disjoint from read_uv at [0,128) and [512,640).
                local_coef = T.view(matrix,(1024,16))
            else:
                read_coef = T.view(matrix,(2,512,16))
            inputs = T.view(pre_state,(256,128))
            packed = T.alloc_shared((16384,),"bfloat16")
            # Two compact 64-row input slots leave both BF16 snapshot
            # banks available. After state preparation, read_uv and inputs
            # reclaim the same backing allocations for the CubeH0 solve.
            io_rows = T.view(packed,(128,128))
            resident = T.view(pre_state,(32768,))
            y = T.alloc_shared((8,128),"float32")

            # Flatten (head, request pair). On S6 each AIV gets exactly
            # 6 requests per group, on S1 exactly 24. Both AIVs and the
            # matching Cube use the same division before and after H0.
            pairs_per_unit = (N*requests//(BLOCKS*2))
            start_pair = (bx*pairs_per_unit)

            with T.Cube():
                if not quarter_rs:
                    wait_pair("PIPE_MTE2",9)
                # P(i) -> H(i-1) -> O(i-2). The wavefront reaches the
                # output only after two groups have entered the pipeline.
                # B256 S6 issues P0 P1 P2 H0 H1 P3 H2 O0 H3 O1 O2 O3.
                # B128 S6 issues P0 P1 H0 H1, then four M192 output tiles.
                for group in T.serial(9 if quarter_rs else 24 if burst else groups+2 if overlap else groups):
                    if burst and (group<4 if quarter_rs else (group<6 or (group>=10 and group<12))) and group%2==0:
                        # Both 192-row halves run concurrently. P publishes once,
                        # after FIX on every one of the 32 AICs. Gate and decay
                        # retain their own 128-column rank in the scale bank.
                        if quarter_rs:
                            macro_id = group//2
                            wait_pair("PIPE_MTE2",2+macro_id)
                        else:
                            macro_id = group//2-2*(group//8)
                        which = T.if_then_else(bx<28,bx//14,bx%2)
                        offset = (macro_id*2+which)*m
                        if not quarter_rs or bx>=28:
                            if fixed_rows and macro_id==0:
                                wait_pair("PIPE_MTE2",6)
                            T.copy(sx[offset:offset+m,:],sf[:,:112])
                        if bx<28:
                            if quarter_rs:
                                begin = bx*160
                                row0 = macro_id*2*m
                                dual_rows(x8,sx,wqkv,sqkv,begin,main_nz & 1,dual_xs,dual_w,dual_raw,dual_ws,
                                          aq,bq,saq,sbq,full_m,row0)
                                event("M_FIX")
                                T.copy(full_m,T.view(projected,(total,5*N*D))[row0:row0+2*m,begin:begin+160])
                            else:
                                shard = bx%14
                                begin = shard*288//14*16
                                end = (shard+1)*288//14*16
                                if end-begin==320:
                                    project_shard(x8,sf,wqkv,sqkv,begin,320,main_nz & 1,lhs,w,raw_w,ws,
                                                  a0,b0,sa0,sb0,acc,offset)
                                    event("M_FIX")
                                    T.copy(acc[:,:320],T.view(projected,(total,5*N*D))[offset:offset+m,begin:begin+320])
                                else:
                                    project_shard(x8,sf,wqkv,sqkv,begin,336,main_nz & 1,lhs,w,raw_w,ws,
                                                  a0,b0,sa0,sb0,acc,offset)
                                    event("M_FIX")
                                    T.copy(acc,T.view(projected,(total,5*N*D))[offset:offset+m,begin:begin+336])
                            event("FIX_M")
                        else:
                            if bx<30:
                                for bank in T.Unroll(depth,explicit=True):
                                    T.clear(w[bank,12:16,:])
                                T.clear(w16[0,:,:16])
                                T.ascend_pipe_barrier("PIPE_MTE2")
                                if quarter_rs:
                                    linear(x8,sf,wb,sbeta,0,N,main_nz & 1,lhs,w,raw_w,ws,a0,b0,sa0,sb0,acc,offset,wfa,sfa,wqkv,sqkv,main_nz & 1)
                                    event("M_FIX")
                                    T.copy(acc[:,:16],mid[2,offset:offset+m,:16])
                                    event("FIX_M")
                                else:
                                    linear(x8,sf,wb,sbeta,0,N,main_nz & 1,lhs,w,raw_w,ws,a0,b0,sa0,sb0,acc,offset)
                                    event("M_FIX")
                                    T.copy(acc[:,:16],mid[2,offset:offset+m,:16])
                                    event("FIX_M")
                                    linear(x8,sf,wfa,sfa,0,128,main_nz & 1,lhs,w,raw_w,ws,a0,b0,sa0,sb0,acc,offset)
                            else:
                                linear(x8,sf,wga,sga,0,128,ga_nz & 1,lhs,w,raw_w,ws,a0,b0,sa0,sb0,acc,offset,None,None,wqkv,sqkv,main_nz & 1)
                            event("M_FIX")
                            if quarter_rs:
                                if bx<30:
                                    out_tail = T.make_tensor_from_addr(T.access_ptr(acc[0,144],"r",extent=m*64),
                                                                        (m,64),"float32",storage_scope="shared.l0c")
                                    T.annotate_layout({out_tail:make_ascend_l0c_layout(out_tail)})
                                    T.copy(out_tail,T.view(projected,(total,5*N*D))[offset:offset+m,4480:4544])
                                else:
                                    out_tail = T.make_tensor_from_addr(T.access_ptr(acc[0,128],"r",extent=m*64),
                                                                        (m,64),"float32",storage_scope="shared.l0c")
                                    T.annotate_layout({out_tail:make_ascend_l0c_layout(out_tail)})
                                    T.copy(out_tail,T.view(projected,(total,5*N*D))[offset:offset+m,4544:4608])
                            rank_in_l1(fa,acc,16*(1-bx//30) if quarter_rs else 0)
                            if resident_a:
                                T.copy(fa,a16)
                            event("FIX_M")
                            if bx<30:
                                project_b_panel(wfb,0,N,projected,3,fb_nz & 1,fa,w16,a16,b16[:,:aux_k],qk_acc,offset)
                            else:
                                project_b_panel(wgb,0,N,projected,4,gb_nz & 1,fa,w16,a16,b16[:,:aux_k],qk_acc,offset)
                        T.ascend_pipe_barrier("PIPE_FIX")
                        T.ascend_cross_core_set_flag(4,"PIPE_FIX",macro_id)
                        T.ascend_cross_core_set_flag(4,"PIPE_FIX",macro_id+16)
                    if not burst and group<groups:
                        shot = group-4*(group//8) if burst else group
                        offset = shot*m
                        # No cross-Cube consumer needs Fa or Ga. Two
                        # dedicated producers retain these tiles, overlap
                        # Fb/Gb with QKV and release only the final rows.
                        if bx<21:
                            T.copy(sx[offset:offset+m,:],sf[:,:112])
                        if bx<18:
                            branch = bx//6
                            first_head = bx%6*2
                            project_pair(x8,sf,wqkv,sqkv,bx*256,main_nz & 1,lhs,w,raw_w,
                                         ws,a0,b0,sa0,sb0,acc,offset)
                            event("M_FIX")
                            for side in T.Unroll(2,explicit=True):
                                T.copy(qk_acc[side,:,:],projected[first_head+side,branch,offset:offset+m,:])
                            event("FIX_M")
                        elif bx<21:
                            if bx==18:
                                linear(x8,sf,wfa,sfa,0,128,main_nz & 1,lhs,w,raw_w,ws,a0,b0,sa0,sb0,acc,offset)
                            elif bx==19:
                                linear(x8,sf,wga,sga,0,128,ga_nz & 1,lhs,w,raw_w,ws,a0,b0,sa0,sb0,acc,offset)
                            else:
                                # TP8 exposes only 12 Beta rows. In recurrent
                                # groups the reused L1 banks may still contain
                                # arbitrary data, including non-finite encodings.
                                # Clear only the four padding rows and the first
                                # SF slab before loading the live operands.
                                for bank in T.Unroll(depth,explicit=True):
                                    T.clear(w[bank,12:16,:])
                                T.clear(w16[0,:,:16])
                                T.ascend_pipe_barrier("PIPE_MTE2")
                                linear(x8,sf,wb,sbeta,0,N,main_nz & 1,lhs,w,raw_w,ws,a0,b0,sa0,sb0,acc,offset)
                            event("M_FIX")
                            if bx==20:
                                T.copy(acc[:,:16],mid[2,offset:offset+m,:16])
                            else:
                                rank_in_l1(fa,acc)
                                if resident_a:
                                    T.copy(fa,a16)
                            event("FIX_M")
                            if bx==18:
                                project_b_panel(wfb,0,N,projected,3,fb_nz & 1,fa,w16,a16,b16[:,:aux_k],qk_acc,offset)
                            if bx==19:
                                project_b_panel(wgb,0,N,projected,4,gb_nz & 1,fa,w16,a16,b16[:,:aux_k],qk_acc,offset)
                        T.ascend_pipe_barrier("PIPE_FIX")
                        if not burst or shot%2==1:
                            flag_p = shot//2 if burst else group%3
                            T.ascend_cross_core_set_flag(4,"PIPE_FIX",flag_p)
                            T.ascend_cross_core_set_flag(4,"PIPE_FIX",flag_p+16)
                    for panel in T.serial(o_start+waves):
                        if not single and mode==2 and (panel<waves) and ((4<=group and group<6) if quarter_rs else ((6<=group and group<10) or (12<=group and group<14) or (16<=group and group<18))
                                if burst else not overlap or (group>0 and group<=groups)):
                            input_group = ((group-4)*2 if quarter_rs else group-2-2*((group+2)//4)
                                           if burst else group-1 if overlap else group)
                            if quarter_rs or not burst or input_group%2==0:
                                # Each 192-row tile has its own producers in this AIC's AIV pair.
                                # The earlier input-quantization signal 9 was consumed before P0.
                                wait_pair("PIPE_MTE2",8+input_group if quarter_rs else 8+input_group//2 if burst else (input_group%3+10))
                            # Only a valid slot consumes a free L1 pair. Load and
                            # compute use the same immutable request metadata, so
                            # holes never consume a ready signal or block reuse.
                            for free in T.Unroll(read_depth,explicit=True):
                                T.ascend_set_flag("MTE1_MTE2",free)
                            if quarter_rs:
                                T.ascend_set_flag("M_MTE1",0)
                                T.ascend_set_flag("M_MTE1",1)
                            h_rows = 8 if quarter_rs else pairs_per_unit*2//bundle
                            for step in T.serial(h_rows+read_depth-1):
                                if step<h_rows:
                                    if quarter_rs and step==4:
                                        # The last DMA of the first group can still be in flight.
                                        # Wait for the second KQ only when its first read is due.
                                        wait_pair("PIPE_MTE2",9+input_group)
                                    h = bx//8 if fused_fix else ((2*start_pair+step)//requests)
                                    req = (input_group+step//4)*requests+(bx%8)*4+step%4 if quarter_rs else input_group*requests+(bx%8)*4+step if fused_fix else (input_group*requests+(2*start_pair+step)%requests)
                                    slot = slots[rank_row(req)] if fixed_rows else T.if_then_else(req<si_n,slots[rank_row(req)*sw],-1)
                                    start, active, count = window(req,loc,loc_n,lw,tokens,packed2d)
                                    if active>0 and slot>=0 and slot>pad and slot<nstate:
                                        T.ascend_wait_flag("MTE1_MTE2",step%read_depth)
                                        if fused_fix:
                                            T.copy(T.view(kq,(batch,4,96,128))[req,h,:,:],kq_l1[step%read_depth,:,:])
                                            T.copy(h0[slot,h,:,:],packed_h[step%read_depth,:,:],l2_cache_ctrl=ck_load)
                                        else:
                                            T.copy(kq[h,req,:,:],kq_l1[step%read_depth,:,:])
                                            T.copy(h0[slot,h,:,:],w16[step%read_depth,:,:])
                                        T.ascend_set_flag("MTE2_MTE1",step%read_depth)
                                if step>=read_depth-1:
                                    local = step-(read_depth-1)
                                    h = bx//8 if fused_fix else ((2*start_pair+local)//requests)
                                    r = (input_group+local//4)*requests+(bx%8)*4+local%4 if quarter_rs else input_group*requests+(bx%8)*4+local if fused_fix else (input_group*requests+(2*start_pair+local)%requests)
                                    source = slots[rank_row(r)] if fixed_rows else T.if_then_else(r<si_n,slots[rank_row(r)*sw],-1)
                                    begin, live, rows_out = window(r,loc,loc_n,lw,tokens,packed2d)
                                    if live>0 and source>=0 and source>pad and source<nstate:
                                        T.ascend_wait_flag("MTE2_MTE1",local%read_depth)
                                        if quarter_rs:
                                            dst = local
                                            for side in T.serial(3):
                                                bank = (local+side)%2
                                                T.ascend_wait_flag("M_MTE1",bank)
                                                T.copy(packed_h[local%2,side*128:side*128+128,:],h_b[bank,:,:])
                                                T.copy(kq_l1[local%2,side*32:side*32+16,:],h_a[bank,0,:,:])
                                                T.copy(kq_l1[local%2,side*32+16:side*32+32,:],h_a[bank,1,:,:])
                                                event("MTE1_M")
                                                T.gemm(h_a[bank,0,:,:],h_b[bank,:,:],h0_acc[dst*3+side,:,:],
                                                       transpose_B=True,clear_accum=True)
                                                T.gemm(h_a[bank,1,:,:],h_b[bank,:,:],h0_acc[dst*3+side,:,:],
                                                       transpose_B=True,clear_accum=False)
                                                T.ascend_set_flag("M_MTE1",bank)
                                            T.ascend_set_flag("MTE1_MTE2",local%2)
                                            event("M_FIX")
                                            T.copy(triples[dst,:,:],T.view(kq,(batch,4,16,384),dtype="float32")[r,h,:,:])
                                        elif fused_fix:
                                            for side in T.serial(3):
                                                T.copy(packed_h[local%2,side*128:side*128+128,:],b16)
                                                T.copy(kq_l1[local%2,side*32:side*32+16,:],read_a[0,:,:])
                                                T.copy(kq_l1[local%2,side*32+16:side*32+32,:],read_a[1,:,:])
                                                event("MTE1_M")
                                                T.gemm(read_a[0,:,:],b16,h0_acc[(local%2)*3+side,:,:],transpose_B=True,
                                                       clear_accum=True,unit_flag_ctrl=keep)
                                                T.gemm(read_a[1,:,:],b16,h0_acc[(local%2)*3+side,:,:],transpose_B=True,
                                                       clear_accum=False,unit_flag_ctrl=update)
                                                event("M_MTE1")
                                                T.copy(h0_acc[(local%2)*3+side,:,:],
                                                       T.view(kq,(batch,N,16,128),dtype="float32")[r,h*3+side,:,:],
                                                       unit_flag_ctrl=update)
                                            T.ascend_set_flag("MTE1_MTE2",local%2)
                                        else:
                                            T.copy(w16[local%read_depth,:,:],b16)
                                            T.copy(kq_l1[local%read_depth,:16,:],read_a)
                                            event("MTE1_M")
                                            T.gemm(read_a,b16,h0_acc,transpose_B=True,clear_accum=True)
                                            event("M_MTE1")
                                            T.copy(kq_l1[local%read_depth,16:,:],read_a)
                                            event("MTE1_M")
                                            T.gemm(read_a,b16,h0_acc,transpose_B=True,clear_accum=False)
                                            event("M_MTE1")
                                            T.ascend_set_flag("MTE1_MTE2",local%read_depth)
                                            event("M_FIX")
                                            # Only the consumed request's KQ may be overwritten.
                                            T.copy(h0_acc,T.view(kq,(N,batch,16,128),dtype="float32")[h,r,:,:])
                                            event("FIX_M")
                                    if fused_fix and not quarter_rs and (local+1)%2==0:
                                        # Drain after two requests, including holes.
                                        event("FIX_M")
                            for free in T.Unroll(read_depth,explicit=True):
                                T.ascend_wait_flag("MTE1_MTE2",free)
                            if quarter_rs:
                                T.ascend_wait_flag("M_MTE1",0)
                                T.ascend_wait_flag("M_MTE1",1)
                            if quarter_rs:
                                event("FIX_M")
                            if quarter_rs or not burst or input_group%2==1:
                                flag_h = 12+input_group//2 if burst else (input_group%3+13)
                                T.ascend_cross_core_set_flag(4,"PIPE_FIX",flag_h)
                                T.ascend_cross_core_set_flag(4,"PIPE_FIX",flag_h+16)
                        if quarter_rs and group==8 and panel==o_start:
                            T.copy(so[bx*WIDTH:(bx+1)*WIDTH,:],o_scales[:,:N*2],l2_cache_ctrl=weight_hint)
                            # One monotone traversal of all four output tiles.
                            # Retain W, use disjoint 24-pair SX regions at
                            # 0/32/64/96, and prefetch across a FIX boundary.
                            acquire(True)
                            for j in T.serial(groups*segment+o_depth-1):
                                if j<groups*segment:
                                    out_batch = j//segment
                                    if j%segment==0:
                                        wait_pair("PIPE_MTE2",4+out_batch)
                                    T.ascend_wait_flag("MTE1_MTE2",j%o_depth)
                                    if j<segment:
                                        if (main_nz & 1)!=0:
                                            T.evaluate(T.call_intrin("void","tirx.call_extern","copy_gm_to_cbuf_align_v2",
                                                T.access_ptr(T.view(o_weight,(N*4,WIDTH,32),dtype="uint8")[j*8,0,0],"w",extent=WIDTH*256),
                                                T.access_ptr(T.view(wo,(N*4,H,32),dtype="uint8")[j*8,bx*WIDTH,0],"r",extent=(7*H+WIDTH)*32),
                                                0,8,WIDTH*32,0,0,False,T.uint8(weight_hint_id),T.uint64(H*32),WIDTH*32))
                                        else:
                                            T.copy(wo[bx*WIDTH:(bx+1)*WIDTH,j*256:j*256+256],o_weight[:,j*256:j*256+256],l2_cache_ctrl=weight_hint)
                                    # K32 stripes are already contiguous for the full M192 panel.
                                    T.evaluate(T.call_intrin("void","tirx.call_extern","copy_gm_to_cbuf_align_v2",
                                        T.access_ptr(raw_lhs[j%o_depth,0,0],"w",extent=m*k_tile),
                                        T.access_ptr(T.view(staged,(groups*N//parts,4*parts*m,32))[j,0,0],"r",extent=m*k_tile),
                                        0,1,m*k_tile,0,0,False,T.uint8(1),T.uint64(m*k_tile),m*k_tile))
                                    if j%segment==0:
                                        load_output_scales(sc,sf,0,out_batch*m,N,out_batch*32)
                                    T.ascend_set_flag("MTE2_MTE1",j%o_depth)
                                if j>=o_depth-1:
                                    tile_id = j-(o_depth-1)
                                    o_retire = tile_id//segment
                                    T.ascend_wait_flag("MTE2_MTE1",tile_id%o_depth)
                                    for frag in T.serial(fragments):
                                        i = (tile_id%segment)*fragments+frag
                                        at = o_retire*32+i*2
                                        consume(i,o_lhs[tile_id%o_depth,:,frag*128:(frag+1)*128],
                                                o_weight[:,i*128:(i+1)*128],
                                                sf[:,at:at+2],o_scales[:,i*2:i*2+2],
                                                a0[i%2,:,:],b0[i%2,:WIDTH,:],sa0[i%2,:,:],sb0[i%2,:WIDTH,:],acc[:,:WIDTH])
                                    T.ascend_set_flag("MTE1_MTE2",tile_id%o_depth)
                                    if tile_id%segment==segment-1:
                                        event("M_FIX")
                                        T.copy(acc[:,:WIDTH],y_out[o_retire*m:(o_retire+1)*m,bx*WIDTH:(bx+1)*WIDTH],l0_pitch=m//16)
                                        T.ascend_sync_inter_arrive("PIPE_FIX",7)
                                        T.ascend_sync_inter_wait("PIPE_FIX",7)
                                        T.ascend_cross_core_set_flag(4,"PIPE_FIX",o_retire)
                                        T.ascend_cross_core_set_flag(4,"PIPE_FIX",o_retire+16)
                                        event("FIX_M")
                            drain(True)
                        if not quarter_rs and panel==o_start and (((14<=group and group<16) or group>=18) if burst else not overlap or group>=2):
                            T.copy(so[bx*WIDTH:(bx+1)*WIDTH,:],ws[:WIDTH,:N*2],l2_cache_ctrl=weight_hint)
                        if not quarter_rs and panel>=o_start and (((14<=group and group<16) or group>=18) if burst else not overlap or group>=2):
                            output_group = (group-12-2*(group//8)) if burst else group-2 if overlap else group
                            if (not burst or output_group%2==0):
                                wait_pair("PIPE_MTE2",4+output_group//2 if burst else (output_group%3+3))
                            acquire(True)
                            for j in T.serial(segment+o_depth-1):
                                k = (panel-o_start)*segment + j
                                if j<segment:
                                    T.ascend_wait_flag("MTE1_MTE2",k%o_depth)
                                    T.copy(T.view(staged,(groups*N//parts,4*parts*m,32))[output_group*(N//parts)+k,:,:],raw_lhs[k%o_depth,:,:])
                                    if j==0:
                                        load_output_scales(sc,sf,k*parts,output_group*m,segment*parts,0)
                                    stream_weight(wo,bx*WIDTH,WIDTH,k,main_nz & 1,w,raw_w)
                                    T.ascend_set_flag("MTE2_MTE1",k%o_depth)
                                if j>=o_depth-1:
                                    tile_id = k-(o_depth-1)
                                    T.ascend_wait_flag("MTE2_MTE1",tile_id%o_depth)
                                    for frag in T.serial(fragments):
                                        i = tile_id*fragments+frag
                                        at = i%(segment*parts)*2
                                        consume(i,lhs[tile_id%o_depth,:,frag*128:(frag+1)*128],
                                                w[tile_id%o_depth,:WIDTH,frag*128:(frag+1)*128],
                                                sf[:,at:at+2],ws[:WIDTH,i*2:i*2+2],
                                                a0[i%2,:,:],b0[i%2,:WIDTH,:],sa0[i%2,:,:],sb0[i%2,:WIDTH,:],acc[:,:WIDTH])
                                    T.ascend_set_flag("MTE1_MTE2",tile_id%o_depth)
                            drain(True)
                    if not quarter_rs and (((14<=group and group<16) or group>=18) if burst else not overlap or group>=2):
                        event("M_FIX")
                        # FIX consumes the entire padded M pitch even when packed T is
                        # smaller than the last 16-row block. Compact FIX would read
                        # the intervening padding as the next group of 16 columns.
                        dst_group = (group-12-2*(group//8)) if burst else group-2 if overlap else group
                        T.copy(acc[:,:WIDTH],y_out[dst_group*m:(dst_group+1)*m,bx*WIDTH:(bx+1)*WIDTH],l0_pitch=m//16)
                        event("FIX_M")

                if not quarter_rs:
                    # Publish the full partial output once all FIX stores are visible.
                    T.ascend_sync_inter_arrive("PIPE_FIX",7)
                    T.ascend_sync_inter_wait("PIPE_FIX",7)
                    T.ascend_cross_core_set_flag(4,"PIPE_FIX",7)
                    T.ascend_cross_core_set_flag(4,"PIPE_FIX",23)
            with T.Vector() as sub:
                worker = bx*2+sub
                # Worker-dependent order stripes simultaneous DMAs over all links.
                local = T.make_tensor_from_addr(addresses[rank], (ARENA_BYTES,), "uint8")
                p1 = T.make_tensor_from_addr(addresses[(rank+1+(worker+0)%7)%8], (ARENA_BYTES,), "uint8")
                p2 = T.make_tensor_from_addr(addresses[(rank+1+(worker+1)%7)%8], (ARENA_BYTES,), "uint8")
                p3 = T.make_tensor_from_addr(addresses[(rank+1+(worker+2)%7)%8], (ARENA_BYTES,), "uint8")
                p4 = T.make_tensor_from_addr(addresses[(rank+1+(worker+3)%7)%8], (ARENA_BYTES,), "uint8")
                p5 = T.make_tensor_from_addr(addresses[(rank+1+(worker+4)%7)%8], (ARENA_BYTES,), "uint8")
                p6 = T.make_tensor_from_addr(addresses[(rank+1+(worker+5)%7)%8], (ARENA_BYTES,), "uint8")
                p7 = T.make_tensor_from_addr(addresses[(rank+1+(worker+6)%7)%8], (ARENA_BYTES,), "uint8")
                if quarter_rs:
                    # Pending is rank-ordered and identical across all peers.
                    work = T.alloc_var("int32", init=0)
                    if bf16_input:
                        # All ranks see the same 128 pending lengths, including
                        # padding sentinels. A hole never dereferences a state slot.
                        for i in T.serial(16):
                            k = i*8
                            work += (accepts[k]+accepts[k+1]+accepts[k+2]+accepts[k+3]
                                     +accepts[k+4]+accepts[k+5]+accepts[k+6]+accepts[k+7])
                    concurrent = work>0
                    if not concurrent:
                        # Publish each half independently. Projection of the first
                        # 384 rows overlaps the second exchange.
                        if bf16_input:
                            for phase_k in T.serial(2):
                                if worker<48:
                                    gather_k_slice(local_x, resident, worker, rank, phase_k, local, p1, p2, p3, p4, p5, p6, p7)
                                rendezvous(worker, rank, 2-phase_k*2, flags, ones, resident, addresses)
                                event("S_MTE3")
                                T.ascend_cross_core_set_flag(4,"PIPE_MTE3",2+phase_k*4)
                        for part in T.serial(1 if bf16_input else 0,2):
                            if bf16_input:
                                gather_bf16(local_x, resident, worker, rank, part, local, p1, p2, p3, p4, p5, p6, p7)
                            else:
                                gather_prequantized(local_x, local_sc, resident, worker, rank, part, local, p1, p2, p3, p4, p5, p6, p7)
                            rendezvous(worker, rank, part, flags, ones, resident, addresses)
                            event("S_MTE3")
                            T.ascend_cross_core_set_flag(4,"PIPE_MTE3",2+part)
                    # Two half-batch exchanges. Reserve more workers for replay
                    # when the total crosses the RC9 cutoff. Finish on all 64.
                    # Each (request, head) occurs once in the 1536-job range.
                    heavy = work>=500
                    for step_pc in T.serial(T.if_then_else(concurrent,0,3 if bf16_input else 2),3):
                        senders = T.if_then_else(heavy,16,24)
                        if bf16_input and step_pc<2 and worker<senders:
                            size = T.if_then_else(heavy,21504,14336)
                            gather_wide(local_x, resident, worker, rank, step_pc, size, local, p1, p2, p3, p4, p5, p6, p7)
                        else:
                            # Heavy replay covers 288 + 288 jobs before the tail.
                            # Light replay covers 160 + 160 jobs. Prequantized input
                            # skips both exchanges here and replays all 24 per AIV.
                            done = T.if_then_else(concurrent,T.if_then_else(heavy,576,320),0)
                            jobs = T.if_then_else(step_pc<2,T.if_then_else(heavy,6,4),24-done//64)
                            stride = T.if_then_else(step_pc<2,64-senders,64)
                            begin = T.if_then_else(step_pc<2,step_pc*T.if_then_else(heavy,288,160)+worker-senders,done+worker)
                            # One owner per (request, head). Prime both banks,
                            # overlap the next state/ring DMA with current replay,
                            # then drain both stores before any new ring publication.
                            for bank in T.Unroll(2,explicit=True):
                                T.ascend_set_flag("MTE3_MTE2",bank)
                            for phase in T.serial(jobs+1):
                                if phase<jobs:
                                    incoming = phase%2
                                    T.ascend_wait_flag("MTE3_MTE2",incoming)
                                    index = begin + phase*stride
                                    source_head = index%12
                                    source_req = index//12
                                    take = accepts[source_req] if bf16_input else T.if_then_else(source_req<ac_n,accepts[source_req*aw],0)
                                    number = T.min(T.max(take,0),length)
                                    if number>0 and number<=STEPS:
                                        start_row, avail, extent = window(source_req,loc,loc_n,lw,tokens,packed2d)
                                        source = slots[source_req] if bf16_input else T.if_then_else(source_req<si_n,slots[source_req*sw],-1)
                                        cache = source if bf16_input else T.if_then_else(ri_n<0,source,T.if_then_else(source_req<ri_n,rings[source_req*rw],-1))
                                        if avail>0 and source>=0 and source>pad and source<nstate and cache>=0 and cache>pad and cache<nring:
                                            T.copy(state[source,0,source_head,:],pre_state[incoming,:],l2_cache_ctrl="NOTALLOC_KEEP")
                                            T.copy(values[cache,source_head,:STEPS,:],pre_ring[incoming,1,:STEPS,:],l2_cache_ctrl=old_load)
                                            T.copy(keys[cache,source_head,:STEPS,:],pre_ring[incoming,0,:STEPS,:],l2_cache_ctrl=old_load)
                                            T.copy(rates[cache,source_head,:STEPS,:],pre_g[incoming,:STEPS,:],l2_cache_ctrl=old_load)
                                            T.copy(betas[cache,source_head,:8],pre_beta[incoming,:],l2_cache_ctrl=old_load)
                                    T.ascend_set_flag("MTE2_V",incoming)
                                if phase>0:
                                    current = (phase-1)%2
                                    last = begin + (phase-1)*stride
                                    head = last%12
                                    req = last//12
                                    taken = accepts[req] if bf16_input else T.if_then_else(req<ac_n,accepts[req*aw],0)
                                    accepted = T.min(T.max(taken,0),length)
                                    T.ascend_wait_flag("MTE2_V",current)
                                    if accepted>0:
                                        first, active, count = window(req,loc,loc_n,lw,tokens,packed2d)
                                        slot = slots[req] if bf16_input else T.if_then_else(req<si_n,slots[req*sw],-1)
                                        ring = slot if bf16_input else T.if_then_else(ri_n<0,slot,T.if_then_else(req<ri_n,rings[req*rw],-1))
                                        track = T.if_then_else(req<tr_n,tracks[req*tw],-1)
                                        at = T.if_then_else(req<tr_n,track_steps[req*pw],-1)
                                        if active>0 and slot>=0 and slot>pad and slot<nstate and ring>=0 and ring>pad and ring<nring:
                                            restore_active(accepted,pre_state,pre_ring,pre_g,pre_beta,current,reduced,uv,coefficients)
                                            event("V_MTE3")
                                            T.copy(pre_state[current,:],state[slot,0,head,:],l2_cache_ctrl=ck_store)
                                    T.ascend_set_flag("MTE3_MTE2",current)
                            for free in T.Unroll(2,explicit=True):
                                T.ascend_wait_flag("MTE3_MTE2",free)
                            event("V_MTE2")
                        if step_pc<2:
                            rendezvous(worker,rank,step_pc,flags,ones,resident,addresses)
                            event("S_MTE3")
                            T.ascend_cross_core_set_flag(4,"PIPE_MTE3",2+step_pc)
                            if step_pc==0:
                                T.ascend_cross_core_set_flag(4,"PIPE_MTE3",6)
                else:
                    if worker<56:
                        for phase in T.serial(LOCAL//(56*SEND)):
                            gather_wide(local_x,resident,worker,rank,phase,SEND,local,p1,p2,p3,p4,p5,p6,p7)
                            event("MTE3_MTE2")
                    rendezvous(worker,rank,0,flags,ones,resident,addresses)
                    event("S_MTE3")
                    T.ascend_cross_core_set_flag(4,"PIPE_MTE3",9)
                    event("MTE3_MTE2")
                    # Other shapes keep the same request/head owner for replay
                    # and the subsequent convolution. Commit all groups first.
                    for group in T.serial(groups):
                        # State for the last interval is independent of all current
                        # projections. Finish its selected updates before publishing
                        # any new rings. Each (request, head) has a unique writer.
                        if mode==2:
                            # One owner per (request, head). Prime both banks,
                            # overlap the next state/ring DMA with current replay,
                            # then drain both stores before any new ring publication.
                            for bank in T.Unroll(2,explicit=True):
                                T.ascend_set_flag("MTE3_MTE2",bank)
                            for phase in T.serial(pairs_per_unit+1):
                                if phase<pairs_per_unit:
                                    incoming = phase%2
                                    T.ascend_wait_flag("MTE3_MTE2",incoming)
                                    source_pair = start_pair+phase
                                    source_head = aiv_head(source_pair)
                                    source_req = group*requests+aiv_row(bx,source_pair,sub)
                                    take = T.if_then_else(source_req<ac_n,accepts[source_req*aw],0)
                                    number = T.min(T.max(take,0),length)
                                    if number>0 and number<=STEPS:
                                        start_row, avail, extent = window(source_req,loc,loc_n,lw,tokens,packed2d)
                                        source = T.if_then_else(source_req<si_n,slots[source_req*sw],-1)
                                        cache = T.if_then_else(ri_n<0,source,T.if_then_else(source_req<ri_n,rings[source_req*rw],-1))
                                        if avail>0 and source>=0 and source>pad and source<nstate and cache>=0 and cache>pad and cache<nring:
                                            T.copy(state[source,0,source_head,:],pre_state[incoming,:],l2_cache_ctrl=ck_load)
                                            T.copy(values[cache,source_head,:STEPS,:],pre_ring[incoming,1,:STEPS,:],l2_cache_ctrl=old_load)
                                            T.copy(keys[cache,source_head,:STEPS,:],pre_ring[incoming,0,:STEPS,:],l2_cache_ctrl=old_load)
                                            T.copy(rates[cache,source_head,:STEPS,:],pre_g[incoming,:STEPS,:],l2_cache_ctrl=old_load)
                                            T.copy(betas[cache,source_head,:8],pre_beta[incoming,:],l2_cache_ctrl=old_load)
                                    T.ascend_set_flag("MTE2_V",incoming)
                                if phase>0:
                                    current = (phase-1)%2
                                    pair_id = start_pair+(phase-1)
                                    req = group*requests+aiv_row(bx,pair_id,sub)
                                    head = aiv_head(pair_id)
                                    taken = T.if_then_else(req<ac_n,accepts[req*aw],0)
                                    accepted = T.min(T.max(taken,0),length)
                                    T.ascend_wait_flag("MTE2_V",current)
                                    if accepted>0:
                                        first, active, count = window(req,loc,loc_n,lw,tokens,packed2d)
                                        slot = T.if_then_else(req<si_n,slots[req*sw],-1)
                                        ring = T.if_then_else(ri_n<0,slot,T.if_then_else(req<ri_n,rings[req*rw],-1))
                                        track = T.if_then_else(req<tr_n,tracks[req*tw],-1)
                                        at = T.if_then_else(req<tr_n,track_steps[req*pw],-1)
                                        if active>0 and slot>=0 and slot>pad and slot<nstate and ring>=0 and ring>pad and ring<nring:
                                            if accepted<=STEPS and (track<0 or track<=pad or track>=nstate or at<0 or at>=accepted):
                                                if single or accepted==1:
                                                    replay_one(pre_state,pre_ring,pre_g,pre_beta,current)
                                                elif accepted<=3:
                                                    neutral_tail(pre_ring,pre_g,pre_beta,accepted,3,current)
                                                    replay_three(pre_state,pre_ring,pre_g,pre_beta,current,reduced,uv,coefficients)
                                                else:
                                                    neutral_tail(pre_ring,pre_g,pre_beta,accepted,6,current)
                                                    replay_six(pre_state,pre_ring,pre_g,pre_beta,current,reduced,uv,coefficients,6,False)
                                                event("V_MTE3")
                                                T.copy(pre_state[current,:],state[slot,0,head,:],l2_cache_ctrl=ck_store)
                                            else:
                                                restore(matrix,packed,state,slot,0,head)
                                                replay_prefix(matrix,packed,state,slot,head,ring,length,accepted,
                                                              track,at,nstate,pad,values,keys,rates,betas,
                                                              previous,old_g,old_beta,y)
                                                event("V_MTE2")
                                    T.ascend_set_flag("MTE3_MTE2",current)
                            for free in T.Unroll(2,explicit=True):
                                T.ascend_wait_flag("MTE3_MTE2",free)
                            event("V_MTE2")
                # On B128 S6 the same pair of vector workers owns three heads
                # across four 32-request groups. All replay reads have drained.
                # Reuse the rate scratch for dt and keep 3 x 3 filters in UB.
                if quarter_rs:
                    event("V_MTE2")
                    head0 = (bx//8)*3
                    if (aux_flags & 2)!=0:
                        T.copy(dt16[head0*128:head0*128+384],tmp16[:384])
                        event("MTE2_V")
                        unpack_aux(tmp16,bias_cache,6)
                        T.ascend_pipe_barrier("PIPE_V")
                    else:
                        T.copy(dt[head0*128:head0*128+384],bias_cache[:384])
                        event("MTE2_V")
                    if filter_layout==3 and (aux_flags & 8)==0:
                        # Three adjacent [128,4] heads per projection. Reuse
                        # the retired replay banks until the first input DMA.
                        for part in T.Unroll(3,explicit=True):
                            base = part*filter_stride+head0*512
                            T.copy(wconv[base:base+1536],resident[part*1536:(part+1)*1536])
                        event("MTE2_V")
                        with T.SimdVF():
                            mask = S.pset(32,"PAT_ALL")
                            for i in range(18):
                                off = i*256
                                dst = (i//2%3)*12+(i//6)*4
                                col = (i%2)*64
                                a, b = S.vdintlv(
                                    S.vcvt(S.vld(resident[off],"UNPK_B16"),"float32",mask),
                                    S.vcvt(S.vld(resident[off+64],"UNPK_B16"),"float32",mask))
                                c, d = S.vdintlv(
                                    S.vcvt(S.vld(resident[off+128],"UNPK_B16"),"float32",mask),
                                    S.vcvt(S.vld(resident[off+192],"UNPK_B16"),"float32",mask))
                                k0, k2 = S.vdintlv(a,c)
                                k1, k3 = S.vdintlv(b,d)
                                S.vsts(filters[dst,col],k0,mask,"NORM_B32")
                                S.vsts(filters[dst+1,col],k1,mask,"NORM_B32")
                                S.vsts(filters[dst+2,col],k2,mask,"NORM_B32")
                                S.vsts(filters[dst+3,col],k3,mask,"NORM_B32")
                        event("V_MTE2")
                    else:
                        for lead in T.serial(3):
                            for p in T.serial(3):
                                load_filter(wconv,wconv32,tmp16,flat32,filters,filter_layout,
                                            aux_flags & 8,filter_stride,p,head0+lead,lead*12+4*p)
                    load_aux(norm,norm16,norm_w,tmp16,0,D,aux_flags & 4)
                    load_aux(alog,alog16,log_a,tmp16,0,N,aux_flags & 1)
                # Replay all previous prefixes under the leading Cube
                # projections. Prepare the next group before solving the
                # previous one. Each request owns its own state and ring.
                # Two work slots, always consume A0 A1 C0 A2 C1 A3 C2 C3.
                # A0 A1 C0 / A2 C1 C2 to make the first O tile ready before H2.
                for tick in T.serial(8 if quarter_rs else 16 if burst else groups+1 if overlap else groups):
                    if (tick<4) if quarter_rs else (tick<4 or (6<=tick and tick<8) or (10<=tick and tick<12)) if burst else tick<groups:
                        group = tick if quarter_rs else tick-2*(tick//4) if burst else tick
                        if not quarter_rs:
                            load_aux(norm,norm16,norm_w,tmp16,0,D,aux_flags & 4)
                            load_aux(alog,alog16,log_a,tmp16,0,N,aux_flags & 1)
                        for wave in T.serial(0,waves):
                            if (not burst or group%2==0):
                                stage = group//2 if burst else (group%3)
                                T.ascend_cross_core_wait_flag(4,"PIPE_S",stage)
                                event("S_MTE2")
                                T.ascend_sync_inter_arrive("PIPE_MTE2",stage+4)
                                T.ascend_sync_inter_wait("PIPE_S",stage+4)
                                event("S_MTE2")
                            # Two disjoint input slots in the 128-row BF16 buffer.
                            # Rows 0..26 are the three convolution windows, 32..37
                            # the decay logits, 40..45 beta, 48..53 the SchB gate.
                            for free in T.Unroll(2,explicit=True):
                                T.ascend_set_flag("V_MTE2",free)
                                T.ascend_set_flag("MTE3_MTE2",free)
                            T.ascend_set_flag("MTE3_V",3)
                            for step in T.serial(pairs_per_unit+1):
                                if step<pairs_per_unit:
                                    h = aiv_head((start_pair+step))
                                    req = group*requests+aiv_row(bx,(start_pair+step),sub)
                                    first, active, count = window(req,loc,loc_n,lw,tokens,packed2d)
                                    conv_slot = conv_ids[rank_row(req)] if fixed_rows else T.if_then_else(req<ci_n,conv_ids[rank_row(req)*cw],-1)
                                    previous_conv = conv_accepts[rank_row(req)] if fixed_rows else T.if_then_else(req<ca_n,conv_accepts[rank_row(req)*caw],1)
                                    off = T.max(0,T.min(previous_conv-1,clen-3))
                                    base = (step%2)*64
                                    T.ascend_wait_flag("V_MTE2",step%2)
                                    T.ascend_wait_flag("MTE3_MTE2",step%2)
                                    if packed2d!=0:
                                        # RC6 pads physical beta rows to sigmoid(0)
                                        # only for packed requests.
                                        with T.SimdVF():
                                            mask = S.pset(16,"PAT_VL128")
                                            zero = S.vdup(T.float32(0.),"float32")
                                            for t in range(6):
                                                S.vsts(io_rows[base+40+t,0],T.reinterpret(zero,"bfloat16x128"),mask,"NORM_B16")
                                        event("V_MTE2")
                                    if count>0:
                                        T.copy(mid[2,first:first+count,:(16)],io_rows[base+40:base+40+count,:(16)])
                                        if burst:
                                            T.copy(T.view(projected,(total,5*N*D))[first:first+count,(3*N+h)*D:(3*N+h+1)*D],io_rows[base+32:base+32+count,:])
                                        else:
                                            T.copy(projected[h,3,first:first+count,:],io_rows[base+32:base+32+count,:])
                                        if single or mode==1:
                                            if burst:
                                                T.copy(T.view(projected,(total,5*N*D))[first:first+count,(4*N+h)*D:(4*N+h+1)*D],io_rows[base+48:base+48+count,:])
                                            else:
                                                T.copy(projected[h,4,first:first+count,:],io_rows[base+48:base+48+count,:])
                                    if single and mode==2:
                                        checkpoint = slots[rank_row(req)] if fixed_rows else T.if_then_else(req<si_n,slots[rank_row(req)*sw],-1)
                                        if active>0 and checkpoint>=0 and checkpoint>pad and checkpoint<nstate:
                                            T.copy(state[checkpoint,0,h,:],pre_state[step%2,:])
                                    if active>0 and conv_slot>=0 and conv_slot>pad and conv_slot<pool_size:
                                        for p in T.serial(3):
                                            pos = (p*N+h)*D
                                            at = base+p*9
                                            T.copy(conv[conv_slot,off:off+3,pos:pos+D],io_rows[at:at+3,:])
                                            if burst:
                                                T.copy(T.view(projected,(total,5*N*D))[first:first+active,(p*N+h)*D:(p*N+h+1)*D],io_rows[at+3:at+3+active,:])
                                            else:
                                                T.copy(projected[h,p,first:first+active,:],io_rows[at+3:at+3+active,:])
                                        event("MTE2_MTE3")
                                        for p in T.serial(3):
                                            pos = (p*N+h)*D
                                            at = base+p*9
                                            T.copy(io_rows[at+1:at+3+active,:],conv[conv_slot,:active+2,pos:pos+D])
                                    # The Vector and history store can read together.
                                    T.ascend_set_flag("MTE2_V",step%2)
                                    T.ascend_set_flag("MTE3_MTE2",step%2)
                                if step>0:
                                    h = aiv_head((start_pair+(step-1)))
                                    req = group*requests+aiv_row(bx,(start_pair+(step-1)),sub)
                                    current = (step-1)%2
                                    if not quarter_rs and (step==1 or (start_pair+step-1)%apairs==0):
                                        # Direct FP32 copies overwrite the same bias
                                        # tile consumed by dense_decay. At the final
                                        # step no next-input fence retires that read.
                                        if step>1 and (aux_flags & 2)==0:
                                            event("V_MTE2")
                                        load_aux(dt,dt16,bias,tmp16,h*128,D,aux_flags & 2)
                                        for p in T.serial(3):
                                            load_filter(wconv,wconv32,tmp16,flat32,filters,filter_layout,
                                                        aux_flags & 8,filter_stride,p,h,4*p)
                                    first, active, count = window(req,loc,loc_n,lw,tokens,packed2d)
                                    slot = slots[rank_row(req)] if fixed_rows else T.if_then_else(req<si_n,slots[rank_row(req)*sw],-1)
                                    src_slot = T.if_then_else(req<ii_n,init_ids[req*iw],-1)
                                    ring = slot if fixed_rows else T.if_then_else(ri_n<0,slot,T.if_then_else(req<ri_n,rings[rank_row(req)*rw],-1))
                                    conv_slot = conv_ids[rank_row(req)] if fixed_rows else T.if_then_else(req<ci_n,conv_ids[rank_row(req)*cw],-1)
                                    valid_state = active>0 and T.if_then_else(mode==1,
                                        src_slot>=0 and src_slot>pad and src_slot<ninit,
                                        slot>=0 and slot>pad and slot<nstate)
                                    valid_conv = active>0 and conv_slot>=0 and conv_slot>pad and conv_slot<pool_size
                                    T.ascend_wait_flag("MTE2_V",current)
                                    T.ascend_wait_flag("MTE3_V",3)
                                    dense_conv(io_rows,filters,acts,valid_conv,current*64,STEPS,((step-1)//2)*12 if quarter_rs else 0)
                                    dense_decay(io_rows,log_a,bias_cache if quarter_rs else bias,g,beta,h,lower_bound,current*64,STEPS,((step-1)//2)*128 if quarter_rs else 0)
                                    if mode==1:
                                        T.ascend_pipe_barrier("PIPE_V")
                                        clear_tile(tile)
                                        if valid_state:
                                            # In SchB the replay slots are two alternating
                                            # output buffers. Keep the carry live only in FP32.
                                            T.copy(initial16[src_slot,h,:],pre_state[0,:])
                                            snapshot_terms(acts,g,reduced,dual,coefficients,active,True)
                                            event("MTE2_V")
                                            snapshot_initial(pre_state,matrix,reduced,uv,0,True)
                                            for bank in T.Unroll(2,explicit=True):
                                                T.ascend_set_flag("MTE3_V",bank)
                                            for t in T.serial(active):
                                                snapshot_delta(acts,beta,coefficients,uv,y,t,scale,True)
                                                T.ascend_wait_flag("MTE3_V",t%2)
                                                if t+1<active:
                                                    snapshot_rows(matrix,pre_state,g,reduced,dual,uv,t,True)
                                                else:
                                                    snapshot_rows(matrix,pre_state,g,reduced,dual,uv,t,False)
                                                if slot>=0 and slot>pad and slot<nstate:
                                                    event("V_MTE3")
                                                    T.copy(pre_state[t%2,:],state[slot,t,h,:])
                                                T.ascend_set_flag("MTE3_V",t%2)
                                            for bank in T.Unroll(2,explicit=True):
                                                T.ascend_wait_flag("MTE3_V",bank)
                                            event("V_MTE2")
                                            gate_output(y,norm_w,io_rows,tile,eps,active,current*64+48)
                                        T.ascend_set_flag("V_MTE2",current)
                                        publish_panel(tile,panel_q,words,stripes,pairs,staged,sc,h,first,count,alg,False,group)
                                    elif single:
                                        # One-token ReplaySSM reads its committed checkpoint locally.
                                        # The just-evaluated state never becomes the checkpoint here.
                                        T.ascend_pipe_barrier("PIPE_V")
                                        clear_tile(tile)
                                        if valid_state:
                                            if ring>=0 and ring>pad and ring<nring:
                                                event("V_MTE3")
                                                T.copy(acts[2,:1,:],values[ring,h,:1,:])
                                                T.copy(acts[1,:1,:],keys[ring,h,:1,:])
                                                T.copy(g[:1,:],rates[ring,h,:1,:])
                                                T.copy(beta[:],betas[ring,h,:8])
                                            # One read of the prefetched BF16 checkpoint for both
                                            # decay-weighted dots. Y needs no materialized H_new.
                                            # Keep raw g live for the outstanding ring store.
                                            snapshot_terms(acts,g,reduced,dual,coefficients,1,False)
                                            snapshot_initial(pre_state,matrix,reduced,uv,current,False)
                                            snapshot_delta(acts,beta,coefficients,uv,y,0,scale,False)
                                            gate_output(y,norm_w,io_rows,tile,eps,active,current*64+48)
                                        T.ascend_set_flag("V_MTE2",current)
                                        publish_panel(tile,panel_q,words,stripes,pairs,staged,sc,h,first,count,alg,False,group)
                                    else:
                                        T.ascend_set_flag("V_MTE2",current)
                                        if valid_state:
                                            if ring>=0 and ring>pad and ring<nring:
                                                event("V_MTE3")
                                                T.copy(acts[2,:active,:],values[ring,h,:active,:])
                                                T.copy(acts[1,:active,:],keys[ring,h,:active,:])
                                                T.copy(g[:active,:],rates[ring,h,:active,:])
                                                T.copy(beta[:],betas[ring,h,:8])
                                            if quarter_rs:
                                                factors(acts,g,beta,reduced,dual,split,local_coef,True,128+(group*6+step-1)*6,True)
                                            else:
                                                factors(acts,g,beta,reduced,dual,split,coefficients,True,0,False)
                                            event("V_MTE3")
                                            T.copy(split,T.view(kq,((batch,N,32,128) if fused_fix else (N,batch,32,128)))[
                                                req if fused_fix else h,h if fused_fix else req,:,:],l2_cache_ctrl=intermediate)
                                            if not quarter_rs:
                                                T.copy(coefficients,factors_gm[h,req,:,:],l2_cache_ctrl=intermediate)
                                            publish_value(acts,projected,first,active,h)
                                    T.ascend_set_flag("MTE3_V",3)
                            for free in T.Unroll(2,explicit=True):
                                T.ascend_wait_flag("V_MTE2",free)
                                T.ascend_wait_flag("MTE3_MTE2",free)
                            T.ascend_wait_flag("MTE3_V",3)
                            # All AIVs rendezvous, including the inactive pairs.
                            if quarter_rs:
                                if mode==2:
                                    T.ascend_cross_core_set_flag(4,"PIPE_MTE3",group+8)
                                else:
                                    ready(group)
                            elif not burst or group%2==1:
                                if not single and mode==2:
                                    T.ascend_cross_core_set_flag(4,"PIPE_MTE3",group//2+8 if burst else (group%3+10))
                                else:
                                    ready(group//2 if burst else (group%3))
                    if not single and mode==2 and ((4<=tick) if quarter_rs else ((4<=tick and tick<6) or (8<=tick and tick<10) or tick>=12) if burst else not overlap or tick>0):
                        solved = (tick-4 if quarter_rs else tick-2-2*(tick//4)
                                  if burst else tick-1 if overlap else tick)
                        for panel in T.serial(0,waves):
                            if not burst or solved%2==0:
                                T.ascend_cross_core_wait_flag(4,"PIPE_MTE2",12+solved//2 if burst else (solved%3+13))
                            for free in T.Unroll(2,explicit=True):
                                T.ascend_set_flag("V_MTE2",free)
                            T.ascend_set_flag("MTE3_V",3)
                            for step in T.serial(pairs_per_unit+1):
                                if step<pairs_per_unit:
                                    h = aiv_head((start_pair+step))
                                    req = solved*requests+aiv_row(bx,(start_pair+step),sub)
                                    first, active, count = window(req,loc,loc_n,lw,tokens,packed2d)
                                    slot = slots[rank_row(req)] if fixed_rows else T.if_then_else(req<si_n,slots[rank_row(req)*sw],-1)
                                    T.ascend_wait_flag("V_MTE2",step%2)
                                    if active>0 and slot>=0 and slot>pad and slot<nstate:
                                        if quarter_rs:
                                            T.copy(T.view(kq,(batch,4,16,384),dtype="float32")[
                                                req,h//3,:,h%3*128:h%3*128+128],read_uv[step%2,:16,:])
                                        else:
                                            T.copy(T.view(kq,((batch,N,16,128) if fused_fix else (N,batch,16,128)),dtype="float32")[
                                                req if fused_fix else h,h if fused_fix else req,:,:],read_uv[step%2,:16,:])
                                        if not quarter_rs:
                                            T.copy(factors_gm[h,req,:,:],read_coef[step%2,128:134,:])
                                        base = (step%2)*128
                                        if burst:
                                            T.copy(T.view(projected,(total,5*N*D))[first:first+active,(2*N+h)*D:(2*N+h+1)*D],inputs[base:base+active,:])
                                        else:
                                            T.copy(projected[h,2,first:first+active,:],inputs[base:base+active,:])
                                        if burst:
                                            T.copy(T.view(projected,(total,5*N*D))[first:first+active,(4*N+h)*D:(4*N+h+1)*D],inputs[base+8:base+8+active,:])
                                        else:
                                            T.copy(projected[h,4,first:first+active,:],inputs[base+8:base+8+active,:])
                                    T.ascend_set_flag("MTE2_V",step%2)
                                if step>0:
                                    current = (step-1)%2
                                    h = aiv_head((start_pair+(step-1)))
                                    req = solved*requests+aiv_row(bx,(start_pair+(step-1)),sub)
                                    first, active, count = window(req,loc,loc_n,lw,tokens,packed2d)
                                    slot = slots[rank_row(req)] if fixed_rows else T.if_then_else(req<si_n,slots[rank_row(req)*sw],-1)
                                    T.ascend_wait_flag("MTE2_V",current)
                                    # Only live, full six-row tiles overwrite everything read by the quantizer.
                                    if not quarter_rs or active!=6 or slot<0 or slot<=pad or slot>=nstate:
                                        clear_tile(tile)
                                    if active>0 and slot>=0 and slot>pad and slot<nstate:
                                        if quarter_rs and active==6:
                                            solve_gated_six(read_uv,local_coef,inputs,norm_w,tile,scale,eps,current,solved*6+step-1)
                                        else:
                                            if quarter_rs:
                                                solve(read_uv,local_coef,inputs,y,scale,current,128+(solved*6+step-1)*6)
                                            else:
                                                solve(read_uv,T.view(matrix,(1024,16)),inputs,y,scale,current,512*current+128)
                                            gate_output(y,norm_w,inputs,tile,eps,active,current*128+8)
                                    T.ascend_set_flag("V_MTE2",current)
                                    publish_panel(tile,panel_q,words,stripes,pairs,staged,sc,h,first,count,alg,True,solved)
                            T.ascend_wait_flag("MTE3_V",3)
                            for free in T.Unroll(2,explicit=True):
                                T.ascend_wait_flag("V_MTE2",free)
                            if quarter_rs or not burst or solved%2==1:
                                ready(solved if quarter_rs else solved//2 if burst else (solved%3))
                T.ascend_pipe_barrier("PIPE_ALL")
                if quarter_rs:
                    # Eight signal workers rendezvous on the next quarter while
                    # 56 data workers reduce the previous 24 rows of each rank.
                    for quarter in T.serial(4):
                        T.ascend_cross_core_wait_flag(4,"PIPE_MTE2",quarter)
                        event("MTE2_S")
                        rendezvous(worker,rank,2-quarter%2,flags,ones,resident,addresses,True)
                        if worker>=8:
                            scatter(local_out,resident,packed,worker,rank,quarter,local,p1,p2,p3,p4,p5,p6,p7)
                            event("V_MTE2")
                            event("MTE3_V")
                else:
                    T.ascend_cross_core_wait_flag(4,"PIPE_MTE2",7)
                    event("MTE2_S")
                    rendezvous(worker,rank,1,flags,ones,resident,addresses,True)
                    if worker<56:
                        recv = T.view(resident,(8,4096))
                        for step in T.serial(LOCAL//(56*STRIPE)):
                            offset = (step*56+worker)*STRIPE
                            src = PARTIAL_BASE//2 + rank*LOCAL + offset
                            read_partials(recv,src,0,local,p1,p2,p3,p4,p5,p6,p7)
                            reduce_chunk(recv,packed,0,0)
                            event("V_MTE3")
                            T.copy(packed[:STRIPE],local_out[offset:offset+STRIPE])
                            event("V_MTE2")
                            event("MTE3_V")
    if not bf16_input:
        return mega_kda_tp8
    fixed = dict(packed2d=0, mode=2, pad=-1, alg=0, aux_flags=4)
    if not quarter_rs:
        fixed['local_sc'] = 0
    return mega_kda_tp8.specialize({v: fixed[v.name] for v in mega_kda_tp8.params if v.name in fixed})


if __name__ == "__main__":
    from pathlib import Path
    from tilelang.contrib import bisheng
    from tilelang.env import TILELANG_TEMPLATE_PATH

    batch = int(os.environ.get("BATCH", "128"))
    steps = int(os.environ.get("STEPS", "6"))
    with tilelang.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}):
        module = tilelang.lower(mega_kda_tp(batch=batch, steps=steps), target="ascend")
    Path("tp8.host.tir").write_text(module.host_mod.script())
    Path("tp8.asc").write_text(module.kernel_source)
    image = bisheng.compile_ascend(module.kernel_source,
                                   npu_arch="dav-3510", options=["-I"+TILELANG_TEMPLATE_PATH])
    Path("tp8.aibin").write_bytes(bytes(image))
