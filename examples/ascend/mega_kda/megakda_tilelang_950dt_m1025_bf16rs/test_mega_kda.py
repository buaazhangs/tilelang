"""Ascend 950DT, TP8. Run from this directory after loading CANN and TileLang.

    torchrun --master-addr=127.0.0.1 --master-port=29453 --nproc-per-node=8 test_mega_kda.py
    torchrun --master-addr=127.0.0.1 --master-port=29453 --nproc-per-node=8 test_mega_kda.py --iters 0

The default checks B128 S6 ReplaySSM, a small non-Replay case with pad=2,
then profiles the full B128 S6 call. Use --iters 0 for correctness only.
"""
import argparse
import csv
import os
from pathlib import Path
import tempfile
import mega_kda_tilelang as kda
import math
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu
H_DIM, N_HEADS, HEAD_DIM, P_DIM, GATE_RANK, CONV_L, RING_L = 7168, 12, 128, 1536, 128, 10, 8

def quant_mxfp8(x_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    q, sc = torch_npu.npu_dynamic_mx_quant(
        x_bf16, axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn
    )
    return q.contiguous(), sc.contiguous()


def dequant_mxfp8(q: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
    sc_flat = sc.reshape(*q.shape[:-1], q.shape[-1] // 32)
    qf = q.float().view(*q.shape[:-1], q.shape[-1] // 32, 32)
    exp = sc_flat.to(torch.int32) - 127
    scale = torch.pow(2.0, exp.float()).unsqueeze(-1)
    return (qf * scale).reshape(q.shape)


def sc2d(s: torch.Tensor) -> torch.Tensor:
    return s.reshape(s.shape[0], -1).contiguous()


def make_weights(rank: int, dev: torch.device, seed: int = 6200) -> Dict[str, torch.Tensor]:
    torch.manual_seed(seed + rank * 41)
    rn = lambda sh: (torch.randn(sh, device=dev, dtype=torch.bfloat16) * 0.03).contiguous()
    wq, wqs = quant_mxfp8(rn((3 * P_DIM, H_DIM)))
    wfa, wfas = quant_mxfp8(rn((128, H_DIM)))
    wfb = rn((P_DIM, 128))
    wb, wbs = quant_mxfp8(rn((N_HEADS, H_DIM)))
    wga, wgas = quant_mxfp8(rn((GATE_RANK, H_DIM)))
    wgb = rn((P_DIM, GATE_RANK))
    wo, wos = quant_mxfp8(rn((H_DIM, P_DIM)))
    w_nd = dict(
        w_qkv=wq, w_qkv_sc=sc2d(wqs),
        w_fa=wfa, w_fa_sc=sc2d(wfas),
        w_fb=wfb,
        w_beta=wb, w_beta_sc=sc2d(wbs),
        w_ga=wga, w_ga_sc=sc2d(wgas),
        w_gb=wgb,
        w_o=wo, w_o_sc=sc2d(wos),
        w_norm=(torch.ones(HEAD_DIM, device=dev, dtype=torch.bfloat16)
                + torch.randn(HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.05).contiguous(),
        w_conv=(torch.randn(3 * P_DIM, 1, 4, device=dev, dtype=torch.bfloat16) * 0.05).contiguous(),
        a_log=(-torch.rand(N_HEADS, device=dev, dtype=torch.float32) * 1.5 - 0.5).contiguous(),
        dt_bias=(torch.randn(P_DIM, device=dev, dtype=torch.float32) * 0.1).contiguous(),
    )
    return w_nd


def make_states(rank: int, dev: torch.device, seed: int, pool: int = 300) -> Dict[str, torch.Tensor]:
    torch.manual_seed(seed + rank * 19)
    return dict(
        conv=(torch.randn(pool, CONV_L, 3 * P_DIM, device=dev, dtype=torch.bfloat16) * 0.05).contiguous(),
        rec=(torch.randn(pool, N_HEADS, HEAD_DIM, HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.05).contiguous(),
        rv=(torch.randn(pool, N_HEADS, RING_L, HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.05).contiguous(),
        rk=(torch.randn(pool, N_HEADS, RING_L, HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.05).contiguous(),
        rg=(-torch.rand(pool, N_HEADS, RING_L, HEAD_DIM, device=dev, dtype=torch.float32) * 0.5).contiguous(),
        rb=(torch.rand(pool, N_HEADS, RING_L, device=dev, dtype=torch.float32) * 0.5).contiguous(),
    )


def clone_states(st: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in st.items()}


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float(torch.linalg.norm(af - bf) / (torch.linalg.norm(bf) + 1e-8))


def pytorch_fp32_step(
    x_loc_fp8: torch.Tensor,
    x_loc_sc: torch.Tensor,
    W_nd: Dict[str, torch.Tensor],
    st: Dict[str, torch.Tensor],
    slots_t: torch.Tensor,
    cacc_t: torch.Tensor,
    nacc_t: torch.Tensor,
    per_rank: List[int],
    rank: int,
    ws: int,
    B: int,
    S: int,
    tp_mode: bool,
    *,
    conv_slots_t: Optional[torch.Tensor] = None,
    ssm_slots_t: Optional[torch.Tensor] = None,
    ring_slots_t: Optional[torch.Tensor] = None,
    pad_slot_id: int = -1,
    return_fp32_sum: bool = False,
) -> torch.Tensor:
    """Pure-PyTorch FP32 reference supporting arbitrary B, S in [1..8], conv_l>=S+2, cacc, acc in [0..8]."""
    dev = x_loc_fp8.device
    bl = B // ws if tp_mode else B
    local_rows = bl * S
    conv_l = st["conv"].shape[1]
    pool_c, pool_s, pool_r = st["conv"].shape[0], st["rec"].shape[0], st["rv"].shape[0]

    c_raw = (slots_t if conv_slots_t is None else conv_slots_t).to(torch.long).cpu().tolist()
    s_raw = (slots_t if ssm_slots_t is None else ssm_slots_t).to(torch.long).cpu().tolist()
    r_raw = (s_raw if ring_slots_t is None else ring_slots_t.to(torch.long).cpu().tolist())
    c_slots = [v if (0 <= v < pool_c and v > pad_slot_id) else -1 for v in c_raw]
    s_slots = [v if (0 <= v < pool_s and v > pad_slot_id) else -1 for v in s_raw]
    r_slots = [v if (0 <= v < pool_r and v > pad_slot_id) else -1 for v in r_raw]

    x_clean_u8 = x_loc_fp8.view(torch.uint8).reshape(bl, S, H_DIM).clone()
    s_clean_u8 = x_loc_sc.reshape(bl, S, H_DIM // 32).clone()
    if tp_mode:
        for lb in range(bl):
            gb = rank * bl + lb
            if c_slots[gb] < 0 and s_slots[gb] < 0:
                x_clean_u8[lb].zero_()
                s_clean_u8[lb].zero_()
        x_list = [torch.empty((local_rows, H_DIM), dtype=torch.uint8) for _ in range(ws)]
        s_list = [torch.empty((local_rows, H_DIM // 32), dtype=torch.uint8) for _ in range(ws)]
        dist.all_gather(x_list, x_clean_u8.reshape(local_rows, H_DIM).cpu())
        dist.all_gather(s_list, s_clean_u8.reshape(local_rows, H_DIM // 32).cpu())
        x_all = torch.cat(x_list, dim=0).to(dev).view(torch.float8_e4m3fn)
        s_all = torch.cat(s_list, dim=0).to(dev)
    else:
        for b in range(B):
            if c_slots[b] < 0 and s_slots[b] < 0:
                x_clean_u8[b].zero_()
                s_clean_u8[b].zero_()
        x_all = x_clean_u8.reshape(local_rows, H_DIM).view(torch.float8_e4m3fn)
        s_all = s_clean_u8.reshape(local_rows, H_DIM // 32)

    xf = dequant_mxfp8(x_all, s_all)
    raw_qkv = (xf @ dequant_mxfp8(W_nd["w_qkv"], W_nd["w_qkv_sc"]).T).to(torch.bfloat16).view(B, S, 3 * P_DIM).float()
    fa = (xf @ dequant_mxfp8(W_nd["w_fa"], W_nd["w_fa_sc"]).T).to(torch.bfloat16).float()
    decay_raw = (fa @ W_nd["w_fb"].float().T).to(torch.bfloat16).view(B, S, N_HEADS, HEAD_DIM).float()
    beta_raw = (xf @ dequant_mxfp8(W_nd["w_beta"], W_nd["w_beta_sc"]).T).to(torch.bfloat16).view(B, S, N_HEADS).float()
    ga = (xf @ dequant_mxfp8(W_nd["w_ga"], W_nd["w_ga_sc"]).T).to(torch.bfloat16).float()
    gate_raw = (ga @ W_nd["w_gb"].float().T).to(torch.bfloat16).view(B, S, N_HEADS, HEAD_DIM).float()

    wc = W_nd["w_conv"].float().view(3 * P_DIM, 4)
    ea = torch.exp(W_nd["a_log"].float())
    dt_bias = W_nd["dt_bias"].float()
    norm_w = W_nd["w_norm"].float()
    scale = 1.0 / math.sqrt(HEAD_DIM)

    cacc_cpu = cacc_t.cpu().tolist()
    nacc_cpu = nacc_t.cpu().tolist()
    valid_b = [b for b in range(B) if c_slots[b] >= 0 and s_slots[b] >= 0]
    vb_t = torch.tensor(valid_b, device=dev, dtype=torch.long)
    vc_slots = torch.tensor([c_slots[b] for b in valid_b], device=dev, dtype=torch.long)
    vs_slots = torch.tensor([s_slots[b] for b in valid_b], device=dev, dtype=torch.long)
    vr_slots_list = [r_slots[b] for b in valid_b]
    vnacc = torch.tensor([nacc_cpu[b] if r_slots[b] >= 0 else 0 for b in valid_b], device=dev, dtype=torch.long)
    nv = len(valid_b)

    # Conv-only requests (c_slots >= 0, s_slots < 0)
    for b in range(B):
        if c_slots[b] >= 0 and s_slots[b] < 0:
            hoff = max(0, min(max(cacc_cpu[b] - 1, 0), conv_l - 3))
            hist1 = st["conv"][c_slots[b], hoff:hoff + 3, :].float()
            cat1 = torch.cat([hist1, raw_qkv[b]], dim=0)
            wb_rows = min(S + 2, conv_l)
            st["conv"][c_slots[b], :wb_rows, :] = cat1[1:1 + wb_rows, :].to(torch.bfloat16)

    y_out = torch.zeros(B, S, N_HEADS, HEAD_DIM, device=dev, dtype=torch.float32)

    if nv > 0:
        hist_list = []
        for b in valid_b:
            hoff = max(0, min(max(cacc_cpu[b] - 1, 0), conv_l - 3))
            hist_list.append(st["conv"][c_slots[b], hoff:hoff + 3, :].float())
        hist = torch.stack(hist_list, dim=0)
        rq_v = raw_qkv[vb_t]
        cat = torch.cat([hist, rq_v], dim=1)
        wb_rows = min(S + 2, conv_l)
        st["conv"][vc_slots, :wb_rows, :] = cat[:, 1:1 + wb_rows, :].to(torch.bfloat16)
        conv_y = torch.stack([(cat[:, t:t + 4, :] * wc.T.unsqueeze(0)).sum(dim=1) for t in range(S)], dim=1)
        conv_y = F.silu(conv_y).to(torch.bfloat16).float()
        q_all = conv_y[:, :, :P_DIM].view(nv, S, N_HEADS, HEAD_DIM)
        k_all = conv_y[:, :, P_DIM:2 * P_DIM].view(nv, S, N_HEADS, HEAD_DIM)
        v_all = conv_y[:, :, 2 * P_DIM:].view(nv, S, N_HEADS, HEAD_DIM)

        rec = st["rec"][vs_slots].float()
        max_acc = min(int(vnacc.max().item()), RING_L)
        if max_acc > 0:
            vr_safe = torch.tensor([max(v, 0) for v in vr_slots_list], device=dev, dtype=torch.long)
            acc_v = vnacc.clamp(max=RING_L)
            for r in range(max_acc):
                mask = (acc_v > r).view(nv, 1, 1, 1)
                kr = st["rk"][vr_safe, :, r, :].float()
                kr = kr / torch.sqrt((kr * kr).sum(dim=-1, keepdim=True) + 1e-6)
                vr = st["rv"][vr_safe, :, r, :].float()
                gr = torch.exp(st["rg"][vr_safe, :, r, :].float())
                br = st["rb"][vr_safe, :, r].float().unsqueeze(-1)
                rec_n = rec * gr.unsqueeze(2)
                u = torch.einsum("bnvd,bnd->bnv", rec_n, kr)
                rec_n = rec_n + ((vr - u) * br).unsqueeze(-1) * kr.unsqueeze(2)
                rec = torch.where(mask, rec_n, rec)
            upd = (acc_v > 0).view(nv, 1, 1, 1)
            rec_st = torch.where(upd, rec.to(st["rec"].dtype), st["rec"][vs_slots])
            st["rec"][vs_slots] = rec_st
            rec = rec_st.float()

        dt_v = decay_raw[vb_t] + dt_bias.view(1, 1, N_HEADS, HEAD_DIM)
        g_all = -5.0 * torch.sigmoid(ea.view(1, 1, N_HEADS, 1) * dt_v)
        b_all = torch.sigmoid(beta_raw[vb_t])
        r_valid_idx = [i for i, rv in enumerate(vr_slots_list) if rv >= 0]
        if r_valid_idx:
            ri_t = torch.tensor(r_valid_idx, device=dev, dtype=torch.long)
            vr_v = torch.tensor([vr_slots_list[i] for i in r_valid_idx], device=dev, dtype=torch.long)
            st["rv"][vr_v, :, :S, :] = v_all[ri_t].permute(0, 2, 1, 3).to(torch.bfloat16)
            st["rk"][vr_v, :, :S, :] = k_all[ri_t].permute(0, 2, 1, 3).to(torch.bfloat16)
            st["rg"][vr_v, :, :S, :] = g_all[ri_t].permute(0, 2, 1, 3)
            st["rb"][vr_v, :, :S] = b_all[ri_t].permute(0, 2, 1)
            beta_wr_cnt = ((S + 7) // 8) * 8
            if beta_wr_cnt > S:
                st["rb"][vr_v, :, S:beta_wr_cnt] = 0.0

        yv = torch.zeros(nv, S, N_HEADS, HEAD_DIM, device=dev, dtype=torch.float32)
        for t in range(S):
            qt = q_all[:, t] / torch.sqrt((q_all[:, t] * q_all[:, t]).sum(dim=-1, keepdim=True) + 1e-6) * scale
            kt = k_all[:, t] / torch.sqrt((k_all[:, t] * k_all[:, t]).sum(dim=-1, keepdim=True) + 1e-6)
            vt = v_all[:, t]
            eg = torch.exp(g_all[:, t])
            bt = b_all[:, t].unsqueeze(-1)
            rec = rec * eg.unsqueeze(2)
            u = torch.einsum("bnvd,bnd->bnv", rec, kt)
            rec = rec + ((vt - u) * bt).unsqueeze(-1) * kt.unsqueeze(2)
            ot = torch.einsum("bnvd,bnd->bnv", rec, qt)
            rms = torch.sqrt((ot * ot).mean(dim=-1, keepdim=True) + 1e-5)
            yv[:, t] = ((ot / rms) * norm_w.view(1, 1, HEAD_DIM) * torch.sigmoid(gate_raw[vb_t, t])).to(torch.bfloat16).float()
        y_out[vb_t] = yv

    yq, ysc = quant_mxfp8(y_out.to(torch.bfloat16).view(B * S, P_DIM))
    partial = (dequant_mxfp8(yq, ysc) @ dequant_mxfp8(W_nd["w_o"], W_nd["w_o_sc"]).T).view(B, S, H_DIM)
    for b in range(B):
        if s_slots[b] < 0 or c_slots[b] < 0:
            partial[b].zero_()

    if not tp_mode:
        out_f32 = partial.reshape(B * S, H_DIM)
        return out_f32 if return_fp32_sum else out_f32.to(torch.bfloat16).float()

    # Each rank rounds its own O_proj partial before the FP32 reduction.
    partial_cpu = partial.to(torch.bfloat16).float().cpu()
    my_slices = None
    for tr in range(ws):
        sl = partial_cpu[tr * bl:(tr + 1) * bl].contiguous()
        g = [torch.empty_like(sl) for _ in range(ws)]
        dist.all_gather(g, sl)
        if tr == rank:
            my_slices = g
    sum_f32 = sum(my_slices).to(dev).reshape(local_rows, H_DIM)
    return sum_f32 if return_fp32_sum else sum_f32.to(torch.bfloat16).float()


def pytorch_fp32_nonreplay_step(
    x_loc_fp8: torch.Tensor,
    x_loc_sc: torch.Tensor,
    W_nd: Dict[str, torch.Tensor],
    conv_state: torch.Tensor,
    rec_state: torch.Tensor,
    conv_slots_t: torch.Tensor,
    ssm_slots_t: torch.Tensor,
    cacc_t: torch.Tensor,
    nacc_t: torch.Tensor,
    rank: int,
    ws: int,
    B: int,
    S: int,
    tp_mode: bool,
    *,
    init_src: Optional[torch.Tensor] = None,
    init_slots_t: Optional[torch.Tensor] = None,
    pad_slot_id: Optional[int] = None,
    return_fp32_sum: bool = False,
) -> torch.Tensor:
    """Pure-PyTorch FP32 reference for Non-ReplaySSM Single-Pool & Dual-Pool (4D/5D)."""
    dev = x_loc_fp8.device
    bl = B // ws if tp_mode else B
    local_rows = bl * S
    rec_is_5d = (rec_state.ndim == 5)
    has_init = (init_src is not None)
    pad_id = (0 if (not has_init and not rec_is_5d) else -1) if pad_slot_id is None else int(pad_slot_id)
    conv_l, pool_c, pool_s = conv_state.shape[1], conv_state.shape[0], rec_state.shape[0]
    pool_i = init_src.shape[0] if has_init else pool_s

    c_raw = conv_slots_t.to(torch.long).cpu().tolist()
    s_raw = ssm_slots_t.to(torch.long).cpu().tolist()
    cacc_cpu = cacc_t.to(torch.long).cpu().tolist()
    nacc_cpu = nacc_t.to(torch.long).cpu().tolist()
    c_slots = [v if (0 <= v < pool_c and v > pad_id) else -1 for v in c_raw]
    if has_init:
        i_raw = init_slots_t.to(torch.long).cpu().tolist()
        i_slots = [v if (0 <= v < pool_i and v > pad_id) else -1 for v in i_raw]
    else:
        i_slots = []
        for b in range(B):
            it0 = max(0, min(nacc_cpu[b] - 1, S - 1))
            v = s_raw[b] if rec_is_5d else s_raw[b * S + it0]
            i_slots.append(v if (0 <= v < pool_s and v > pad_id) else -1)

    x_clean_u8 = x_loc_fp8.view(torch.uint8).reshape(bl, S, H_DIM).clone()
    s_clean_u8 = x_loc_sc.reshape(bl, S, H_DIM // 32).clone()
    if tp_mode:
        for lb in range(bl):
            gb = rank * bl + lb
            if c_slots[gb] < 0 and i_slots[gb] < 0:
                x_clean_u8[lb].zero_(); s_clean_u8[lb].zero_()
        x_list = [torch.empty((local_rows, H_DIM), dtype=torch.uint8) for _ in range(ws)]
        s_list = [torch.empty((local_rows, H_DIM // 32), dtype=torch.uint8) for _ in range(ws)]
        dist.all_gather(x_list, x_clean_u8.reshape(local_rows, H_DIM).cpu())
        dist.all_gather(s_list, s_clean_u8.reshape(local_rows, H_DIM // 32).cpu())
        x_all = torch.cat(x_list, dim=0).to(dev).view(torch.float8_e4m3fn)
        s_all = torch.cat(s_list, dim=0).to(dev)
    else:
        for b in range(B):
            if c_slots[b] < 0 and i_slots[b] < 0:
                x_clean_u8[b].zero_(); s_clean_u8[b].zero_()
        x_all = x_clean_u8.reshape(local_rows, H_DIM).view(torch.float8_e4m3fn)
        s_all = s_clean_u8.reshape(local_rows, H_DIM // 32)

    xf = dequant_mxfp8(x_all, s_all)
    raw_qkv = (xf @ dequant_mxfp8(W_nd["w_qkv"], W_nd["w_qkv_sc"]).T).to(torch.bfloat16).view(B, S, 3 * P_DIM).float()
    fa = (xf @ dequant_mxfp8(W_nd["w_fa"], W_nd["w_fa_sc"]).T).to(torch.bfloat16).float()
    decay_raw = (fa @ W_nd["w_fb"].float().T).to(torch.bfloat16).view(B, S, N_HEADS, HEAD_DIM).float()
    beta_raw = (xf @ dequant_mxfp8(W_nd["w_beta"], W_nd["w_beta_sc"]).T).to(torch.bfloat16).view(B, S, N_HEADS).float()
    ga = (xf @ dequant_mxfp8(W_nd["w_ga"], W_nd["w_ga_sc"]).T).to(torch.bfloat16).float()
    gate_raw = (ga @ W_nd["w_gb"].float().T).to(torch.bfloat16).view(B, S, N_HEADS, HEAD_DIM).float()
    wc = W_nd["w_conv"].float().view(3 * P_DIM, 4)
    ea, dt_bias, norm_w = torch.exp(W_nd["a_log"].float()), W_nd["dt_bias"].float(), W_nd["w_norm"].float()
    scale = 1.0 / math.sqrt(HEAD_DIM)
    y_out = torch.zeros(B, S, N_HEADS, HEAD_DIM, device=dev, dtype=torch.float32)

    for b in range(B):
        csl, isl = c_slots[b], i_slots[b]
        if csl >= 0:
            hoff = max(0, min(max(cacc_cpu[b] - 1, 0), conv_l - 3))
            hist = conv_state[csl, hoff:hoff + 3, :].float()
            cat = torch.cat([hist, raw_qkv[b]], dim=0)
            wb = min(S + 2, conv_l)
            conv_state[csl, :wb, :] = cat[1:1 + wb, :].to(torch.bfloat16)
        else:
            cat = torch.cat([torch.zeros((3, 3 * P_DIM), device=dev, dtype=torch.float32), raw_qkv[b]], dim=0)
        if isl < 0:
            continue
        conv_y = F.silu(torch.stack([(cat[t:t + 4, :] * wc.T).sum(dim=0) for t in range(S)], dim=0)).to(torch.bfloat16).float()
        q_b, k_b, v_b = conv_y[:, :P_DIM].view(S, N_HEADS, HEAD_DIM), conv_y[:, P_DIM:2 * P_DIM].view(S, N_HEADS, HEAD_DIM), conv_y[:, 2 * P_DIM:].view(S, N_HEADS, HEAD_DIM)
        g_b = -5.0 * torch.sigmoid(ea.view(1, N_HEADS, 1) * (decay_raw[b] + dt_bias.view(1, N_HEADS, HEAD_DIM)))
        b_b = torch.sigmoid(beta_raw[b])
        init_t = max(0, min(nacc_cpu[b] - 1, S - 1))
        h = (init_src[isl] if has_init else (rec_state[isl, init_t] if rec_is_5d else rec_state[isl])).float().clone()
        for t in range(S):
            qt = q_b[t] / torch.sqrt((q_b[t] * q_b[t]).sum(dim=-1, keepdim=True) + 1e-6) * scale
            kt = k_b[t] / torch.sqrt((k_b[t] * k_b[t]).sum(dim=-1, keepdim=True) + 1e-6)
            h = h * torch.exp(g_b[t]).unsqueeze(1)
            u = torch.einsum("nvd,nd->nv", h, kt)
            h = h + ((v_b[t] - u) * b_b[t].unsqueeze(-1)).unsqueeze(-1) * kt.unsqueeze(1)
            if rec_is_5d:
                os5 = s_raw[b]
                if 0 <= os5 < pool_s and os5 > pad_id: rec_state[os5, t] = h.to(rec_state.dtype)
            else:
                os4 = s_raw[b * S + t]
                if 0 <= os4 < pool_s and os4 > pad_id: rec_state[os4] = h.to(rec_state.dtype)
            ot = torch.einsum("nvd,nd->nv", h, qt)
            rms = torch.sqrt((ot * ot).mean(dim=-1, keepdim=True) + 1e-5)
            y_out[b, t] = ((ot / rms) * norm_w.view(1, HEAD_DIM) * torch.sigmoid(gate_raw[b, t])).to(torch.bfloat16).float()

    yq, ysc = quant_mxfp8(y_out.to(torch.bfloat16).view(B * S, P_DIM))
    partial = (dequant_mxfp8(yq, ysc) @ dequant_mxfp8(W_nd["w_o"], W_nd["w_o_sc"]).T).view(B, S, H_DIM)
    for b in range(B):
        if i_slots[b] < 0: partial[b].zero_()
    if not tp_mode:
        out_f32 = partial.reshape(B * S, H_DIM)
        return out_f32 if return_fp32_sum else out_f32.to(torch.bfloat16).float()
    # Each rank rounds its own O_proj partial before the FP32 reduction.
    partial_cpu = partial.to(torch.bfloat16).float().cpu()
    my_slices = None
    for tr in range(ws):
        sl = partial_cpu[tr * bl:(tr + 1) * bl].contiguous()
        g = [torch.empty_like(sl) for _ in range(ws)]
        dist.all_gather(g, sl)
        if tr == rank: my_slices = g
    sum_f32 = sum(my_slices).to(dev).reshape(local_rows, H_DIM)
    return sum_f32 if return_fp32_sum else sum_f32.to(torch.bfloat16).float()


def run_kda(w, x, sc, states, conv, ssm, ca, na, steps, out, comm, replay):
    """One forward step. The kernel updates the supplied state tensors in place."""
    cache = {}
    if replay:
        cache = dict(replayssm_rawv=states["rv"], replayssm_rawk=states["rk"],
                     replayssm_g=states["rg"], replayssm_beta=states["rb"],
                     replayssm_ring_indices=ssm)
    return kda.mega_kda_tp(
        x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
        w["w_norm"], w["w_o"], w["w_conv"], states["conv"], states["rec"],
        conv, ssm, ca, na, w["a_log"], w["dt_bias"], HEAD_DIM ** -0.5, -5.0,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        qkv_projection_weight_scale=w["w_qkv_sc"],
        decay_projection_a_weight_scale=w["w_fa_sc"],
        beta_projection_weight_scale=w["w_beta_sc"],
        output_projection_weight_scale=w["w_o_sc"],
        output_gate_a_weight_scale=w["w_ga_sc"], hidden_states_scale=sc,
        pad_slot_id=-1 if replay else 2, seq_len=steps, out=out, comm=comm, **cache,
    )


def check_case(rank, dev, comm, weights, replay):
    b, s = (128, 6) if replay else (8, 2)
    rows = b * s // 8
    pool = b * (1 if replay else s) + 4
    states = make_states(rank, dev, 7100 + b, pool)
    if not replay:
        states = {k: states[k] for k in ("conv", "rec")}
    reference = clone_states(states)
    idx = dict(device=dev, dtype=torch.int32)
    conv = torch.arange(3, b + 3, **idx)
    ca = torch.ones(b, **idx)
    if replay:
        ssm = conv.clone()
        na = torch.tensor([0, 1, 3, 6] * (b // 4), **idx)
    else:
        # The first three requests are padded. A valid request also has
        # an invalid final destination, testing the write guard independently.
        conv = torch.arange(b, **idx)
        ssm = torch.tensor([0, 3, 1, 4, 2, 5, 6, 1, 7, 8, 9, 10, 11, 12, 13, 14], **idx)
        na = torch.ones(b, **idx)
        sentinels = {k: v[:3].clone() for k, v in states.items()}
    torch.manual_seed(9100 + rank * 71 + b * 13 + s * 7)
    x, sc = quant_mxfp8(torch.randn(rows, H_DIM, device=dev, dtype=torch.bfloat16) * 0.12)
    sc = sc.reshape(rows, -1)
    out = torch.full((rows, H_DIM), float("nan"), device=dev, dtype=torch.bfloat16)
    if replay:
        expected = pytorch_fp32_step(x, sc, weights, reference, ssm, ca, na,
                                     [b // 8] * 8, rank, 8, b, s, True, conv_slots_t=conv)
    else:
        expected = pytorch_fp32_nonreplay_step(
            x, sc, weights, reference["conv"], reference["rec"], conv, ssm,
            ca, na, rank, 8, b, s, True, pad_slot_id=2)
    def step():
        return run_kda(weights, x, sc, states, conv, ssm, ca, na, s, out, comm, replay)

    torch.npu.synchronize()
    dist.barrier()
    result = step()
    torch.npu.synchronize()
    metrics = {"out": rel_err(out, expected)}
    for key, value in states.items():
        active = slice(3, b + 3) if replay else slice(3, 8 if key == "conv" else 15)
        if key in ("rv", "rk", "rg", "rb"):
            active = (active, slice(None), slice(0, s))
        metrics[key] = rel_err(value[active], reference[key][active])
    metrics["bad_out"] = int(result.data_ptr() != out.data_ptr())
    if not replay:
        metrics["pad_write"] = int(any(not torch.equal(states[k][:3], v)
                                       for k, v in sentinels.items()))
        metrics["pad_out"] = int(rank < 3 and bool(torch.count_nonzero(out).item()))
    all_ranks = [None] * 8
    dist.all_gather_object(all_ranks, metrics)
    worst = {k: max(r[k] for r in all_ranks) for k in metrics}
    if rank == 0:
        print(f"B{b} S{s} replay={replay} max across ranks: {worst}", flush=True)
    for r in all_ranks:
        for k, value in r.items():
            limit = 0.015 if k in ("out", "rec") else (0.01 if k in states else 0)
            if not math.isfinite(value) or value > limit:
                raise AssertionError(f"{k}: {value} exceeds {limit}")
    return step


def profile_step(step, iters, stream, rank):
    # Capture all kernels in one call and exclude setup and warmup from the trace.
    prof = torch_npu.profiler
    for _ in range(3):
        step()
    torch.npu.synchronize()
    dist.barrier()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        step()
    for _ in range(3):
        graph.replay()
    torch.npu.synchronize()
    dist.barrier()
    with tempfile.TemporaryDirectory(prefix="mega_kda_") as tmp:
        with prof.profile(activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
                          on_trace_ready=prof.tensorboard_trace_handler(tmp)):
            dist.barrier()
            for _ in range(iters):
                graph.replay()
            torch.npu.synchronize()
        report = next(Path(tmp).rglob("kernel_details.csv"))
        with report.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if not rows or len(rows) % iters:
            raise RuntimeError(f"Unexpected device task count: {len(rows)} for {iters} steps")
        us = sum(float(r["Duration(us)"]) for r in rows) / iters
    times = [None] * 8
    dist.all_gather_object(times, us)
    if rank == 0:
        print(f"B128 S6 device time, {iters} graph replays, {len(rows)//iters} tasks/step: "
              f"max rank mean {max(times):.2f} us, per-rank {[round(t,2) for t in times]}")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dev = torch.device(f"npu:{rank}")
    dist.init_process_group("gloo")
    assert dist.get_world_size() == 8 and rank == dist.get_rank()
    stream = torch.npu.Stream(device=dev)
    with torch.npu.stream(stream):
        comm = kda.create_kda_tp_comm(rank, 8, max_local_tokens=128, device=dev)
        try:
            assert comm.my_partial_view.dtype == torch.bfloat16
            weights = make_weights(rank, dev)
            step = check_case(rank, dev, comm, weights, True)
            check_case(rank, dev, comm, weights, False)
            if args.iters > 0:
                profile_step(step, args.iters, stream, rank)
            torch.npu.synchronize()
            dist.barrier()
            if rank == 0:
                print("PASS", flush=True)
        finally:
            comm.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
