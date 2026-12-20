"""BF16 accuracy regression for MegaKDA TP8 on a single 8-card Ascend 950DT host.

Run from this directory with the CANN and TileLang Ascend environments active:
    torchrun --standalone --nproc-per-node=8 test_mega_kda_tp.py
    torchrun --standalone --nproc-per-node=8 test_mega_kda_tp.py --shape B128S6
    python test_mega_kda_tp.py --list

Each selected shape is built once. The ranks exchange the binaries via Gloo.
The device kernel uses ACL peer memory. The FP32 reference uses CPU collectives.
"""
import argparse
import ctypes as C
import os
import re
from contextlib import contextmanager

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu
import tilelang
from tilelang.contrib import bisheng
from tilelang.env import TILELANG_TEMPLATE_PATH

from mega_kda_tp import BLOCKS, D, H, N, SUPPORTED_SHAPES, X_BASE, arena_bytes, mega_kda_tp

TP, RING, P = 8, 8, N * D
SHAPES = {f"B{b}S{s}": (b, s) for b, s in SUPPORTED_SHAPES}
# D = dense. H = 100 valid requests in 128 slots, unevenly distributed.
HOLES = (14, 13, 16, 11, 15, 12, 10, 9)
VERIFY = {
    "ND": "a0_D a3_D a4_D a5_D a6_D a6_H mix_D sgl_D sgl_H a1_D a2_D a0_H a1_H a2_H a3_H a4_H a5_H",
    "NZ": "a0_D a3_D a6_D mix_D sgl_D a1_D a2_D a4_D a5_D a0_H a1_H a2_H a3_H a4_H a5_H a6_H",
}
LIMITS = dict(output=0.015, conv=0.01, rec=0.015, rv=0.01, rk=0.01, rg=0.01, rb=0.01)


def scenarios(batch, steps, layout):
    if (batch, steps) == (128, 6):
        return VERIFY[layout].split()
    return ["a1_D"] if steps == 1 else ["a0_D", "a3_D"]


def metadata(batch, steps, case, device):
    kind, mask = case.split("_")
    local = batch // TP
    counts = HOLES if mask == "H" else (local,) * TP
    valid = [i % local < counts[i // local] for i in range(batch)]
    if kind == "sgl":
        # SGLang's skewed pending-length distribution and deterministic shuffle.
        pool = [i for i, count in enumerate((12, 26, 32, 26, 16, 10, 6)) for _ in range(count)]
        lengths = [pool[(i * 37 + 11) % 128] for i in range(batch)]
    elif kind == "mix":
        lengths = [(5 * i + (i >> 2)) % 7 for i in range(batch)]
    else:
        lengths = [int(kind[1:])] * batch
    slots = [i + 3 if live else -1 for i, live in enumerate(valid)]
    pending = [n if live else steps for n, live in zip(lengths, valid)]
    tensors = [torch.tensor(v, dtype=torch.int32, device=device) for v in (slots, valid, pending)]
    return counts, tensors


def quantize(x):
    q, scales = torch_npu.npu_dynamic_mx_quant(
        x, axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn
    )
    return q.contiguous(), scales.reshape(x.shape[0], -1).contiguous()


def dequantize(q, scales):
    scale = torch.pow(2.0, (scales.to(torch.int32) - 127).float())
    return (q.float().reshape(*scale.shape, 32) * scale.unsqueeze(-1)).reshape(q.shape)


def make_weights(rank, device):
    torch.manual_seed(6100 + rank * 41)

    def normal(*shape, std=0.03):
        return torch.randn(*shape, dtype=torch.bfloat16, device=device) * std

    nd = {}
    nd["wqkv"], nd["sqkv"] = quantize(normal(3 * P, H))
    nd["wfa"], nd["sfa"] = quantize(normal(D, H))
    nd["wfb"] = normal(P, D)
    nd["wb"], nd["sbeta"] = quantize(normal(N, H))
    nd["wga"], nd["sga"] = quantize(normal(D, H))
    nd["wgb"] = normal(P, D)
    nd["wo"], nd["so"] = quantize(normal(H, P))
    nd["norm16"] = 1 + normal(D, std=0.05)
    nd["wconv"] = normal(3 * P, 1, 4, std=0.05)
    nd["alog"] = -1.5 * torch.rand(N, device=device) - 0.5
    nd["dt"] = torch.randn(P, device=device) * 0.1
    nz = nd.copy()
    for name in ("wqkv", "wfa", "wfb", "wb", "wga", "wgb", "wo"):
        nz[name] = torch_npu.npu_format_cast(nd[name], 29)  # FRACTAL_NZ
    ref = {k: nd[k].float() for k in ("wfb", "wgb", "norm16", "wconv", "alog", "dt")}
    for name, scale in (("wqkv", "sqkv"), ("wfa", "sfa"), ("wb", "sbeta"), ("wga", "sga"), ("wo", "so")):
        ref[name] = dequantize(nd[name], nd[scale])
    return {"ND": nd, "NZ": nz}, ref


def make_state(rank, device, pool, seed):
    torch.manual_seed(seed + rank * 19)

    def normal(*shape):
        return torch.randn(pool, *shape, device=device, dtype=torch.bfloat16) * 0.05

    return dict(
        conv=normal(RING, 3 * P), rec=normal(N, D, D),
        rv=normal(N, RING, D), rk=normal(N, RING, D),
        rg=-0.5 * torch.rand(pool, N, RING, D, device=device),
        rb=0.5 * torch.rand(pool, N, RING, device=device),
    )


def normalize(x):
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def update(state, key, value, log_decay, beta):
    state = state * log_decay.exp().unsqueeze(2)
    delta = (value - torch.einsum("bnvd,bnd->bnv", state, key)) * beta.unsqueeze(-1)
    return state + delta.unsqueeze(-1) * key.unsqueeze(2)


def reference(x, weights, state, slots, pending, steps, rank):
    """Advance the accepted checkpoint, save the new ring, and compute local output."""
    batch = slots.numel()
    local_rows = x.shape[0]
    # Quantize at the same two boundaries as the device. Keep reductions in FP32.
    local = dequantize(*quantize(x)).cpu()
    peers = [torch.empty_like(local) for _ in range(TP)]
    dist.all_gather(peers, local)
    inputs = torch.cat(peers).to(x.device)
    valid = (slots >= 0).nonzero().flatten()
    ids = slots[valid].long()
    lengths = pending[valid]
    nv = ids.numel()

    def project(name, *dims, second=None):
        y = (inputs @ weights[name].T).bfloat16().float()
        if second:
            y = (y @ weights[second].T).bfloat16().float()
        return y.view(batch, steps, *dims)[valid]

    raw = project("wqkv", 3 * P)
    decay = project("wfa", N, D, second="wfb")
    beta = project("wb", N).sigmoid()
    gate = project("wga", N, D, second="wgb").sigmoid()
    decay = -5 * torch.sigmoid(
        weights["alog"].exp().view(1, 1, N, 1) * (decay + weights["dt"].view(N, D))
    )
    history = torch.cat((state["conv"][ids, :3].float(), raw), dim=1)
    state["conv"][ids, :steps + 2] = history[:, 1:].bfloat16()
    filt = weights["wconv"].view(3 * P, 4).T
    conv = torch.stack([(history[:, t:t + 4] * filt).sum(1) for t in range(steps)], dim=1)
    q, k, v = F.silu(conv).bfloat16().float().view(nv, steps, 3, N, D).unbind(2)

    # Replay only the accepted prefix. Round to the stored checkpoint precision.
    rec = state["rec"][ids].float()
    for t in range(int(lengths.max().item())):
        next_rec = update(rec, normalize(state["rk"][ids, :, t].float()),
                          state["rv"][ids, :, t].float(), state["rg"][ids, :, t],
                          state["rb"][ids, :, t])
        rec = torch.where((lengths > t).view(nv, 1, 1, 1), next_rec, rec)
    state["rec"][ids] = rec.bfloat16()
    rec = rec.bfloat16().float()
    for name, value in (("rk", k.bfloat16()), ("rv", v.bfloat16()), ("rg", decay), ("rb", beta)):
        state[name][ids, :, :steps] = value.transpose(1, 2)

    y = torch.zeros(batch, steps, N, D, dtype=torch.bfloat16, device=x.device)
    for t in range(steps):
        rec = update(rec, normalize(k[:, t]), v[:, t], decay[:, t], beta[:, t])
        out = torch.einsum("bnvd,bnd->bnv", rec, normalize(q[:, t]) * (D ** -0.5))
        rms = torch.sqrt((out * out).mean(-1, keepdim=True) + 1e-5)
        y[valid, t] = (out / rms * weights["norm16"] * gate[:, t]).bfloat16()
    partial = dequantize(*quantize(y.view(-1, P))) @ weights["wo"].T
    reduced = partial.bfloat16().float().cpu()
    dist.all_reduce(reduced)
    return reduced.view(TP, local_rows, H)[rank].to(x.device)


def build(batch, steps):
    with tilelang.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}):
        mod = tilelang.lower(mega_kda_tp(batch=batch, steps=steps), target="ascend")
    image = bisheng.compile_ascend(mod.kernel_source, npu_arch="dav-3510",
                                   options=["-I" + TILELANG_TEMPLATE_PATH])
    # Specialization eliminates unused arguments. Use the actual order and UB
    # reservation emitted by TileLang, which differ between S1 and S6.
    signature = re.search(r"void mega_kda_tp8_kernel\(([^)]*)\)", mod.kernel_source)
    ub = re.search(rf",\s*{BLOCKS},\s*T.int64\((\d+)\)\)", mod.host_mod.script())
    if not signature or not ub:
        raise RuntimeError("Cannot read kernel signature or UB size from TileLang output")
    return bytes(image), signature[1], int(ub[1])


def call(fn, *args):
    rc = fn(*args)
    if rc:
        raise RuntimeError(f"{fn.__name__} failed with ACL error {rc}")


def gather_objects(value):
    results = [None] * TP
    dist.all_gather_object(results, value)
    return results


def sync():
    torch.npu.synchronize()
    dist.barrier()


@contextmanager
def peer_memory(acl, rank, size):
    """Allocate one arena per rank and authorize the seven other local processes."""
    ptr, key, pid = C.c_void_p(), C.create_string_buffer(128), C.c_int32()
    size = C.c_size_t(size)
    call(acl.aclrtMalloc, C.byref(ptr), size, 0)
    imported = []
    try:
        call(acl.aclrtMemset, ptr, size, 0, size)
        for i in range(TP):
            if i != rank:
                call(acl.aclrtDeviceEnablePeerAccess, i, 0)
        call(acl.aclrtIpcMemGetExportKey, ptr, size, key, len(key), C.c_uint64(0))
        call(acl.aclrtDeviceGetBareTgid, C.byref(pid))
        peers = gather_objects((pid.value, key.raw))
        pids = (C.c_int32 * TP)(*(p for p, _ in peers))
        call(acl.aclrtIpcMemSetImportPid, key, pids, C.c_size_t(TP))
        dist.barrier()
        addresses = []
        for i, (_, token) in enumerate(peers):
            if i == rank:
                addresses.append(ptr.value)
            else:
                remote = C.c_void_p()
                call(acl.aclrtIpcMemImportByKey, C.byref(remote), C.c_char_p(token), C.c_uint64(0))
                imported.append(token)
                addresses.append(remote.value)
        dist.barrier()
        yield addresses
        sync()
    finally:
        for token in imported:
            call(acl.aclrtIpcMemClose, C.c_char_p(token))
        dist.barrier()
        if key.value:
            call(acl.aclrtIpcMemClose, key)
        call(acl.aclrtFree, ptr)


@contextmanager
def load_kernel(acl, compiled):
    image, signature, ub_size = compiled
    handle, func = C.c_void_p(), C.c_void_p()
    call(acl.aclrtBinaryLoadFromData, C.c_char_p(image), C.c_size_t(len(image)), None, C.byref(handle))
    try:
        call(acl.aclrtBinaryGetFunction, handle, b"mega_kda_tp8_kernel", C.byref(func))
        types = {"int32_t": C.c_int32, "int64_t": C.c_int64, "float": C.c_float}
        fields = []
        for arg in signature.split(","):
            dtype, name = arg.strip().rsplit(None, 1)
            fields.append((name, C.c_void_p if "*" in dtype else types[dtype]))

        class Parameters(C.Structure):
            _fields_ = fields

        # aclrtLaunchKernelAttr list with one dynamic UB size attribute.
        attr = (C.c_uint32 * 5)(2, ub_size, 0, 0, 0)
        config = (C.c_void_p * 2)(C.addressof(attr), 1)

        def launch(args):
            values = [args[name] for name, _ in fields]
            params = Parameters(*(v.data_ptr() if torch.is_tensor(v) else v for v in values))
            stream = C.c_void_p(torch.npu.current_stream().npu_stream)
            call(acl.aclrtLaunchKernelWithHostArgs, func, BLOCKS, stream, C.byref(config),
                 C.byref(params), C.c_size_t(C.sizeof(params)), None, C.c_size_t(0))

        yield launch
    finally:
        call(acl.aclrtBinaryUnLoad, handle)


def arguments(batch, steps, rank, device, peers, weights, layout):
    """Allocate the workspace and bind the BF16 TP8 kernel's rank-local buffers."""
    tokens = batch * steps
    nz = int(layout == "NZ")
    base = peers[rank]
    x8 = base + X_BASE
    sx = x8 + tokens * H
    pool = 160 if (batch, steps) == (128, 6) else 288

    def empty(*shape, dtype=torch.bfloat16):
        return torch.empty(*shape, dtype=dtype, device=device)

    return dict(
        **weights, rank=rank, tokens=tokens, flags=base, x8=x8, sx=sx, y_out=sx + tokens * H // 32,
        addresses=torch.tensor(peers, dtype=torch.int64, device=device),
        ones=torch.ones(TP, dtype=torch.int32, device=device),
        local_x=empty(tokens // TP, H), local_out=empty(tokens // TP, H),
        mid=empty(3, tokens, D), projected=empty(N, 5, tokens, D),
        kq=empty(N, batch, 32, D), factors_gm=empty(N, batch, 6, 16, dtype=torch.float32),
        staged=empty(N, tokens, D, dtype=torch.uint8), sc=empty(N, tokens, D // 32, dtype=torch.uint8),
        main_nz=nz, fb_nz=nz, ga_nz=nz, gb_nz=nz, scale=D ** -0.5, eps=1e-5,
        lower_bound=-5.0, bound=-5.0, filter_layout=3, filter_stride=4 * P,
        pool_size=pool, nstate=pool, ninit=pool, nring=pool, length=RING, clen=RING, slen=1,
        ci_n=batch, si_n=batch, ca_n=batch, ac_n=batch, ii_n=-1, ri_n=-1, tr_n=-1, loc_n=-1,
        cw=1, sw=1, caw=1, aw=1, iw=1, rw=1, tw=1, pw=1, lw=1,
        cs=RING * 3 * P, ss=P * D, st=P * D, ins=P * D, vs=P * RING, ks=P * RING,
        gs=P * RING, bs=N * RING,
    )


def bind_case(args, meta, state):
    slots, history, pending = meta
    args.update(
        slots=slots, conv_ids=slots, rings=slots, tracks=slots, track_steps=slots,
        init_ids=slots, loc=slots, conv_accepts=history, accepts=pending,
        conv=state["conv"], state=state["rec"], h0=state["rec"], initial16=state["rec"],
        values=state["rv"], keys=state["rk"], rates=state["rg"], betas=state["rb"],
    )


def relative_error(actual, expected):
    actual, expected = actual.float(), expected.float()
    return torch.linalg.norm(actual - expected) / (torch.linalg.norm(expected) + 1e-8)


def verify(acl, label, args, state, ref, expected, valid_rows, steps):
    slots = args["slots"]
    active = slots[slots >= 0].long()
    unused = torch.ones(args["pool_size"], dtype=torch.bool, device=slots.device)
    unused[active] = False
    unused = unused.nonzero().flatten()
    out = args["local_out"]
    errors = [relative_error(out, expected)]
    failures = []
    if valid_rows < out.shape[0] and out[valid_rows:].abs().max().item() != 0:
        failures.append("nonzero or nonfinite hole output")
    for name in state:
        a, b = state[name], ref[name]
        if not torch.equal(a[unused], b[unused]):
            failures.append(f"{name} changed outside active slots")
        a, b = a[active], b[active]
        if name in ("rv", "rk", "rg", "rb"):
            a, b = a[:, :, :steps], b[:, :, :steps]
        errors.append(relative_error(a, b))
    flags = (C.c_uint32 * (X_BASE // 4))()
    call(acl.aclrtMemcpy, flags, C.c_size_t(X_BASE), C.c_void_p(args["flags"]), C.c_size_t(X_BASE), 2)
    if any(flags[::8]):
        failures.append("IPC signals not reset")
    # Report failures collectively so all ranks leave the case together.
    reports = gather_objects((torch.stack(errors).cpu().tolist(), failures))
    maxima = torch.tensor([e for e, _ in reports]).amax(0).tolist()
    bad = [f"rank {r}: {msg}" for r, (_, msgs) in enumerate(reports) for msg in msgs]
    for (name, limit), error in zip(LIMITS.items(), maxima):
        if not error < limit:
            bad.append(f"{name} relative L2 {error:.6g} exceeds {limit}")
    if bad:
        raise AssertionError(f"{label} {', '.join(bad)}")
    return maxima[0]


def run_layout(acl, launch, args, reference_weights, rank, batch, steps, layout):
    device = args["local_x"].device
    pool = args["pool_size"]
    cases = scenarios(batch, steps, layout)
    state = make_state(rank, device, pool, 7000)
    _, meta = metadata(batch, steps, cases[0], device)
    bind_case(args, meta, state)
    x = args["local_x"]
    x.zero_()
    sync()
    launch(args)
    sync()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        launch(args)
    sync()

    # Graph replay uses fixed addresses. Change only the data between cases.
    rounds = 2 if (batch, steps) == (128, 6) else 1
    for index, case in enumerate(cases):
        label = f"B{batch}_S{steps}_BF16_{layout}_{case}"
        counts, inputs = metadata(batch, steps, case, device)
        for dst, src in zip(meta, inputs):
            dst.copy_(src)
        valid_rows = counts[rank] * steps
        ref = make_state(rank, device, pool, 7300 + index)
        for name, value in ref.items():
            state[name].copy_(value)
        worst = 0.0
        for rd in range(rounds):
            torch.manual_seed(9000 + rank * 71 + index * 17 + rd * 503)
            x.copy_(torch.randn_like(x) * 0.12)
            expected = reference(x, reference_weights, ref, meta[0], meta[2], steps, rank)
            x[valid_rows:].fill_(float("nan"))
            sync()
            graph.replay()
            sync()
            error = verify(acl, f"{label} round {rd + 1}", args, state, ref, expected, valid_rows, steps)
            worst = max(worst, error)
        if rank == 0:
            print(f"PASS {label} rounds={rounds} output_rel_l2={worst:.6g}", flush=True)
    return len(cases)


def run(shapes):
    if int(os.getenv("WORLD_SIZE", "1")) != TP or int(os.getenv("LOCAL_WORLD_SIZE", "1")) != TP:
        raise SystemExit("Run with torchrun --standalone --nproc-per-node=8 test_mega_kda_tp.py")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"npu:{rank}")
    torch.npu.set_device(device)
    torch.npu.set_op_timeout_ms(30000)
    dist.init_process_group("gloo")
    try:
        # Each of the first six ranks compiles one image, with no shared build files.
        built = build(*shapes[rank]) if rank < len(shapes) else None
        images = gather_objects(built)
        acl = C.CDLL("libascendcl.so")
        weights, ref = make_weights(rank, device)
        size = max(arena_bytes(*shape) for shape in shapes)
        passed = 0
        with peer_memory(acl, rank, size) as peers:
            for i, (batch, steps) in enumerate(shapes):
                with load_kernel(acl, images[i]) as launch:
                    for layout in VERIFY:
                        args = arguments(batch, steps, rank, device, peers, weights[layout], layout)
                        passed += run_layout(acl, launch, args, ref, rank, batch, steps, layout)
        if rank == 0:
            print(f"PASS {passed} cases across {len(shapes)} shapes on {TP} NPUs", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MegaKDA TP8 accuracy regression")
    parser.add_argument("--shape", choices=SHAPES, type=str.upper, help="Run one shape (default: all)")
    parser.add_argument("--list", action="store_true", help="List cases without launching any kernels")
    options = parser.parse_args()
    shapes = [SHAPES[options.shape]] if options.shape else list(SHAPES.values())
    if options.list:
        for batch, steps in shapes:
            for layout in VERIFY:
                for case in scenarios(batch, steps, layout):
                    print(f"B{batch}_S{steps}_BF16_{layout}_{case}")
    else:
        run(shapes)
