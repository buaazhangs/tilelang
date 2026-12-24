"""Pure-TileLang 0.1.16 MegaKDA-TP8 Single-Kernel Operator for Ascend 950DT (32-AIC / 64-AIV).
Drop-in replacement matching CCE v6.6-RC11 53-param API & KdaTpCommContext ABI (0 C++ bypasses, 1 kernel/step)."""
import ctypes, math, os
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple
import torch, torch.distributed as dist, torch_npu, tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S_SIMD
from tilelang.layout import make_ascend_l0c_layout, make_ascend_major_k_layout, make_ascend_sf_layout
from tilelang.ascend.torch_exchange import install_torch_npu_stream_exchange
install_torch_npu_stream_exchange()
CUBE_CORES, NUM_AIV = 32, 64
H_DIM, P_DIM, QKV_N, R_DIM, N_HEADS, HEAD_DIM = 7168, 1536, 4608, 128, 12, 128
N_BETA_PAD, SF_H_PAIRS, SF_HALF_PAIRS, SF_P_PAIRS, L0_K_FP8, WD1_L0_K_BF16 = 16, H_DIM // 64, H_DIM // 128, P_DIM // 64, 128, 64
WD1_BK_A, WD1_BK_B, WD1_BM, WD1_BN0, WD1_BN1, WD1_AUX_BM, WD1_FB_BN = 256, 512, 192, 160, 144, 128, 128
O_BN, O_BM, O_BK = 224, 128, 256
CH0_FRAC_M, CH0_G, CH0_L1_SLOTS, CH0_L0C_SLOTS, CH0_DIAG_STEP = 16, 2, 6, 8, 7
QK_L2NORM_EPS, INV_HEAD_DIM = 1e-6, 1.0 / 128.0
_KDA_TP_SYM_MAGIC = 0x4B44415450535931
_ACL_MEM_MALLOC_HUGE_FIRST = 0
_ACL_MEMCPY_H2D = 1
_ACL_MEMCPY_D2H = 2
_PASS_CONFIGS = {"tl.enable_auto_schedule": False, "tl.disable_shared_memory_reuse": False, "tl.enable_fast_math": True}
_PASS_CONFIGS_NOREUSE = {"tl.enable_auto_schedule": False, "tl.disable_shared_memory_reuse": True, "tl.enable_fast_math": True}
_COMPILE_FLAGS = [
    "-Ofast", "-fno-jump-tables", "-DNO_OVERLAP_IN_MULTI_REPEAT",
    "--cce-disable-vf-stack-reserved-ubuf", "--cce-disable-asc-reserved-ubuf",
    "-mllvm", "-enable-hiipu-vf-loop-unroll", "-mllvm", "-cce-aicore-hwloops-enhanced",
    "-mllvm", "-cce-dyn-kernel-stack-size=true",
    "-fno-unwind-tables", "-fno-asynchronous-unwind-tables",
]
class _DLDevice(ctypes.Structure): _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]
class _DLDataType(ctypes.Structure): _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]
class _DLTensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device", _DLDevice), ("ndim", ctypes.c_int32), ("dtype", _DLDataType),
                ("shape", ctypes.POINTER(ctypes.c_int64)), ("strides", ctypes.POINTER(ctypes.c_int64)), ("byte_offset", ctypes.c_uint64)]
_DELETER_FUNC = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
class _DLManagedTensor(ctypes.Structure):
    _fields_ = [("dl_tensor", _DLTensor), ("manager_ctx", ctypes.c_void_p), ("deleter", _DELETER_FUNC)]
_LIVE_CAPSULES: Dict[int, Any] = {}
@_DELETER_FUNC
def _dlpack_noop_deleter(ptr: int) -> None: _LIVE_CAPSULES.pop(ptr, None)
_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.argtypes, _PyCapsule_New.restype = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p], ctypes.py_object
_DTYPE_MAP = {torch.uint8: (1, 8), torch.int32: (0, 32), torch.int64: (0, 64), torch.uint64: (1, 64), torch.bfloat16: (4, 16), torch.float32: (2, 32)}
def _wrap_npu_ptr(addr: int, shape: Tuple[int, ...], dtype: torch.dtype, dev_id: int) -> torch.Tensor:
    code, bits = _DTYPE_MAP[dtype]
    ndim = len(shape)
    shape_arr = (ctypes.c_int64 * ndim)(*shape)
    strides = [1] * ndim
    for i in range(ndim - 2, -1, -1): strides[i] = strides[i + 1] * shape[i + 1]
    stride_arr = (ctypes.c_int64 * ndim)(*strides)
    mt = _DLManagedTensor()
    mt.dl_tensor.data, mt.dl_tensor.device, mt.dl_tensor.ndim = ctypes.c_void_p(int(addr)), _DLDevice(12, int(dev_id)), ndim
    mt.dl_tensor.dtype, mt.dl_tensor.shape, mt.dl_tensor.strides = _DLDataType(code, bits, 1), shape_arr, stride_arr
    mt.dl_tensor.byte_offset, mt.manager_ctx, mt.deleter = 0, None, _dlpack_noop_deleter
    ptr = ctypes.addressof(mt)
    _LIVE_CAPSULES[ptr] = (mt, shape_arr, stride_arr)
    return torch.utils.dlpack.from_dlpack(_PyCapsule_New(ctypes.c_void_p(ptr), b"dltensor", None))
def _nz_view(t: torch.Tensor, shape: Tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    return _wrap_npu_ptr(t.data_ptr(), shape, dtype, int(t.device.index if t.device.index is not None else torch.npu.current_device()))
_ACL_LIB = None
def _get_acl():
    global _ACL_LIB
    if _ACL_LIB is not None: return _ACL_LIB
    lib = None
    for cand in ("libascendcl.so", "/usr/local/Ascend/ascend-toolkit/latest/lib64/libascendcl.so"):
        try: lib = ctypes.CDLL(cand); break
        except OSError: pass
    if lib is None: raise RuntimeError("Cannot load libascendcl.so")
    for fn, args in (
        ("aclrtMalloc", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int]),
        ("aclrtFree", [ctypes.c_void_p]), ("aclrtMemset", [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32, ctypes.c_size_t]),
        ("aclrtMemcpy", [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]),
        ("aclrtDeviceEnablePeerAccess", [ctypes.c_int32, ctypes.c_uint32]),
        ("aclrtIpcMemGetExportKey", [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64]),
        ("aclrtIpcMemSetImportPid", [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t]),
        ("aclrtIpcMemImportByKey", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_uint64]),
        ("aclrtIpcMemClose", [ctypes.c_char_p]),
    ):
        f = getattr(lib, fn); f.argtypes, f.restype = args, ctypes.c_int
    _ACL_LIB = lib
    return lib
def _align512(n: int) -> int: return ((int(n) + 511) // 512) * 512
_COMM_REGISTRY: Dict[int, "KdaTpCommContext"] = {}
_EXT_PEER_CACHE: Dict[Tuple[int, int], Dict[str, Any]] = {}
_SINGLE_DEV_STATE: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
_WS_CACHE: Dict[Tuple[int, int, int], Dict[str, torch.Tensor]] = {}
def kda_tp_get_effective_cores(device: Optional[torch.device] = None) -> int:
    env_cores = os.environ.get("MEGAKDA_NUM_AI_CORES", "").strip()
    return int(env_cores) if env_cores else CUBE_CORES
def kda_tp_query_dispatch_signature(
    b_local: int, seq_len: int, num_heads: int = 12, hidden_size: int = 7168, world_size: int = 8,
    *, weight_nd: bool = True, has_replayssm: bool = True, rec_state_is_bf16: bool = True,
    has_seq_gather: bool = False, is_mxfp8: bool = True, gate_rank: int = 128,
    device: Optional[torch.device] = None,
) -> Tuple[int, ...]:
    nc = kda_tp_get_effective_cores(device)
    B = int(b_local) * int(world_size)
    ng = 4 if (B >= 256 and seq_len >= 4) else (2 if (B >= 128 and seq_len >= 4) else 1)
    pid = 2 if (world_size > 1 and ng >= 2) else (1 if world_size > 1 else 0)
    return (nc, B, ng, B // ng, 1, 1 if num_heads == 12 else 0, pid, 1, 1 if pid == 2 else 0,
            (1 if weight_nd else 0) | ((1 if is_mxfp8 else 0) << 1))
class KdaTpCommContext:
    """One-time HCCS P2P IPC symmetric arena context matching exact CCE v6.6-RC8/RC9 ABI."""
    def __init__(
        self, rank: int, world_size: int, max_local_tokens: int,
        hidden_size: int = 7168, process_group: Any = None, device: Optional[torch.device] = None,
    ) -> None:
        if world_size < 2 or world_size > 8: raise ValueError(f"world_size must be in [2, 8], got {world_size}")
        self.rank, self.world_size = int(rank), int(world_size)
        self.max_local_tokens, self.hidden_size = int(max_local_tokens), int(hidden_size)
        self._process_group, self._closed = process_group, False
        self._local_ptr, self._local_key, self._peer_keys = 0, None, []
        if device is None:
            dev_idx = torch.npu.current_device(); self.device = torch.device(f"npu:{dev_idx}")
        else:
            self.device = torch.device(device)
            dev_idx = self.device.index if self.device.index is not None else torch.npu.current_device()
        self.dev_idx = int(dev_idx)
        h_sc, sig_bytes = self.hidden_size // 32, _align512(8192)
        x_rows = ((self.world_size * self.max_local_tokens + 640 + 127) // 128) * 128
        x_bytes = x_rows * self.hidden_size
        sc_bytes = x_rows * h_sc
        partial_rows = ((self.world_size * self.max_local_tokens + 255) // 128) * 128
        partial_bytes = ((partial_rows * self.hidden_size * 2 + 4095) // 4096) * 4096
        off_x0, off_x1 = 4096, 4096 + x_bytes
        off_sc0, off_sc1 = off_x1 + x_bytes, off_x1 + x_bytes + sc_bytes
        off_p0, off_p1 = off_sc1 + sc_bytes, off_sc1 + sc_bytes + partial_bytes
        off_sig0, off_sig1 = off_p1 + partial_bytes, off_p1 + partial_bytes + sig_bytes
        self.total_sym_bytes = ((off_sig1 + sig_bytes + 4095) // 4096) * 4096
        self.x_bytes, self.sc_bytes, self.partial_bytes = x_bytes, sc_bytes, partial_bytes
        self.off_x_fp8, self.off_x_scale, self.off_partial, self.off_sig = (off_x0, off_x1), (off_sc0, off_sc1), (off_p0, off_p1), (off_sig0, off_sig1)
        if _get_acl is None: return
        acl, p_out = _get_acl(), ctypes.c_void_p(0)
        rc = acl.aclrtMalloc(ctypes.byref(p_out), self.total_sym_bytes, _ACL_MEM_MALLOC_HUGE_FIRST)
        if rc != 0 or not p_out.value: raise RuntimeError(f"aclrtMalloc({self.total_sym_bytes}) failed rc={rc}")
        self._local_ptr = int(p_out.value)
        acl.aclrtMemset(ctypes.c_void_p(self._local_ptr), self.total_sym_bytes, 0, self.total_sym_bytes)
        hdr = (ctypes.c_int64 * 16)(_KDA_TP_SYM_MAGIC, off_x0, off_x1, off_sc0, off_sc1, off_p0, off_p1, off_sig0, off_sig1, self.max_local_tokens, self.hidden_size, self.world_size, 0, 0, 0, 0)
        acl.aclrtMemcpy(ctypes.c_void_p(self._local_ptr), 128, ctypes.byref(hdr), 128, _ACL_MEMCPY_H2D)
        self.effective_cores = kda_tp_get_effective_cores(self.device)
        all_meta: List[Any] = [None] * self.world_size
        dist.all_gather_object(all_meta, (self.dev_idx, os.getpid(), self.effective_cores), group=process_group)
        all_devs, all_pids = [int(m[0]) for m in all_meta], [int(m[1]) for m in all_meta]
        if len({int(m[2]) for m in all_meta}) > 1: self.close(); raise RuntimeError(f"Inhomogeneous effective_cores across ranks: {all_meta}")
        for r, peer_dev in enumerate(all_devs):
            if r != self.rank and peer_dev != self.dev_idx: acl.aclrtDeviceEnablePeerAccess(peer_dev, 0)
        kbuf = ctypes.create_string_buffer(128)
        if acl.aclrtIpcMemGetExportKey(ctypes.c_void_p(self._local_ptr), self.total_sym_bytes, kbuf, 128, 1) != 0:
            rc = acl.aclrtIpcMemGetExportKey(ctypes.c_void_p(self._local_ptr), self.total_sym_bytes, kbuf, 128, 0)
            if rc != 0: self.close(); raise RuntimeError(f"aclrtIpcMemGetExportKey failed rc={rc}")
            acl.aclrtIpcMemSetImportPid(kbuf, (ctypes.c_int32 * len(all_pids))(*all_pids), len(all_pids))
        self._local_key = bytes(kbuf.raw)
        all_keys: List[Any] = [None] * self.world_size
        dist.all_gather_object(all_keys, self._local_key, group=process_group)
        peer_ptrs = [0] * self.world_size
        for r in range(self.world_size):
            if r == self.rank: peer_ptrs[r] = self._local_ptr
            else:
                kb, p_imp = ctypes.create_string_buffer(all_keys[r], 128), ctypes.c_void_p(0)
                if acl.aclrtIpcMemImportByKey(ctypes.byref(p_imp), kb, 1) != 0:
                    rc = acl.aclrtIpcMemImportByKey(ctypes.byref(p_imp), kb, 0)
                    if rc != 0 or not p_imp.value: self.close(); raise RuntimeError(f"Rank {self.rank} IPC import from {r} failed rc={rc}")
                peer_ptrs[r] = int(p_imp.value); self._peer_keys.append(all_keys[r])
        dist.barrier(group=process_group)
        self.peer_sym_ptrs = torch.tensor(peer_ptrs, dtype=torch.int64, device=self.device)
        self.epoch = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.bar_buf = torch.zeros((32, 8), dtype=torch.int64, device=self.device).view(torch.uint64)
        self.peer_sym_views = [_wrap_npu_ptr(p, (self.total_sym_bytes,), torch.uint8, self.dev_idx) for p in peer_ptrs]
        while len(self.peer_sym_views) < 8: self.peer_sym_views.append(self.peer_sym_views[0])
        self.my_partial_view = _wrap_npu_ptr(peer_ptrs[self.rank] + off_p0, (2, partial_bytes // 2), torch.bfloat16, self.dev_idx)
        self.my_x_view = _wrap_npu_ptr(peer_ptrs[self.rank] + off_x0, (2 * x_rows, self.hidden_size), torch.uint8, self.dev_idx).view(torch.float8_e4m3fn)
        self.my_sc_view = _wrap_npu_ptr(peer_ptrs[self.rank] + off_sc0, (2 * x_rows, h_sc // 2), torch.bfloat16, self.dev_idx).view(torch.uint16)
        _COMM_REGISTRY[self.peer_sym_ptrs.data_ptr()] = self
    def as_kwargs(self) -> Dict[str, Any]:
        return {"tp_peer_sym_ptrs": self.peer_sym_ptrs, "tp_rank": self.rank, "tp_world_size": self.world_size, "tp_epoch": self.epoch}
    def check_dispatch_consensus(self, b_local: int, seq_len: int, num_heads: int = 12, **kw: Any) -> Tuple[int, ...]:
        pg = kw.pop("process_group", self._process_group)
        sig = kda_tp_query_dispatch_signature(b_local, seq_len, num_heads, self.hidden_size, self.world_size, device=self.device, **kw)
        all_sigs: List[Any] = [None] * self.world_size
        dist.all_gather_object(all_sigs, sig, group=pg)
        if len(set(all_sigs)) > 1: raise RuntimeError(f"MegaKDA-TP dispatch consensus mismatch: {all_sigs}")
        return sig
    def close(self) -> None:
        if self._closed: return
        self._closed = True
        if _COMM_REGISTRY is not None and getattr(self, "peer_sym_ptrs", None) is not None: _COMM_REGISTRY.pop(self.peer_sym_ptrs.data_ptr(), None)
        self.peer_sym_views, self.my_partial_view, self.my_x_view, self.my_sc_view = [], None, None, None
        if _get_acl is None: return
        acl = _get_acl()
        for kb in self._peer_keys:
            try: acl.aclrtIpcMemClose(ctypes.create_string_buffer(kb, 128))
            except Exception: pass
        self._peer_keys.clear()
        if self._local_ptr:
            try: acl.aclrtFree(ctypes.c_void_p(self._local_ptr))
            except Exception: pass
            self._local_ptr = 0
    def __del__(self) -> None:
        try: self.close()
        except Exception: pass
def create_kda_tp_comm(
    rank: int, world_size: int, max_local_tokens: int,
    hidden_size: int = 7168, process_group: Any = None, device: Optional[torch.device] = None,
) -> KdaTpCommContext:
    return KdaTpCommContext(rank, world_size, max_local_tokens, hidden_size, process_group, device)
def _resolve_tp_views(peer_sym_ptrs: torch.Tensor, rank: int, world_size: int, dev_idx: int):
    ptr_key = peer_sym_ptrs.data_ptr()
    ctx = _COMM_REGISTRY.get(ptr_key)
    if ctx is not None:
        return (ctx.peer_sym_ptrs, ctx.my_partial_view, ctx.my_x_view, ctx.my_sc_view, ctx.bar_buf, ctx.total_sym_bytes, ctx.off_x_fp8[0], ctx.x_bytes, ctx.off_x_scale[0], ctx.sc_bytes, ctx.off_partial[0], ctx.partial_bytes, ctx.off_sig[0] // 4, ctx.max_local_tokens)
    ck = (ptr_key, world_size)
    ent = _EXT_PEER_CACHE.get(ck)
    if ent is None:
        ptrs = [int(x) for x in peer_sym_ptrs.detach().cpu().tolist()[:world_size]]
        hdr = (ctypes.c_int64 * 16)()
        _get_acl().aclrtMemcpy(ctypes.byref(hdr), 128, ctypes.c_void_p(ptrs[rank]), 128, _ACL_MEMCPY_D2H)
        magic = int(hdr[0])
        off_x0, off_x1, off_sc0, off_sc1, off_p0, off_p1, off_sig0, off_sig1 = (int(hdr[i]) for i in range(1, 9))
        xb, scb, pb, sb = off_x1 - off_x0, off_sc1 - off_sc0, off_p1 - off_p0, off_sig1 - off_sig0
        max_loc_tok = int(hdr[9])
        req_p_rows = ((world_size * max_loc_tok + 255) // 128) * 128
        req_pb = ((req_p_rows * H_DIM * 2 + 4095) // 4096) * 4096
        if magic != _KDA_TP_SYM_MAGIC or sb < 8192 or pb < req_pb:
            raise RuntimeError(
                f"Incompatible external KdaTpCommContext header (magic=0x{magic & ((1<<64)-1):X}, partial_bytes={pb}, req={req_pb}, sig_bytes={sb}); "
                f"create comm using mega_kda_tilelang.create_kda_tp_comm()"
            )
        tot_b = _align512(off_sig1 + max(sb, 8192))
        my_pp = _wrap_npu_ptr(ptrs[rank] + off_p0, (2, pb // 2), torch.bfloat16, dev_idx)
        my_x = _wrap_npu_ptr(ptrs[rank] + off_x0, (2 * (xb // H_DIM), H_DIM), torch.uint8, dev_idx).view(torch.float8_e4m3fn)
        my_sc = _wrap_npu_ptr(ptrs[rank] + off_sc0, (2 * (xb // H_DIM), SF_H_PAIRS), torch.bfloat16, dev_idx).view(torch.uint16)
        bar_buf = torch.zeros((32, 8), dtype=torch.int64, device=peer_sym_ptrs.device).view(torch.uint64)
        ent = (peer_sym_ptrs, my_pp, my_x, my_sc, bar_buf, tot_b, off_x0, xb, off_sc0, scb, off_p0, pb, off_sig0 // 4, max_loc_tok)
        _EXT_PEER_CACHE[ck] = ent
    return ent
@T.macro
def _set_b2(ev: str, base: int, bit):
    if bit == 0: T.ascend_set_flag(ev, base)
    else: T.ascend_set_flag(ev, base + 1)
@T.macro
def _wait_b2(ev: str, base: int, bit):
    if bit == 0: T.ascend_wait_flag(ev, base)
    else: T.ascend_wait_flag(ev, base + 1)
@T.macro
def _unpack_16_64(buf16, idx, m32):
    raw = T.simd.vld(buf16[idx], "UNPK_B16")
    if buf16.dtype == "float16": return T.simd.vcvt(raw, "float32", m32)
    return T.reinterpret("float32x64", T.simd.vshls(T.reinterpret("uint32x64", raw), T.uint32(16), m32))
@T.macro
def _store_16_128(buf16, idx, v0, v1, m32):
    T.simd.vsts(buf16[idx], T.simd.vcvt(v0, buf16.dtype, m32, round="ROUND_R"), m32, "PK_B32")
    T.simd.vsts(buf16[idx + 64], T.simd.vcvt(v1, buf16.dtype, m32, round="ROUND_R"), m32, "PK_B32")
@T.macro
def _store_fp16_dyn_split2_128(sa_kq, sa_kq_lo, sa_inv, sl, row, r0, r1, m32, m1):
    am = S_SIMD.vmax(S_SIMD.vabs(r0, m32), S_SIMD.vabs(r1, m32), m32)
    amax_v = S_SIMD.vdupv(S_SIMD.vcmax(am, m32), m32, "POS_LOWEST")
    e_raw = S_SIMD.vshrs(T.reinterpret("uint32x64", amax_v), T.uint32(23), m32)
    is_spec = S_SIMD.por(S_SIMD.vcmps(e_raw, T.uint32(0), m32, "eq"), S_SIMD.vcmps(e_raw, T.uint32(255), m32, "eq"), m32)
    e_c = S_SIMD.vmins(S_SIMD.vmaxs(e_raw, T.uint32(15), m32), T.uint32(254), m32)
    v127 = S_SIMD.vdup(T.uint32(127), "uint32")
    sc_exp = S_SIMD.vsel(v127, S_SIMD.vsub(S_SIMD.vdup(T.uint32(268), "uint32"), e_c, m32), is_spec)
    inv_exp = S_SIMD.vsel(v127, S_SIMD.vsub(e_c, S_SIMD.vdup(T.uint32(14), "uint32"), m32), is_spec)
    sc_v = T.reinterpret("float32x64", S_SIMD.vshls(sc_exp, T.uint32(23), m32))
    inv_v = T.reinterpret("float32x64", S_SIMD.vshls(inv_exp, T.uint32(23), m32))
    S_SIMD.vsts(sa_inv[sl, row], inv_v, m1, "ONEPT_B32")
    y0, y1 = S_SIMD.vmul(r0, sc_v, m32), S_SIMD.vmul(r1, sc_v, m32)
    h0 = S_SIMD.vcvt(y0, "float16", m32, round="ROUND_R")
    h1 = S_SIMD.vcvt(y1, "float16", m32, round="ROUND_R")
    S_SIMD.vsts(sa_kq[sl, row, 0], h0, m32, "PK_B32")
    S_SIMD.vsts(sa_kq[sl, row, 64], h1, m32, "PK_B32")
    lo0 = S_SIMD.vsub(y0, S_SIMD.vcvt(h0, "float32", m32), m32)
    lo1 = S_SIMD.vsub(y1, S_SIMD.vcvt(h1, "float32", m32), m32)
    S_SIMD.vsts(sa_kq_lo[sl, row, 0], S_SIMD.vcvt(lo0, "float16", m32, round="ROUND_R"), m32, "PK_B32")
    S_SIMD.vsts(sa_kq_lo[sl, row, 64], S_SIMD.vcvt(lo1, "float16", m32, round="ROUND_R"), m32, "PK_B32")
@T.macro
def _fma(a, b, c, m32):
    acc = T.alloc_var("float32x64", init=c)
    T.simd.vmula(acc, a, b, m32)
    return acc
@T.macro
def _load_st_row(st16, st_f32, off, state_is_16: bool, m32):
    if state_is_16: return _unpack_16_64(st16, off, m32), _unpack_16_64(st16, off + 64, m32)
    return T.simd.vld(st_f32[off]), T.simd.vld(st_f32[off + 64])
@T.macro
def _store_st_row(st16, st_f32, off, v0, v1, state_is_16: bool, m32):
    if state_is_16: _store_16_128(st16, off, v0, v1, m32)
    else: T.simd.vsts(st_f32[off], v0, m32); T.simd.vsts(st_f32[off + 64], v1, m32)
@T.macro
def _rp_dot(ti: int, ji: int, kjl, kjh, kfl, kfh, scratch, off_a, m32, m1_32):
    T.simd.vsts(scratch[off_a + ti * 8 + ji], T.simd.vcadd(_fma(kjh, kfh, T.simd.vmul(kjl, kfl, m32), m32), m32), m1_32, "ONEPT_B32")
@T.macro
def vf_replay_prep(scratch, s_base, rawk_ub, rk_base, gk_ub, gk_base, acc, acc_fast: int = 0, max_k: int = 6):
    with T.SimdVF():
        m32, m1_32, m8_32 = T.simd.pset(32), T.simd.pset(32, "PAT_VL1"), T.simd.pset(32, "PAT_VL8")
        off_kinv, off_keff, off_dec, off_a, off_n = s_base, s_base + max_k * 128, s_base + max_k * 384, s_base + max_k * 384 + 128, s_base + max_k * 384 + 192
        for t in T.Unroll(acc_fast, explicit=True):
            kl, kh = _unpack_16_64(rawk_ub, rk_base + t * HEAD_DIM, m32), _unpack_16_64(rawk_ub, rk_base + t * HEAD_DIM + 64, m32)
            T.simd.vsts(scratch[off_n + t], T.simd.vcadd(_fma(kh, kh, T.simd.vmul(kl, kl, m32), m32), m32), m1_32, "ONEPT_B32")
        T.simd.mem_bar("VST_VLD")
        T.simd.vsts(scratch[off_n], S_SIMD.vdiv(T.simd.vdup(T.float32(1.0), "float32", m8_32), T.simd.vsqrt(T.simd.vadds(T.simd.vld(scratch[off_n]), T.float32(QK_L2NORM_EPS), m8_32), m8_32), m8_32, precision="ftz_true"), m8_32)
        T.simd.mem_bar("VST_VLD")
        Gl, Gh = T.alloc_var("float32x64", init=T.simd.vdup(T.float32(0.0), "float32", m32)), T.alloc_var("float32x64", init=T.simd.vdup(T.float32(0.0), "float32", m32))
        ki = S_SIMD.alloc_local((acc_fast - 1) * 2 if acc_fast > 6 else 12, "float32")
        for t in T.Unroll(acc_fast, explicit=True):
            toff = t * HEAD_DIM
            nt = T.simd.vld(scratch[off_n + t], "BRC_B32")
            kl, kh = T.simd.vmul(_unpack_16_64(rawk_ub, rk_base + toff, m32), nt, m32), T.simd.vmul(_unpack_16_64(rawk_ub, rk_base + toff + 64, m32), nt, m32)
            Gl, Gh = T.simd.vadd(Gl, T.simd.vld(gk_ub[gk_base + toff]), m32), T.simd.vadd(Gh, T.simd.vld(gk_ub[gk_base + toff + 64]), m32)
            eGl, eGh = T.simd.vexp(Gl, m32), T.simd.vexp(Gh, m32)
            kfl, kfh = T.simd.vmul(kl, eGl, m32), T.simd.vmul(kh, eGh, m32)
            T.simd.vsts(scratch[off_keff + toff], kfl, m32); T.simd.vsts(scratch[off_keff + toff + 64], kfh, m32)
            for j in T.Unroll(acc_fast - 1, explicit=True):
                if j < t: _rp_dot(t, j, ki[2 * j], ki[2 * j + 1], kfl, kfh, scratch, off_a, m32, m1_32)
            if t < acc_fast - 1:
                ki[2 * t] = T.simd.vmul(kl, T.simd.vexp(T.simd.vneg(Gl, m32), m32), m32)
                ki[2 * t + 1] = T.simd.vmul(kh, T.simd.vexp(T.simd.vneg(Gh, m32), m32), m32)
            else:
                T.simd.vsts(scratch[off_dec], eGl, m32); T.simd.vsts(scratch[off_dec + 64], eGh, m32)
                for j in T.Unroll(acc_fast - 1, explicit=True):
                    T.simd.vsts(scratch[off_kinv + j * 128], T.simd.vmul(ki[2 * j], eGl, m32), m32)
                    T.simd.vsts(scratch[off_kinv + j * 128 + 64], T.simd.vmul(ki[2 * j + 1], eGh, m32), m32)
                T.simd.vsts(scratch[off_kinv + t * 128], kl, m32); T.simd.vsts(scratch[off_kinv + t * 128 + 64], kh, m32)
        T.simd.mem_bar("VST_VLD")
@T.macro
def vf_neutral_tail_m10(rk_ub, rk_base, rv_ub, rv_base, gk_ub, gk_base, bt_ub, b_base, acc, target: int):
    with T.SimdVF():
        m32, m16, m1 = S_SIMD.pset(32, "PAT_ALL"), S_SIMD.pset(16, "PAT_ALL"), S_SIMD.pset(32, "PAT_VL1")
        zf, zb = S_SIMD.vdup(T.float32(0.0), "float32"), S_SIMD.vdup(T.bfloat16(0.0), "bfloat16")
        for t in T.serial(acc, target):
            off = t * HEAD_DIM
            S_SIMD.vsts(rk_ub[rk_base + off], zb, m16, "NORM_B16")
            S_SIMD.vsts(rv_ub[rv_base + off], zb, m16, "NORM_B16")
            S_SIMD.vsts(gk_ub[gk_base + off], zf, m32, "NORM_B32")
            S_SIMD.vsts(gk_ub[gk_base + off + 64], zf, m32, "NORM_B32")
            S_SIMD.vsts(bt_ub[b_base + t], zf, m1, "ONEPT_B32")
        S_SIMD.mem_bar("VST_VLD")
@T.macro
def vf_replay_1tap_16(st16, st_f32, st_b, sc, sb, rk_ub, rk_b, rv_ub, rv_b, gk_ub, gk_b, bt_ub, b_b, use_f32_cache: bool = False):
    with T.SimdVF():
        m32, m1 = S_SIMD.pset(32, "PAT_ALL"), S_SIMD.pset(32, "PAT_VL1")
        kl_r, kh_r = _unpack_16_64(rk_ub, rk_b, m32), _unpack_16_64(rk_ub, rk_b + 64, m32)
        n2 = S_SIMD.vcadd(_fma(kh_r, kh_r, S_SIMD.vmul(kl_r, kl_r, m32), m32), m32)
        nt = S_SIMD.vdupv(S_SIMD.vdiv(S_SIMD.vdup(T.float32(1.0), "float32", m1), S_SIMD.vsqrt(S_SIMD.vadds(n2, T.float32(QK_L2NORM_EPS), m1), m1), m1, precision="ftz_true"), m32, "POS_LOWEST")
        k0l, k0h = T.simd.vmul(kl_r, nt, m32), T.simd.vmul(kh_r, nt, m32)
        dl, dh = T.simd.vexp(T.simd.vld(gk_ub[gk_b]), m32), T.simd.vexp(T.simd.vld(gk_ub[gk_b + 64]), m32)
        kfl, kfh = T.simd.vmul(k0l, dl, m32), T.simd.vmul(k0h, dh, m32)
        bv = T.simd.vld(bt_ub[b_b], "BRC_B32")
        vl, vh = _unpack_16_64(rv_ub, rv_b, m32), _unpack_16_64(rv_ub, rv_b + 64, m32)
        s0l, s0h = T.alloc_var("float32x64", init=_unpack_16_64(st16, st_b, m32)), T.alloc_var("float32x64", init=_unpack_16_64(st16, st_b + 64, m32))
        s1l, s1h = T.alloc_var("float32x64", init=_unpack_16_64(st16, st_b + 128, m32)), T.alloc_var("float32x64", init=_unpack_16_64(st16, st_b + 192, m32))
        for v2 in T.serial(63):
            v = v2 * 2; r0 = st_b + v * HEAD_DIM; nxt = r0 + 256; cf = v * HEAD_DIM
            kv0 = T.simd.vcadd(_fma(s0h, kfh, T.simd.vmul(s0l, kfl, m32), m32), m32)
            kv1 = T.simd.vcadd(_fma(s1h, kfh, T.simd.vmul(s1l, kfl, m32), m32), m32)
            if use_f32_cache: S_SIMD.vsts(st_f32[cf], s0l, m32, "NORM_B32"); S_SIMD.vsts(st_f32[cf + 64], s0h, m32, "NORM_B32")
            n0l, n0h = _unpack_16_64(st16, nxt, m32), _unpack_16_64(st16, nxt + 64, m32)
            T.simd.vsts(sc[sb + 128 + v], kv0, m1, "ONEPT_B32"); T.simd.vsts(sc[sb + 128 + v + 1], kv1, m1, "ONEPT_B32")
            if use_f32_cache: S_SIMD.vsts(st_f32[cf + 128], s1l, m32, "NORM_B32"); S_SIMD.vsts(st_f32[cf + 192], s1h, m32, "NORM_B32")
            n1l, n1h = _unpack_16_64(st16, nxt + 128, m32), _unpack_16_64(st16, nxt + 192, m32)
            s0l, s0h, s1l, s1h = n0l, n0h, n1l, n1h
        if use_f32_cache:
            S_SIMD.vsts(st_f32[126 * HEAD_DIM], s0l, m32, "NORM_B32"); S_SIMD.vsts(st_f32[126 * HEAD_DIM + 64], s0h, m32, "NORM_B32")
            S_SIMD.vsts(st_f32[127 * HEAD_DIM], s1l, m32, "NORM_B32"); S_SIMD.vsts(st_f32[127 * HEAD_DIM + 64], s1h, m32, "NORM_B32")
        T.simd.vsts(sc[sb + 254], T.simd.vcadd(_fma(s0h, kfh, T.simd.vmul(s0l, kfl, m32), m32), m32), m1, "ONEPT_B32")
        T.simd.vsts(sc[sb + 255], T.simd.vcadd(_fma(s1h, kfh, T.simd.vmul(s1l, kfl, m32), m32), m32), m1, "ONEPT_B32")
        T.simd.mem_bar("VST_VLD")
        T.simd.vsts(sc[sb + 128], T.simd.vmul(T.simd.vsub(vl, T.simd.vld(sc[sb + 128]), m32), bv, m32), m32)
        T.simd.vsts(sc[sb + 192], T.simd.vmul(T.simd.vsub(vh, T.simd.vld(sc[sb + 192]), m32), bv, m32), m32)
        T.simd.mem_bar("VST_VLD")
        rd_b, rd_bf = (0 if use_f32_cache else st_b), (not use_f32_cache)
        s0l, s0h = _load_st_half(st16, st_f32, rd_b, rd_bf, m32), _load_st_half(st16, st_f32, rd_b + 64, rd_bf, m32)
        s1l, s1h = _load_st_half(st16, st_f32, rd_b + 128, rd_bf, m32), _load_st_half(st16, st_f32, rd_b + 192, rd_bf, m32)
        for v2 in T.serial(63):
            v = v2 * 2; r0 = st_b + v * HEAD_DIM; nxt = rd_b + (v + 2) * HEAD_DIM
            d0, d1 = T.simd.vld(sc[sb + 128 + v], "BRC_B32"), T.simd.vld(sc[sb + 128 + v + 1], "BRC_B32")
            o0l, o0h = _fma(d0, k0l, T.simd.vmul(s0l, dl, m32), m32), _fma(d0, k0h, T.simd.vmul(s0h, dh, m32), m32)
            n0l, n0h = _load_st_half(st16, st_f32, nxt, rd_bf, m32), _load_st_half(st16, st_f32, nxt + 64, rd_bf, m32)
            o1l, o1h = _fma(d1, k0l, T.simd.vmul(s1l, dl, m32), m32), _fma(d1, k0h, T.simd.vmul(s1h, dh, m32), m32)
            n1l, n1h = _load_st_half(st16, st_f32, nxt + 128, rd_bf, m32), _load_st_half(st16, st_f32, nxt + 192, rd_bf, m32)
            _store_16_128(st16, r0, o0l, o0h, m32); _store_16_128(st16, r0 + 128, o1l, o1h, m32)
            s0l, s0h, s1l, s1h = n0l, n0h, n1l, n1h
        d0, d1 = T.simd.vld(sc[sb + 254], "BRC_B32"), T.simd.vld(sc[sb + 255], "BRC_B32")
        _store_16_128(st16, st_b + 126 * HEAD_DIM, _fma(d0, k0l, T.simd.vmul(s0l, dl, m32), m32), _fma(d0, k0h, T.simd.vmul(s0h, dh, m32), m32), m32)
        _store_16_128(st16, st_b + 127 * HEAD_DIM, _fma(d1, k0l, T.simd.vmul(s1l, dl, m32), m32), _fma(d1, k0h, T.simd.vmul(s1h, dh, m32), m32), m32)
        if not use_f32_cache: T.simd.mem_bar("VST_VLD")
@T.macro
def _load_st_half(st16, st_f32, off, is_16: bool, m32):
    if is_16: return _unpack_16_64(st16, off, m32)
    return T.simd.vld(st_f32[off])
@T.macro
def vf_matvec_h0_pipe(st16, st_f32, st_b, k_ub, k_b, u_ub, u_b, acc: int, is_16: bool, use_f32_cache: bool = False):
    with T.SimdVF():
        m32, m1 = T.simd.pset(32), T.simd.pset(32, "PAT_VL1")
        kv = S_SIMD.alloc_local(acc * 2, "float32")
        for t in T.Unroll(acc, explicit=True):
            kv[2 * t] = T.simd.vld(k_ub[k_b + t * 128]); kv[2 * t + 1] = T.simd.vld(k_ub[k_b + t * 128 + 64])
        if acc >= 4:
            ps = S_SIMD.alloc_local(acc, "float32")
            sl, sh = T.alloc_var("float32x64", init=_load_st_half(st16, st_f32, st_b, is_16, m32)), T.alloc_var("float32x64", init=_load_st_half(st16, st_f32, st_b + 64, is_16, m32))
            snh = T.alloc_var("float32x64", init=sh)
            for v in T.serial(HEAD_DIM - 1):
                nxt = st_b + (v + 1) * HEAD_DIM
                for t in T.Unroll(acc, explicit=True): ps[t] = T.simd.vmul(sl, kv[2 * t], m32)
                if use_f32_cache: S_SIMD.vsts(st_f32[v * HEAD_DIM], sl, m32, "NORM_B32")
                snl = _load_st_half(st16, st_f32, nxt, is_16, m32)
                for t in T.Unroll(acc, explicit=True):
                    p = _fma(sh, kv[2 * t + 1], ps[t], m32)
                    if t == acc - 2:
                        if use_f32_cache: S_SIMD.vsts(st_f32[v * HEAD_DIM + 64], sh, m32, "NORM_B32")
                        snh = _load_st_half(st16, st_f32, nxt + 64, is_16, m32)
                    T.simd.vsts(u_ub[u_b + t * 128 + v], T.simd.vcadd(p, m32), m1, "ONEPT_B32")
                sl, sh = snl, snh
            vl = HEAD_DIM - 1
            if use_f32_cache: S_SIMD.vsts(st_f32[vl * HEAD_DIM], sl, m32, "NORM_B32"); S_SIMD.vsts(st_f32[vl * HEAD_DIM + 64], sh, m32, "NORM_B32")
            for t in T.Unroll(acc, explicit=True): T.simd.vsts(u_ub[u_b + t * 128 + vl], T.simd.vcadd(_fma(sh, kv[2 * t + 1], T.simd.vmul(sl, kv[2 * t], m32), m32), m32), m1, "ONEPT_B32")
        else:
            p0, p1 = S_SIMD.alloc_local(acc, "float32"), S_SIMD.alloc_local(acc, "float32")
            s0l, s0h = T.alloc_var("float32x64", init=_load_st_half(st16, st_f32, st_b, is_16, m32)), T.alloc_var("float32x64", init=_load_st_half(st16, st_f32, st_b + 64, is_16, m32))
            s1l, s1h = T.alloc_var("float32x64", init=_load_st_half(st16, st_f32, st_b + 128, is_16, m32)), T.alloc_var("float32x64", init=_load_st_half(st16, st_f32, st_b + 192, is_16, m32))
            for v2 in T.serial(63):
                v = v2 * 2; nxt = st_b + (v + 2) * HEAD_DIM; cf = v * HEAD_DIM
                for t in T.Unroll(acc, explicit=True): p0[t] = T.simd.vmul(s0l, kv[2 * t], m32); p1[t] = T.simd.vmul(s1l, kv[2 * t], m32)
                if use_f32_cache: S_SIMD.vsts(st_f32[cf], s0l, m32, "NORM_B32"); S_SIMD.vsts(st_f32[cf + 128], s1l, m32, "NORM_B32")
                n0l = _load_st_half(st16, st_f32, nxt, is_16, m32)
                for t in T.Unroll(acc, explicit=True): T.simd.vsts(u_ub[u_b + t * 128 + v], T.simd.vcadd(_fma(s0h, kv[2 * t + 1], p0[t], m32), m32), m1, "ONEPT_B32")
                if use_f32_cache: S_SIMD.vsts(st_f32[cf + 64], s0h, m32, "NORM_B32")
                n0h = _load_st_half(st16, st_f32, nxt + 64, is_16, m32)
                for t in T.Unroll(acc, explicit=True): T.simd.vsts(u_ub[u_b + t * 128 + v + 1], T.simd.vcadd(_fma(s1h, kv[2 * t + 1], p1[t], m32), m32), m1, "ONEPT_B32")
                if use_f32_cache: S_SIMD.vsts(st_f32[cf + 192], s1h, m32, "NORM_B32")
                n1l, n1h = _load_st_half(st16, st_f32, nxt + 128, is_16, m32), _load_st_half(st16, st_f32, nxt + 192, is_16, m32)
                s0l, s0h, s1l, s1h = n0l, n0h, n1l, n1h
            v = 126; cf = v * HEAD_DIM
            if use_f32_cache:
                S_SIMD.vsts(st_f32[cf], s0l, m32, "NORM_B32"); S_SIMD.vsts(st_f32[cf + 64], s0h, m32, "NORM_B32")
                S_SIMD.vsts(st_f32[cf + 128], s1l, m32, "NORM_B32"); S_SIMD.vsts(st_f32[cf + 192], s1h, m32, "NORM_B32")
            for t in T.Unroll(acc, explicit=True):
                T.simd.vsts(u_ub[u_b + t * 128 + v], T.simd.vcadd(_fma(s0h, kv[2 * t + 1], T.simd.vmul(s0l, kv[2 * t], m32), m32), m32), m1, "ONEPT_B32")
                T.simd.vsts(u_ub[u_b + t * 128 + v + 1], T.simd.vcadd(_fma(s1h, kv[2 * t + 1], T.simd.vmul(s1l, kv[2 * t], m32), m32), m32), m1, "ONEPT_B32")
        T.simd.mem_bar("VST_VLD")
@T.macro
def _c2_step(ul, uh, rv_ub, rv_b, bt_ub, b_b, sc, o_u, ti: int, m32):
    toff = ti * HEAD_DIM; bv = T.simd.vld(bt_ub[b_b + ti], "BRC_B32")
    dl, dh = T.simd.vmul(T.simd.vsub(_unpack_16_64(rv_ub, rv_b + toff, m32), ul, m32), bv, m32), T.simd.vmul(T.simd.vsub(_unpack_16_64(rv_ub, rv_b + toff + 64, m32), uh, m32), bv, m32)
    T.simd.vsts(sc[o_u + toff], dl, m32); T.simd.vsts(sc[o_u + toff + 64], dh, m32)
    return dl, dh
@T.macro
def vf_replay_stagec2_reg(sc, sb, rv_ub, rv_b, bt_ub, b_b, acc: int, max_k: int = 6):
    with T.SimdVF():
        m32 = T.simd.pset(32); o_u, o_a = sb + max_k * 256, sb + max_k * 384 + 128
        uv = S_SIMD.alloc_local(acc * 2, "float32")
        for t in T.Unroll(acc, explicit=True):
            uv[2 * t] = T.simd.vld(sc[o_u + t * 128]); uv[2 * t + 1] = T.simd.vld(sc[o_u + t * 128 + 64])
        for t in T.Unroll(acc, explicit=True):
            dl, dh = _c2_step(uv[2 * t], uv[2 * t + 1], rv_ub, rv_b, bt_ub, b_b, sc, o_u, t, m32)
            for j in T.Unroll(acc, explicit=True):
                if j > t:
                    aj = T.simd.vld(sc[o_a + j * 8 + t], "BRC_B32")
                    uv[2 * j] = _fma(aj, dl, uv[2 * j], m32); uv[2 * j + 1] = _fma(aj, dh, uv[2 * j + 1], m32)
        T.simd.mem_bar("VST_VLD")
@T.macro
def vf_replay_stagee_pipe(st16, st_f32, st_b, sc, sb, acc: int, is_16: bool, use_f32_cache: bool = False, max_k: int = 6):
    with T.SimdVF():
        m32 = T.simd.pset(32); o_ke, o_u, o_dc = sb, sb + max_k * 256, sb + max_k * 384
        rd_b, rd_bf = (0 if use_f32_cache else st_b), (is_16 and (not use_f32_cache))
        dl, dh = T.simd.vld(sc[o_dc]), T.simd.vld(sc[o_dc + 64])
        kv = S_SIMD.alloc_local(acc * 2, "float32")
        for t in T.Unroll(acc, explicit=True):
            kv[2 * t] = T.simd.vld(sc[o_ke + t * 128]); kv[2 * t + 1] = T.simd.vld(sc[o_ke + t * 128 + 64])
        s0l, s0h = T.alloc_var("float32x64", init=_load_st_half(st16, st_f32, rd_b, rd_bf, m32)), T.alloc_var("float32x64", init=_load_st_half(st16, st_f32, rd_b + 64, rd_bf, m32))
        s1l, s1h = T.alloc_var("float32x64", init=_load_st_half(st16, st_f32, rd_b + 128, rd_bf, m32)), T.alloc_var("float32x64", init=_load_st_half(st16, st_f32, rd_b + 192, rd_bf, m32))
        n0l, n0h = T.alloc_var("float32x64", init=s0l), T.alloc_var("float32x64", init=s0h)
        n1l, n1h = T.alloc_var("float32x64", init=s1l), T.alloc_var("float32x64", init=s1h)
        for v2 in T.serial(63):
            v = v2 * 2; r0 = st_b + v * HEAD_DIM; rn0 = rd_b + (v + 2) * HEAD_DIM
            s0l, s0h, s1l, s1h = T.simd.vmul(s0l, dl, m32), T.simd.vmul(s0h, dh, m32), T.simd.vmul(s1l, dl, m32), T.simd.vmul(s1h, dh, m32)
            for t in T.Unroll(acc, explicit=True):
                da, db = T.simd.vld(sc[o_u + t * 128 + v], "BRC_B32"), T.simd.vld(sc[o_u + t * 128 + v + 1], "BRC_B32")
                if t == acc - 2: n0l, n0h = _load_st_row(st16, st_f32, rn0, rd_bf, m32)
                elif t == acc - 1: n1l, n1h = _load_st_row(st16, st_f32, rn0 + 128, rd_bf, m32)
                T.simd.vmula(s0l, da, kv[2 * t], m32); T.simd.vmula(s0h, da, kv[2 * t + 1], m32)
                T.simd.vmula(s1l, db, kv[2 * t], m32); T.simd.vmula(s1h, db, kv[2 * t + 1], m32)
            _store_st_row(st16, st_f32, r0, s0l, s0h, is_16, m32); _store_st_row(st16, st_f32, r0 + 128, s1l, s1h, is_16, m32)
            s0l, s0h, s1l, s1h = n0l, n0h, n1l, n1h
        v = 126; r0 = st_b + v * HEAD_DIM
        s0l, s0h, s1l, s1h = T.simd.vmul(s0l, dl, m32), T.simd.vmul(s0h, dh, m32), T.simd.vmul(s1l, dl, m32), T.simd.vmul(s1h, dh, m32)
        for t in T.Unroll(acc, explicit=True):
            da, db = T.simd.vld(sc[o_u + t * 128 + v], "BRC_B32"), T.simd.vld(sc[o_u + t * 128 + v + 1], "BRC_B32")
            T.simd.vmula(s0l, da, kv[2 * t], m32); T.simd.vmula(s0h, da, kv[2 * t + 1], m32); T.simd.vmula(s1l, db, kv[2 * t], m32); T.simd.vmula(s1h, db, kv[2 * t + 1], m32)
        _store_st_row(st16, st_f32, r0, s0l, s0h, is_16, m32); _store_st_row(st16, st_f32, r0 + 128, s1l, s1h, is_16, m32)
        if (not use_f32_cache) or (not is_16): T.simd.mem_bar("VST_VLD")
@T.macro
def _vf_replay_k(st16, st_f32, st_base, scratch, s_base, rk_ub, rk_base, rv_ub, rv_base, gk_ub, gk_base, bt_ub, b_base, k_t: int, state_is_16: bool, use_f32_cache: bool, max_k: int = 6):
    vf_replay_prep(scratch, s_base, rk_ub, rk_base, gk_ub, gk_base, k_t, k_t, max_k=max_k)
    vf_matvec_h0_pipe(st16, st_f32, st_base, scratch, s_base + max_k * 128, scratch, s_base + max_k * 256, k_t, state_is_16, use_f32_cache)
    vf_replay_stagec2_reg(scratch, s_base, rv_ub, rv_base, bt_ub, b_base, k_t, max_k=max_k)
    vf_replay_stagee_pipe(st16, st_f32, st_base, scratch, s_base, k_t, state_is_16, use_f32_cache, max_k=max_k)
@T.macro
def vf_replay_chunk(st16, st_f32, st_base, scratch, s_base, rk_ub, rk_base, rv_ub, rv_base, gk_ub, gk_base, bt_ub, b_base, acc, state_is_16: bool, use_f32_cache: bool = False, max_k: int = 6):
    if acc == 1 and state_is_16:
        vf_replay_1tap_16(st16, st_f32, st_base, scratch, s_base, rk_ub, rk_base, rv_ub, rv_base, gk_ub, gk_base, bt_ub, b_base, use_f32_cache)
    elif acc <= 2:
        if acc < 2: vf_neutral_tail_m10(rk_ub, rk_base, rv_ub, rv_base, gk_ub, gk_base, bt_ub, b_base, acc, 2)
        _vf_replay_k(st16, st_f32, st_base, scratch, s_base, rk_ub, rk_base, rv_ub, rv_base, gk_ub, gk_base, bt_ub, b_base, 2, state_is_16, use_f32_cache, max_k=6)
    elif acc == 3:
        _vf_replay_k(st16, st_f32, st_base, scratch, s_base, rk_ub, rk_base, rv_ub, rv_base, gk_ub, gk_base, bt_ub, b_base, 3, state_is_16, use_f32_cache, max_k=6)
    elif acc == 4:
        _vf_replay_k(st16, st_f32, st_base, scratch, s_base, rk_ub, rk_base, rv_ub, rv_base, gk_ub, gk_base, bt_ub, b_base, 4, state_is_16, use_f32_cache, max_k=6)
    elif acc == 5:
        _vf_replay_k(st16, st_f32, st_base, scratch, s_base, rk_ub, rk_base, rv_ub, rv_base, gk_ub, gk_base, bt_ub, b_base, 5, state_is_16, use_f32_cache, max_k=6)
    elif max_k <= 6 or acc == 6:
        _vf_replay_k(st16, st_f32, st_base, scratch, s_base, rk_ub, rk_base, rv_ub, rv_base, gk_ub, gk_base, bt_ub, b_base, 6, state_is_16, use_f32_cache, max_k=6)
    else:
        if acc < 8: vf_neutral_tail_m10(rk_ub, rk_base, rv_ub, rv_base, gk_ub, gk_base, bt_ub, b_base, acc, 8)
        vf_replay_prep(scratch, s_base, rk_ub, rk_base, gk_ub, gk_base, 4, 4, max_k=6)
        vf_matvec_h0_pipe(st16, st_f32, st_base, scratch, s_base + 768, scratch, s_base + 1536, 4, True, True)
        vf_replay_stagec2_reg(scratch, s_base, rv_ub, rv_base, bt_ub, b_base, 4, max_k=6)
        vf_replay_stagee_pipe(st16, st_f32, 0, scratch, s_base, 4, False, True, max_k=6)
        vf_replay_prep(scratch, s_base, rk_ub, rk_base + 512, gk_ub, gk_base + 512, 4, 4, max_k=6)
        vf_matvec_h0_pipe(st16, st_f32, 0, scratch, s_base + 768, scratch, s_base + 1536, 4, False, False)
        vf_replay_stagec2_reg(scratch, s_base, rv_ub, rv_base + 512, bt_ub, b_base + 4, 4, max_k=6)
        vf_replay_stagee_pipe(st16, st_f32, st_base, scratch, s_base, 4, True, True, max_k=6)
@T.macro
def aiv_sync_inter(flag_id: int):
    T.ascend_pipe_barrier("PIPE_MTE3"); T.ascend_set_flag("S_MTE3", 5); T.ascend_wait_flag("S_MTE3", 5)
    T.ascend_sync_inter_arrive("PIPE_MTE3", flag_id); T.ascend_sync_inter_wait("PIPE_S", flag_id)
    T.ascend_set_flag("S_MTE2", 5); T.ascend_wait_flag("S_MTE2", 5)
@T.macro
def _aiv_load_convw_m10(ConvW, ub_cw_tmp, ub_filters, start=0, groups: int = 4):
    for b_id in T.serial(start, start + groups):
        T.copy(ConvW[(0 * 12 + b_id * 3) * 512 : (0 * 12 + b_id * 3 + 3) * 512], ub_cw_tmp[0:1536], l2_cache_ctrl="normal_fv")
        T.copy(ConvW[(1 * 12 + b_id * 3) * 512 : (1 * 12 + b_id * 3 + 3) * 512], ub_cw_tmp[1536:3072], l2_cache_ctrl="normal_fv")
        T.copy(ConvW[(2 * 12 + b_id * 3) * 512 : (2 * 12 + b_id * 3 + 3) * 512], ub_cw_tmp[3072:4608], l2_cache_ctrl="normal_fv")
        _m10_ev("MTE2_V")
        vf_pre_deinterleave_convw_3h(ub_cw_tmp, ub_filters, (b_id - start) * 36)
        _m10_ev("V_MTE2")
@T.macro
def _aiv_stagea_seq_m10(
    ConvState, WsQKV, WsDecay, WsBeta, RawV, RawK, RingG, RingBeta, WsKQ,
    sa_cs_3h, sa_qkv_3h, sa_dec_3h, sa_beta, ub_filters, ub_alog, ub_dtbias,
    sa_acts, ub_rawv, sa_g, sa_b, sa_kq, sa_qknorm, ub_lcoef,
    seq_s, csl, rsl, ca_off, b_start, h0_col, h0_sc, rv_base,
    n_bundles: int, heads_per_aiv: int, c_save: int, lower_bound_val, persist_rawv: bool,
    S_tok: int = 6, sa_zrow=None, preloaded_cs0: bool = False, input_seq=None,
    WsKQ_lo=None, WsKQ_inv=None, sa_kq_lo=None, sa_inv=None,
):
    row0 = (seq_s if input_seq is None else input_seq) * S_tok
    T.copy(WsBeta[row0 : row0 + S_tok, :], sa_beta[0:S_tok, :], l2_cache_ctrl="normal_fv")
    for br in T.serial(3):
        if (not preloaded_cs0) and (csl >= 0): T.copy(ConvState[csl, ca_off : ca_off + 3, br * P_DIM + h0_col : br * P_DIM + h0_col + 384], sa_cs_3h[0, br, :, :], l2_cache_ctrl="notalloc_keep")
        T.copy(WsQKV[row0 : row0 + S_tok, br * P_DIM + h0_col : br * P_DIM + h0_col + 384], sa_qkv_3h[0, br, :, :], l2_cache_ctrl="normal_fv")
    T.copy(WsDecay[row0 : row0 + S_tok, h0_col : h0_col + 384], sa_dec_3h[0, :, :], l2_cache_ctrl="normal_fv")
    T.ascend_set_flag("MTE2_V", 2); T.ascend_set_flag("MTE2_MTE3", 2)
    for bi in T.serial(n_bundles):
        b_id = b_start + bi
        bsl, bnxt = bi & 1, (bi & 1) ^ 1
        _wait_b2("MTE2_V", 2, bsl); _wait_b2("MTE2_MTE3", 2, bsl)
        if bi + 1 < n_bundles:
            if bi >= 1: _wait_b2("V_MTE2", 2, bnxt); _wait_b2("MTE3_MTE2", 2, bnxt)
            c_n = (b_id + 1) * 384
            for br in T.serial(3):
                if csl >= 0: T.copy(ConvState[csl, ca_off : ca_off + 3, br * P_DIM + c_n : br * P_DIM + c_n + 384], sa_cs_3h[bnxt, br, :, :], l2_cache_ctrl="notalloc_keep")
                T.copy(WsQKV[row0 : row0 + S_tok, br * P_DIM + c_n : br * P_DIM + c_n + 384], sa_qkv_3h[bnxt, br, :, :], l2_cache_ctrl="normal_fv")
            T.copy(WsDecay[row0 : row0 + S_tok, c_n : c_n + 384], sa_dec_3h[bnxt, :, :], l2_cache_ctrl="normal_fv")
            _set_b2("MTE2_V", 2, bnxt); _set_b2("MTE2_MTE3", 2, bnxt)
        c_c = b_id * 384
        if csl >= 0:
            for br in T.serial(3):
                if c_save > S_tok:
                    T.copy(sa_cs_3h[bsl, br, 3 + S_tok - c_save : 3, :], ConvState[csl, 0 : c_save - S_tok, br * P_DIM + c_c : br * P_DIM + c_c + 384], l2_cache_ctrl="notalloc_clean")
                    T.copy(sa_qkv_3h[bsl, br, 0:S_tok, :], ConvState[csl, c_save - S_tok : c_save, br * P_DIM + c_c : br * P_DIM + c_c + 384], l2_cache_ctrl="notalloc_clean")
                else:
                    T.copy(sa_qkv_3h[bsl, br, S_tok - c_save : S_tok, :], ConvState[csl, 0 : c_save, br * P_DIM + c_c : br * P_DIM + c_c + 384], l2_cache_ctrl="notalloc_clean")
        if bi + 2 < n_bundles: _set_b2("MTE3_MTE2", 2, bsl)
        for side in T.serial(3):
            lhd = bi * 3 + side
            hd, sl = h0_sc + lhd, lhd & 1
            if lhd >= 2: _wait_b2("MTE3_V", 0, sl)
            rv_i = rv_base + lhd
            vf_stage_a_m10(sa_cs_3h, sa_qkv_3h, sa_dec_3h, sa_beta, ub_filters, ub_alog, ub_dtbias, sa_acts, ub_rawv, sa_g, sa_b, sa_kq, sa_qknorm, ub_lcoef, bsl, side, sl, hd, (rv_i if persist_rawv else 0), rv_i * S_tok, lower_bound_val, persist_rawv, S_tok=S_tok, sa_kq_lo=sa_kq_lo, sa_inv=sa_inv)
            _set_b2("V_MTE3", 0, sl); _wait_b2("V_MTE3", 0, sl)
            if rsl >= 0:
                if csl >= 0:
                    if persist_rawv: T.copy(ub_rawv[rv_i, :, :], RawV[rsl, hd, 0:S_tok, :], l2_cache_ctrl="notalloc_clean")
                    else: T.copy(sa_acts[sl, 2, :, :], RawV[rsl, hd, 0:S_tok, :], l2_cache_ctrl="normal_lv")
                    T.copy(sa_acts[sl, 1, :, :], RawK[rsl, hd, 0:S_tok, :], l2_cache_ctrl="notalloc_clean")
                else:
                    for tz in T.serial(S_tok):
                        if sa_zrow is not None:
                            T.copy(sa_zrow[0:1, :], RawV[rsl, hd, tz : tz + 1, :], l2_cache_ctrl="notalloc_clean")
                            T.copy(sa_zrow[0:1, :], RawK[rsl, hd, tz : tz + 1, :], l2_cache_ctrl="notalloc_clean")
                        else:
                            if sa_kq.dtype == "float16":
                                zero_kq = T.view(sa_kq, (2, 16, 128), "bfloat16")
                                T.copy(zero_kq[sl, 6:7, :], RawV[rsl, hd, tz : tz + 1, :], l2_cache_ctrl="notalloc_clean")
                                T.copy(zero_kq[sl, 6:7, :], RawK[rsl, hd, tz : tz + 1, :], l2_cache_ctrl="notalloc_clean")
                            else:
                                T.copy(sa_kq[sl, 6:7, :], RawV[rsl, hd, tz : tz + 1, :], l2_cache_ctrl="notalloc_clean")
                                T.copy(sa_kq[sl, 6:7, :], RawK[rsl, hd, tz : tz + 1, :], l2_cache_ctrl="notalloc_clean")
                T.copy(sa_g[sl, :, :], RingG[rsl, hd, 0:S_tok, :], l2_cache_ctrl="notalloc_clean")
                T.copy(sa_b[sl, 0:S_tok], RingBeta[rsl, hd, 0:S_tok], l2_cache_ctrl="notalloc_clean")
            elif (not persist_rawv) and (csl >= 0):
                T.copy(sa_acts[sl, 2, :, :], WsDecay[row0 : row0 + S_tok, hd * HEAD_DIM : (hd + 1) * HEAD_DIM], l2_cache_ctrl="normal_lv")
            T.copy(sa_kq[sl, :, :], WsKQ[seq_s, b_id, side * 16 : (side + 1) * 16, :], l2_cache_ctrl="normal_lv")
            if WsKQ_lo is not None and sa_kq_lo is not None and sa_inv is not None and WsKQ_inv is not None:
                T.copy(sa_kq_lo[sl, :, :], WsKQ_lo[seq_s, b_id, side * 16 : (side + 1) * 16, :], l2_cache_ctrl="normal_lv")
                T.copy(sa_inv[sl, :], WsKQ_inv[seq_s, hd, :], l2_cache_ctrl="normal_lv")
            if lhd + 2 < heads_per_aiv: _set_b2("MTE3_V", 0, sl)
        if bi + 2 < n_bundles: _set_b2("V_MTE2", 2, bsl)
    _m10_ev("MTE3_MTE2"); _m10_ev("V_MTE2")
    T.ascend_pipe_barrier("PIPE_MTE3")
@T.macro
def _aiv_stagea_conv_only_m10(ConvState, WsQKV, sa_cs_3h, sa_qkv_3h, seq_s, csl, ca_off, b_start, n_bundles: int, c_save: int, S_tok: int = 6):
    row0 = seq_s * S_tok
    for bi in T.serial(n_bundles):
        c_c = (b_start + bi) * 384
        for br in T.serial(3):
            if c_save > S_tok:
                T.copy(ConvState[csl, ca_off : ca_off + 3, br * P_DIM + c_c : br * P_DIM + c_c + 384], sa_cs_3h[0, br, :, :], l2_cache_ctrl="notalloc_keep")
            T.copy(WsQKV[row0 : row0 + S_tok, br * P_DIM + c_c : br * P_DIM + c_c + 384], sa_qkv_3h[0, br, :, :], l2_cache_ctrl="normal_fv")
        _m10_ev("MTE2_MTE3")
        for br in T.serial(3):
            if c_save > S_tok:
                T.copy(sa_cs_3h[0, br, 3 + S_tok - c_save : 3, :], ConvState[csl, 0 : c_save - S_tok, br * P_DIM + c_c : br * P_DIM + c_c + 384], l2_cache_ctrl="notalloc_clean")
                T.copy(sa_qkv_3h[0, br, 0:S_tok, :], ConvState[csl, c_save - S_tok : c_save, br * P_DIM + c_c : br * P_DIM + c_c + 384], l2_cache_ctrl="notalloc_clean")
            else:
                T.copy(sa_qkv_3h[0, br, S_tok - c_save : S_tok, :], ConvState[csl, 0 : c_save, br * P_DIM + c_c : br * P_DIM + c_c + 384], l2_cache_ctrl="notalloc_clean")
        _m10_ev("MTE3_MTE2")
    T.ascend_pipe_barrier("PIPE_MTE3")
@T.macro
def _aic_barrier_and_wake_aiv(flag_id: int, inter_id: int):
    T.ascend_pipe_barrier("PIPE_FIX")
    T.ascend_sync_inter_arrive("PIPE_FIX", inter_id)
    T.ascend_sync_inter_wait("PIPE_FIX", inter_id)
    T.ascend_cross_core_set_flag(4, "PIPE_FIX", flag_id)
    T.ascend_cross_core_set_flag(4, "PIPE_FIX", flag_id + 16)
@T.macro
def _aiv_wait_aic(flag_id: int):
    T.ascend_cross_core_wait_flag(4, "PIPE_S", flag_id); T.ascend_set_flag("S_MTE2", 0); T.ascend_wait_flag("S_MTE2", 0)
@T.macro
def _aiv_barrier_and_wake_aic(flag_id: int, inter_id: int):
    aiv_sync_inter(inter_id); T.ascend_cross_core_set_flag(4, "PIPE_S", flag_id)
@T.macro
def _aic_wait_aiv(flag_id: int):
    T.ascend_cross_core_wait_flag(4, "PIPE_S", flag_id); T.ascend_cross_core_wait_flag(4, "PIPE_S", flag_id + 16)
    T.ascend_set_flag("S_MTE2", 0); T.ascend_wait_flag("S_MTE2", 0)
@T.macro
def _aic_wait_aiv0(bx, flag_id: int, inter_id: int):
    if bx == 0:
        T.ascend_cross_core_wait_flag(4, "PIPE_S", flag_id)
        T.ascend_set_flag("S_MTE2", 0); T.ascend_wait_flag("S_MTE2", 0)
    T.ascend_sync_inter_arrive("PIPE_MTE2", inter_id); T.ascend_sync_inter_wait("PIPE_MTE2", inter_id)
@T.macro
def tp_push_sig_only_8aiv(rank, phase, off_sig0_u32: int, aiv_id, slot, ep_u32, sym_u32, loc_u32, PeerPtrs, ub_sig):
    if aiv_id < 8:
        dst = off_sig0_u32 + slot * 2048 + phase * 128 + rank * 16
        if aiv_id == rank:
            loc_u32[dst] = ep_u32
        else:
            ub_sig[0] = ep_u32
            T.ascend_set_flag("S_MTE3", 5); T.ascend_wait_flag("S_MTE3", 5)
            inbox = T.make_tensor_from_addr(PeerPtrs[aiv_id], (sym_u32,), "uint32")
            T.copy(ub_sig[:8], inbox[dst : dst + 8], l2_cache_ctrl="notalloc_clean")
            T.ascend_set_flag("MTE3_S", 5); T.ascend_wait_flag("MTE3_S", 5)
@T.macro
def tp_poll_only_8aiv(phase, off_sig0_u32: int, aiv_id, slot, ep_u32, loc_u32):
    if aiv_id == 0:
        base = off_sig0_u32 + slot * 2048 + phase * 128
        for r in T.serial(8):
            while loc_u32[base + r * 16] < ep_u32:
                pass
@T.macro
def tp_push_barrier_8aiv(rank, phase, off_sig0_u32: int, aiv_id, slot, ep_u32, sym_u32, loc_u32, PeerPtrs, ub_sig, ub_poll):
    tp_push_sig_only_8aiv(rank, phase, off_sig0_u32, aiv_id, slot, ep_u32, sym_u32, loc_u32, PeerPtrs, ub_sig)
    tp_poll_only_8aiv(phase, off_sig0_u32, aiv_id, slot, ep_u32, loc_u32)
@T.macro
def _push_8peers_u8(ub_src, u0: int, n_len: int, dst_off, p0, p1, p2, p3, p4, p5, p6, p7):
    for p in (p0, p1, p2, p3, p4, p5, p6, p7):
        T.copy(ub_src[u0 : u0 + n_len], p[dst_off : dst_off + n_len], l2_cache_ctrl="normal_lv")
M10_M, M10_KT, M10_WSN = 192, 256, 320
@T.macro
def _m10_ev(kind: str):
    T.ascend_set_flag(kind, 2); T.ascend_wait_flag(kind, 2)
@T.macro
def _m10_wait_pair(pipe: str, tag):
    T.ascend_cross_core_wait_flag(4, pipe, tag); T.ascend_cross_core_wait_flag(4, pipe, tag + 16)
@T.macro
def _m10_acq(depth: int):
    T.ascend_set_flag("M_MTE1", 0); T.ascend_set_flag("M_MTE1", 1)
    for s in T.Unroll(depth, explicit=True): T.ascend_set_flag("MTE1_MTE2", s)
@T.macro
def _m10_drain(depth: int):
    T.ascend_wait_flag("M_MTE1", 0); T.ascend_wait_flag("M_MTE1", 1)
    for s in T.Unroll(depth, explicit=True): T.ascend_wait_flag("MTE1_MTE2", s)
@T.macro
def _m10_consume(i, a, b, sa, sb, a0, b0, sa0, sb0, acc):
    _wait_b2("M_MTE1", 0, i % 2)
    T.copy(a, a0); T.copy(sa, sa0); T.copy(b, b0); T.copy(sb, sb0)
    _set_b2("MTE1_M", 0, i % 2); _wait_b2("MTE1_M", 0, i % 2)
    T.gemm_blockscaled(a0, b0, acc, sa0, sb0, transpose_B=True, clear_accum=(i == 0))
    _set_b2("M_MTE1", 0, i % 2)
@T.macro
def _m10_stream_w(rhs, row, n: int, k, weight_nd: bool, w, raw_w, w_l2: str, dst: int = 0):
    if weight_nd: T.copy(rhs[row : row + n, k * M10_KT : (k + 1) * M10_KT], w[k % 3, dst : dst + n, :], l2_cache_ctrl=w_l2)
    else: T.copy(rhs[k * 8 : (k + 1) * 8, row : row + n, :], raw_w[k % 3, :, dst : dst + n, :], l2_cache_ctrl=w_l2)
@T.macro
def cube_m10_warm_wqkv(W_qkv, W_fa, W_ga, W_fb, W_gb, banks, bx, warm_chunks_rt: int, SW_qkv=None, SW_fa=None, SW_ga=None, SW_beta=None, weight_nd: bool = True, preload_l1: bool = False, m_half: int = M10_M, wide: bool = False):
    if preload_l1 and SW_qkv is not None:
        j_rows = 2 * m_half + 160
        dual_w = T.make_tensor_from_addr(T.access_ptr(banks[0, 0, 0], "rw", extent=3 * j_rows * M10_KT), (3, j_rows, M10_KT), "float8_e4m3fn", storage_scope="shared.l1")
        dual_raw = T.view(dual_w, (3, 8, j_rows, 32), dtype="uint8")
        dual_ws = T.make_tensor_from_addr(T.access_ptr(banks[26, 0, 0], "rw", extent=160 * 128 * 2), (160, 128), "uint16", storage_scope="shared.l1")
        ws = T.make_tensor_from_addr(T.access_ptr(banks[24 if wide else 15, 0, 0], "rw", extent=M10_WSN * 128 * 2), (M10_WSN, 128), "uint16", storage_scope="shared.l1")
        w_l1 = T.make_tensor_from_addr(T.access_ptr(banks[0, 0, 0], "rw", extent=2 * 128 * 512), (2, 128, 512), "uint8", storage_scope="shared.l1")
        _wl = {ws: make_ascend_sf_layout(ws), w_l1: make_ascend_major_k_layout(w_l1)}
        if not wide:
            _wl[dual_ws] = make_ascend_sf_layout(dual_ws)
            if weight_nd: _wl[dual_w] = make_ascend_major_k_layout(dual_w)
            else: _wl[dual_raw] = make_ascend_major_k_layout(dual_raw)
        T.annotate_layout(_wl)
        if wide and bx < 28:
            start = (bx >> 1) * 320
            warm = T.make_tensor_from_addr(T.access_ptr(banks[0,0,0],"rw",extent=3*320*256), (3,320,256),"float8_e4m3fn", storage_scope="shared.l1")
            wnz = T.view(warm,(3,8,320,32),dtype="uint8")
            T.annotate_layout({warm: make_ascend_major_k_layout(warm),wnz: make_ascend_major_k_layout(wnz)})
            T.copy(SW_qkv[start:start+320,:], ws[:,:112], l2_cache_ctrl="normal_lv")
            for k0 in T.Unroll(3, explicit=True): _m10_stream_w(W_qkv,start,320,k0,weight_nd,warm,wnz,"normal_lv")
        elif bx < 28:
            begin = bx * 160
            T.copy(SW_qkv[begin : begin + 160, :], dual_ws[:, :112], l2_cache_ctrl="normal_lv")
            for kw in T.serial(warm_chunks_rt):
                kk = kw + 2
                if weight_nd: T.copy(W_qkv[begin : begin + 160, kk * M10_KT : (kk + 1) * M10_KT], dual_w[2, 2 * m_half : j_rows, :], l2_cache_ctrl="normal_lv")
                else: T.copy(W_qkv[kk * 8 : (kk + 1) * 8, begin : begin + 160, :], dual_raw[2, :, 2 * m_half : j_rows, :], l2_cache_ctrl="normal_lv")
            for k0 in T.Unroll(2, explicit=True):
                if weight_nd: T.copy(W_qkv[begin : begin + 160, k0 * M10_KT : (k0 + 1) * M10_KT], dual_w[k0, 2 * m_half : j_rows, :], l2_cache_ctrl="normal_lv")
                else: T.copy(W_qkv[k0 * 8 : (k0 + 1) * 8, begin : begin + 160, :], dual_raw[k0, :, 2 * m_half : j_rows, :], l2_cache_ctrl="normal_lv")
        else:
            if bx < 30:
                T.copy(SW_beta[0:12, :], ws[:12, :112], l2_cache_ctrl="normal_lv"); T.copy(SW_fa[:, :], ws[16:144, :112], l2_cache_ctrl="normal_lv"); T.copy(SW_qkv[4480:4544, :], ws[144:208, :112], l2_cache_ctrl="normal_lv")
                wfa_w, wfb_w = T.view(W_fa, (14, 128, 512), "uint8"), T.view(W_fb, (6, 128, 512), "uint8")
                for kw in T.serial(7): T.copy(wfa_w[(bx - 28) * 7 + kw, :, :], w_l1[kw & 1, :, :], l2_cache_ctrl="normal_lv")
                for kw in T.serial(3): T.copy(wfb_w[(bx - 28) * 3 + kw, :, :], w_l1[kw & 1, :, :], l2_cache_ctrl="normal_lv")
            else:
                T.copy(SW_ga[:, :], ws[:128, :112], l2_cache_ctrl="normal_lv"); T.copy(SW_qkv[4544:4608, :], ws[128:192, :112], l2_cache_ctrl="normal_lv")
                wga_w, wgb_w = T.view(W_ga, (14, 128, 512), "uint8"), T.view(W_gb, (6, 128, 512), "uint8")
                for kw in T.serial(7): T.copy(wga_w[(bx - 30) * 7 + kw, :, :], w_l1[kw & 1, :, :], l2_cache_ctrl="normal_lv")
                for kw in T.serial(3): T.copy(wgb_w[(bx - 30) * 3 + kw, :, :], w_l1[kw & 1, :, :], l2_cache_ctrl="normal_lv")
        T.ascend_pipe_barrier("PIPE_MTE2")
    elif warm_chunks_rt >= 0:
        w_l1 = T.make_tensor_from_addr(T.access_ptr(banks[0, 0, 0], "rw", extent=2 * 128 * 512), (2, 128, 512), "uint8", storage_scope="shared.l1")
        T.annotate_layout({w_l1: make_ascend_major_k_layout(w_l1)})
        wq_w = T.view(W_qkv, shape=(504, 128, 512), dtype="uint8")
        kw = T.alloc_var("int32", init=T.int32(0))
        while kw < warm_chunks_rt:
            if bx + kw * 32 < 504: T.copy(wq_w[bx + kw * 32, :, :], w_l1[kw & 1, :, :], l2_cache_ctrl="normal_lv")
            kw = kw + 1
        wfa_w, wga_w = T.view(W_fa, (14, 128, 512), "uint8"), T.view(W_ga, (14, 128, 512), "uint8")
        if bx < 14: T.copy(wfa_w[bx, :, :], w_l1[0, :, :], l2_cache_ctrl="normal_lv")
        elif bx < 28: T.copy(wga_w[bx - 14, :, :], w_l1[0, :, :], l2_cache_ctrl="normal_lv")
        wfb_w, wgb_w = T.view(W_fb, (6, 128, 512), "uint8"), T.view(W_gb, (6, 128, 512), "uint8")
        if bx < 6: T.copy(wfb_w[bx, :, :], w_l1[1, :, :], l2_cache_ctrl="normal_lv")
        elif bx < 12: T.copy(wgb_w[bx - 6, :, :], w_l1[1, :, :], l2_cache_ctrl="normal_lv")
        T.ascend_pipe_barrier("PIPE_MTE2")
@T.macro
def cube_m10_qkv_aux(
    X, SX, W_qkv, SW_qkv, W_fa, SW_fa, W_ga, SW_ga, W_beta, SW_beta, W_fb, W_gb,
    WsQKV, WsBeta, WsFa, WsGa, WsDecay, WsGate, banks, sf, a0, b0, sa0, sb0, acc,
    bx, row0, *, m_half: int = M10_M, weight_nd: bool = True, w_l2: str = "normal_lv", out_l2: str = "normal_lv",
    wait_k8_fid: int = -1, do_wait_k8=1, reload_sw: bool = True, preloaded_qkv0: bool = False,
    ga_nd: Optional[bool] = None, fb_nd: Optional[bool] = None, gb_nd: Optional[bool] = None, wide: bool = False, onepiece: bool = False,
):
    # Gate the 8-token projection after 12 K tiles. The 6-token path retains its original split.
    ag_k = 12 if onepiece else 8
    ag_sf = ag_k * 4
    ga_is_nd = weight_nd if ga_nd is None else ga_nd
    fb_is_nd = weight_nd if fb_nd is None else fb_nd
    gb_is_nd = weight_nd if gb_nd is None else gb_nd
    j_rows = 2 * m_half + 160
    dual_w = T.make_tensor_from_addr(T.access_ptr(banks[0, 0, 0], "rw", extent=3 * j_rows * M10_KT), (3, j_rows, M10_KT), "float8_e4m3fn", storage_scope="shared.l1")
    dual_raw = T.view(dual_w, (3, 8, j_rows, 32), dtype="uint8")
    dual_ws = T.make_tensor_from_addr(T.access_ptr(banks[26, 0, 0], "rw", extent=160 * 128 * 2), (160, 128), "uint16", storage_scope="shared.l1")
    if onepiece and not wide:
        dual_xs = T.make_tensor_from_addr(T.access_ptr(banks[20,0,0], "rw", extent=2*m_half*256), (2*m_half,128), "uint16", storage_scope="shared.l1")
    else:
        dual_xs = T.make_tensor_from_addr(T.access_ptr(sf[0, 0], "rw", extent=2 * m_half * 64), (2 * m_half, 64), "uint16", storage_scope="shared.l1")
    lhs = T.make_tensor_from_addr(T.access_ptr(banks[15 if onepiece else 20, 0, 0], "rw", extent=3 * m_half * M10_KT), (3, m_half, M10_KT), "float8_e4m3fn", storage_scope="shared.l1")
    w = T.make_tensor_from_addr(T.access_ptr(banks[0, 0, 0], "rw", extent=3 * M10_WSN * M10_KT), (3, M10_WSN, M10_KT), "float8_e4m3fn", storage_scope="shared.l1")
    raw_w = T.view(w, (3, 8, M10_WSN, 32), dtype="uint8")
    ws = T.make_tensor_from_addr(T.access_ptr(banks[24 if onepiece else 15, 0, 0], "rw", extent=M10_WSN * 128 * 2), (M10_WSN, 128), "uint16", storage_scope="shared.l1")
    fa = T.make_tensor_from_addr(T.access_ptr(sf[0, 0], "rw", extent=m_half * 128), (m_half, 128), "bfloat16", storage_scope="shared.l1")
    w16 = T.make_tensor_from_addr(T.access_ptr(banks[15 if onepiece else 20, 0, 0], "rw", extent=3 * 32768), (3, 128, 128), "bfloat16", storage_scope="shared.l1")
    a16 = T.make_tensor_from_addr(T.access_ptr(a0[0, 0, 0], "rw", extent=m_half * 256), (m_half, 128), "bfloat16", storage_scope="shared.l0a")
    b16 = T.make_tensor_from_addr(T.access_ptr(b0[0, 0, 0], "rw", extent=2 * 32768), (2, 128, 128), "bfloat16", storage_scope="shared.l0b")
    qkv_acc = (
        T.make_tensor_from_addr(T.access_ptr(acc[0, 0], "rw", extent=2 * m_half * 160), (2 * m_half, 160), "float32", storage_scope="shared.l0c")
        if ((m_half <= 128) and not wide) else
        T.make_tensor_from_addr(T.access_ptr(acc[0, 0], "rw", extent=2 * m_half * 160), (2, m_half, 160), "float32", storage_scope="shared.l0c")
    )
    aux_acc0 = T.make_tensor_from_addr(T.access_ptr(acc[0, 0], "rw", extent=m_half * 208), (m_half, 208), "float32", storage_scope="shared.l0c")
    aux_acc1 = T.make_tensor_from_addr(T.access_ptr(acc[0, 0], "rw", extent=m_half * 192), (m_half, 192), "float32", storage_scope="shared.l0c")
    qk_acc = T.make_tensor_from_addr(T.access_ptr(acc[0, 0], "rw", extent=2 * m_half * 128), (2, m_half, 128), "float32", storage_scope="shared.l0c")
    if not wide:
        T.annotate_layout({dual_w: make_ascend_major_k_layout(dual_w), dual_raw: make_ascend_major_k_layout(dual_raw), dual_xs: make_ascend_sf_layout(dual_xs)})
        if not onepiece: T.annotate_layout({dual_ws: make_ascend_sf_layout(dual_ws)})
    T.annotate_layout({
        lhs: make_ascend_major_k_layout(lhs), w: make_ascend_major_k_layout(w), raw_w: make_ascend_major_k_layout(raw_w),
        ws: make_ascend_sf_layout(ws), fa: make_ascend_major_k_layout(fa), w16: make_ascend_major_k_layout(w16),
        qkv_acc: make_ascend_l0c_layout(qkv_acc),
        aux_acc0: make_ascend_l0c_layout(aux_acc0), aux_acc1: make_ascend_l0c_layout(aux_acc1), qk_acc: make_ascend_l0c_layout(qk_acc),
    })
    if wide and bx < 28:
        col = (bx >> 1) * 320
        row = row0 + (bx & 1) * m_half
        if reload_sw and (not preloaded_qkv0): T.copy(SW_qkv[col:col+320,:], ws[:, :112], l2_cache_ctrl=w_l2)
        if wait_k8_fid >= 0: T.copy(SX[row:row+m_half, 0:ag_sf], sf[:m_half, :ag_sf], l2_cache_ctrl="normal_fv")
        else: T.copy(SX[row:row+m_half, :], sf[:m_half, :112], l2_cache_ctrl="normal_fv")
        _m10_acq(3)
        for k in T.serial(30):
            if k < 28:
                if wait_k8_fid >= 0 and k == ag_k:
                    _aic_wait_aiv0(bx, wait_k8_fid, 1)
                    T.copy(SX[row:row+m_half,ag_sf:112], sf[:m_half,ag_sf:112], l2_cache_ctrl="normal_fv")
                T.ascend_wait_flag("MTE1_MTE2", k % 3)
                T.copy(X[row:row+m_half,k*256:k*256+256],lhs[k%3,:,:],l2_cache_ctrl="normal_fv")
                if (not preloaded_qkv0) or k >= 3: _m10_stream_w(W_qkv,col,320,k,weight_nd,w,raw_w,w_l2)
                T.ascend_set_flag("MTE2_MTE1", k % 3)
            if k >= 2:
                blk = k - 2
                T.ascend_wait_flag("MTE2_MTE1", blk % 3)
                for frag in T.serial(2):
                    ii = blk * 2 + frag
                    _wait_b2("M_MTE1",0,0)
                    T.copy(lhs[blk%3,:,frag*128:frag*128+128],a0[frag,:m_half,:])
                    T.copy(sf[:m_half,ii*2:ii*2+2],sa0[frag,:m_half,:])
                    for part in T.Unroll(2, explicit=True):
                        if part==1: _wait_b2("M_MTE1",0,1)
                        T.copy(w[blk%3,part*160:part*160+160,frag*128:frag*128+128],b0[part,:160,:])
                        T.copy(ws[part*160:part*160+160,ii*2:ii*2+2],sb0[part,:160,:])
                        _set_b2("MTE1_M",0,part); _wait_b2("MTE1_M",0,part)
                        T.gemm_blockscaled(a0[frag,:m_half,:],b0[part,:160,:],qkv_acc[part,:,:],sa0[frag,:m_half,:],sb0[part,:160,:],transpose_B=True,clear_accum=(ii==0),unit_flag_ctrl=T.Select(ii==55,3,2))
                        _set_b2("M_MTE1",0,part)
                        if blk==27 and frag==1 and part==0: T.copy(qkv_acc[0,:,:],WsQKV[row:row+m_half,col:col+160],unit_flag_ctrl=3,l2_cache_ctrl=out_l2)
                T.ascend_set_flag("MTE1_MTE2", blk % 3)
        _m10_drain(3)
        T.copy(qkv_acc[1,:,:], WsQKV[row:row+m_half,col+160:col+320],unit_flag_ctrl=3,l2_cache_ctrl=out_l2)
        _m10_ev("FIX_M")
    elif bx < 28:
        begin = bx * 160
        if reload_sw and (not preloaded_qkv0): T.copy(SW_qkv[begin : begin + 160, :], dual_ws[:, :112], l2_cache_ctrl=w_l2)
        if onepiece: T.copy(SX[row0:row0+2*m_half, :], dual_xs[:, :112], l2_cache_ctrl="normal_fv")
        _m10_acq(3)
        for k in T.serial(30):
            if k < 28:
                if wait_k8_fid >= 0 and k == ag_k:
                    if do_wait_k8 != 0: _aic_wait_aiv0(bx, wait_k8_fid, 1)
                T.ascend_wait_flag("MTE1_MTE2", k % 3)
                if (not onepiece) and k % 8 == 0:
                    if k == 24: T.copy(SX[row0 : row0 + 2 * m_half, 96:112], dual_xs[:, 32:48], l2_cache_ctrl="normal_fv")
                    else: T.copy(SX[row0 : row0 + 2 * m_half, k * 4 : k * 4 + 32], dual_xs[:, (k % 16) * 4 : (k % 16) * 4 + 32], l2_cache_ctrl="normal_fv")
                T.copy(X[row0 : row0 + 2 * m_half, k * M10_KT : (k + 1) * M10_KT], dual_w[k % 3, :2 * m_half, :], l2_cache_ctrl="normal_fv")
                if (not preloaded_qkv0) or k >= 2:
                    if weight_nd: T.copy(W_qkv[begin : begin + 160, k * M10_KT : (k + 1) * M10_KT], dual_w[k % 3, 2 * m_half : j_rows, :], l2_cache_ctrl=w_l2)
                    else: T.copy(W_qkv[k * 8 : (k + 1) * 8, begin : begin + 160, :], dual_raw[k % 3, :, 2 * m_half : j_rows, :], l2_cache_ctrl=w_l2)
                T.ascend_set_flag("MTE2_MTE1", k % 3)
            if k >= 2:
                blk = k - 2
                T.ascend_wait_flag("MTE2_MTE1", blk % 3)
                if (m_half <= 128) and not wide:
                    for frag in T.Unroll(2, explicit=True):
                        ii = blk * 2 + frag
                        sf_col = ii * 2 if onepiece else (ii * 2) % 64
                        T.ascend_wait_flag("M_MTE1", frag)
                        T.copy(dual_w[blk % 3, 2 * m_half :, frag * 128 : frag * 128 + 128], b0[frag, :160, :])
                        if onepiece:
                            # The final projection reuses the even or odd half of the original weight scales.
                            if bx % 2 == 0: T.copy(ws[0:160, ii*2:ii*2+2], sb0[frag,:160,:])
                            else: T.copy(ws[160:320, ii*2:ii*2+2], sb0[frag,:160,:])
                        else: T.copy(dual_ws[:, ii * 2 : ii * 2 + 2], sb0[frag, :160, :])
                        T.copy(dual_w[blk % 3, :2 * m_half, frag * 128 : frag * 128 + 128], a0[frag, :2 * m_half, :])
                        T.copy(dual_xs[:2 * m_half, sf_col : sf_col + 2], sa0[frag, :2 * m_half, :])
                        T.ascend_set_flag("MTE1_M", frag); T.ascend_wait_flag("MTE1_M", frag)
                        T.gemm_blockscaled(a0[frag, :2 * m_half, :], b0[frag, :160, :], qkv_acc, sa0[frag, :2 * m_half, :], sb0[frag, :160, :], transpose_B=True, clear_accum=(ii == 0), unit_flag_ctrl=T.Select(ii == 55, 3, 2))
                        T.ascend_set_flag("M_MTE1", frag)
                else:
                    for frag in T.serial(2):
                        ii = blk * 2 + frag
                        sf_col = ii * 2 if onepiece else (ii * 2) % 64
                        T.ascend_wait_flag("M_MTE1", 0)
                        T.copy(dual_w[blk % 3, 2 * m_half :, frag * 128 : frag * 128 + 128], b0[frag, :160, :])
                        T.copy(dual_ws[:, ii * 2 : ii * 2 + 2], sb0[frag, :160, :])
                        T.copy(dual_w[blk % 3, :m_half, frag * 128 : frag * 128 + 128], a0[0, :m_half, :])
                        T.copy(dual_xs[:m_half, sf_col : sf_col + 2], sa0[0, :m_half, :])
                        T.ascend_set_flag("MTE1_M", 0); T.ascend_wait_flag("MTE1_M", 0)
                        T.gemm_blockscaled(a0[0, :m_half, :], b0[frag, :160, :], qkv_acc[0, :, :], sa0[0, :m_half, :], sb0[frag, :160, :], transpose_B=True, clear_accum=(ii == 0), unit_flag_ctrl=T.Select(ii == 55, 3, 2))
                        T.ascend_set_flag("M_MTE1", 0)
                        if blk == 27 and frag == 1:
                            T.copy(qkv_acc[0, :, :], WsQKV[row0 : row0 + m_half, begin : begin + 160], unit_flag_ctrl=3, l2_cache_ctrl=out_l2)
                        T.ascend_wait_flag("M_MTE1", 1)
                        T.copy(dual_w[blk % 3, m_half : 2 * m_half, frag * 128 : frag * 128 + 128], a0[1, :m_half, :])
                        T.copy(dual_xs[m_half : 2 * m_half, sf_col : sf_col + 2], sa0[1, :m_half, :])
                        T.ascend_set_flag("MTE1_M", 1); T.ascend_wait_flag("MTE1_M", 1)
                        T.gemm_blockscaled(a0[1, :m_half, :], b0[frag, :160, :], qkv_acc[1, :, :], sa0[1, :m_half, :], sb0[frag, :160, :], transpose_B=True, clear_accum=(ii == 0), unit_flag_ctrl=T.Select(ii == 55, 3, 2))
                        T.ascend_set_flag("M_MTE1", 1)
                T.ascend_set_flag("MTE1_MTE2", blk % 3)
        _m10_drain(3)
        if (m_half <= 128) and not wide:
            T.copy(qkv_acc, WsQKV[row0 : row0 + 2 * m_half, begin : begin + 160], unit_flag_ctrl=3, l2_cache_ctrl=out_l2)
        else:
            T.copy(qkv_acc[1, :, :], WsQKV[row0 + m_half : row0 + 2 * m_half, begin : begin + 160], unit_flag_ctrl=3, l2_cache_ctrl=out_l2)
        _m10_ev("FIX_M")
    else:
        off = row0 + (bx & 1) * m_half
        if wait_k8_fid >= 0:
            if do_wait_k8 != 0: T.copy(SX[off : off + m_half, 0:ag_sf], sf[:m_half, :ag_sf], l2_cache_ctrl="normal_fv")
            else: T.copy(SX[off : off + m_half, :], sf[:m_half, :112], l2_cache_ctrl="normal_fv")
        else: T.copy(SX[off : off + m_half, :], sf[:m_half, :112], l2_cache_ctrl="normal_fv")
        if bx < 30:
            if weight_nd and reload_sw:
                for bk in T.Unroll(3, explicit=True): T.clear(w[bk, 12:16, :])
                T.ascend_pipe_barrier("PIPE_MTE2")
            if reload_sw and (not preloaded_qkv0):
                T.copy(SW_beta[0:12, :], ws[:12, :112], l2_cache_ctrl=w_l2)
                T.copy(SW_fa[:, :], ws[16:144, :112], l2_cache_ctrl=w_l2)
                T.copy(SW_qkv[4480:4544, :], ws[144:208, :112], l2_cache_ctrl=w_l2)
            _m10_acq(3)
            for k in T.serial(30):
                if k < 28:
                    if wait_k8_fid >= 0 and k == ag_k:
                        if do_wait_k8 != 0:
                            _aic_wait_aiv0(bx, wait_k8_fid, 1)
                            T.copy(SX[off : off + m_half, ag_sf:112], sf[:m_half, ag_sf:112], l2_cache_ctrl="normal_fv")
                    T.ascend_wait_flag("MTE1_MTE2", k % 3)
                    T.copy(X[off : off + m_half, k * M10_KT : (k + 1) * M10_KT], lhs[k % 3, :, :], l2_cache_ctrl="normal_fv")
                    _m10_stream_w(W_beta, 0, 12 if weight_nd else 16, k, weight_nd, w, raw_w, w_l2, 0)
                    _m10_stream_w(W_fa, 0, 128, k, weight_nd, w, raw_w, w_l2, 16)
                    _m10_stream_w(W_qkv, 4480, 64, k, weight_nd, w, raw_w, w_l2, 144)
                    T.ascend_set_flag("MTE2_MTE1", k % 3)
                if k >= 2:
                    tid = k - 2
                    T.ascend_wait_flag("MTE2_MTE1", tid % 3)
                    for frag in T.serial(2):
                        ii = tid * 2 + frag
                        _m10_consume(ii, lhs[tid % 3, :, frag * 128 : (frag + 1) * 128], w[tid % 3, :208, frag * 128 : (frag + 1) * 128], sf[:m_half, ii * 2 : ii * 2 + 2], ws[:208, ii * 2 : ii * 2 + 2], a0[ii % 2, :m_half, :], b0[ii % 2, :208, :], sa0[ii % 2, :m_half, :], sb0[ii % 2, :208, :], aux_acc0)
                    T.ascend_set_flag("MTE1_MTE2", tid % 3)
            _m10_drain(3); _m10_ev("M_FIX")
            T.copy(aux_acc0[:, :16], WsBeta[off : off + m_half, :16], l2_cache_ctrl=out_l2)
            fa_c = T.make_tensor_from_addr(T.access_ptr(aux_acc0[0, 16], "r", extent=m_half * 128), (m_half, 128), "float32", storage_scope="shared.l0c")
            out_t0 = T.make_tensor_from_addr(T.access_ptr(aux_acc0[0, 144], "r", extent=m_half * 64), (m_half, 64), "float32", storage_scope="shared.l0c")
            T.annotate_layout({fa_c: make_ascend_l0c_layout(fa_c), out_t0: make_ascend_l0c_layout(out_t0)})
            T.copy(fa_c, WsFa[off : off + m_half, :], l2_cache_ctrl="normal_lv")
            T.copy(out_t0, WsQKV[off : off + m_half, 4480:4544], l2_cache_ctrl=out_l2)
            _m10_ev("FIX_MTE2"); T.copy(WsFa[off : off + m_half, :], fa, l2_cache_ctrl="notalloc_clean"); _m10_ev("MTE2_MTE1")
        else:
            if reload_sw and (not preloaded_qkv0):
                T.copy(SW_ga[:, :], ws[:128, :112], l2_cache_ctrl=w_l2)
                T.copy(SW_qkv[4544:4608, :], ws[128:192, :112], l2_cache_ctrl=w_l2)
            _m10_acq(3)
            for k in T.serial(30):
                if k < 28:
                    if wait_k8_fid >= 0 and k == ag_k:
                        if do_wait_k8 != 0:
                            _aic_wait_aiv0(bx, wait_k8_fid, 1)
                            T.copy(SX[off : off + m_half, ag_sf:112], sf[:m_half, ag_sf:112], l2_cache_ctrl="normal_fv")
                    T.ascend_wait_flag("MTE1_MTE2", k % 3)
                    T.copy(X[off : off + m_half, k * M10_KT : (k + 1) * M10_KT], lhs[k % 3, :, :], l2_cache_ctrl="normal_fv")
                    _m10_stream_w(W_ga, 0, 128, k, ga_is_nd, w, raw_w, w_l2, 0)
                    _m10_stream_w(W_qkv, 4544, 64, k, weight_nd, w, raw_w, w_l2, 128)
                    T.ascend_set_flag("MTE2_MTE1", k % 3)
                if k >= 2:
                    tid = k - 2
                    T.ascend_wait_flag("MTE2_MTE1", tid % 3)
                    for frag in T.serial(2):
                        ii = tid * 2 + frag
                        _m10_consume(ii, lhs[tid % 3, :, frag * 128 : (frag + 1) * 128], w[tid % 3, :192, frag * 128 : (frag + 1) * 128], sf[:m_half, ii * 2 : ii * 2 + 2], ws[:192, ii * 2 : ii * 2 + 2], a0[ii % 2, :m_half, :], b0[ii % 2, :192, :], sa0[ii % 2, :m_half, :], sb0[ii % 2, :192, :], aux_acc1)
                    T.ascend_set_flag("MTE1_MTE2", tid % 3)
            _m10_drain(3); _m10_ev("M_FIX")
            out_t1 = T.make_tensor_from_addr(T.access_ptr(aux_acc1[0, 128], "r", extent=m_half * 64), (m_half, 64), "float32", storage_scope="shared.l0c")
            T.annotate_layout({out_t1: make_ascend_l0c_layout(out_t1)})
            T.copy(aux_acc1[:, :128], WsGa[off : off + m_half, :], l2_cache_ctrl="normal_lv")
            T.copy(out_t1, WsQKV[off : off + m_half, 4544:4608], l2_cache_ctrl=out_l2)
            _m10_ev("FIX_MTE2"); T.copy(WsGa[off : off + m_half, :], fa, l2_cache_ctrl="notalloc_clean"); _m10_ev("MTE2_MTE1")
        T.copy(fa, a16); _m10_ev("FIX_M")
        T.ascend_set_flag("M_MTE1", 0); T.ascend_set_flag("M_MTE1", 1)
        for sl in T.Unroll(3, explicit=True): T.ascend_set_flag("MTE1_MTE2", sl)
        for j in T.serial(14):
            if j < 12:
                T.ascend_wait_flag("MTE1_MTE2", j % 3)
                if bx < 30:
                    if not fb_is_nd: T.copy(W_fb[:, j * 128 : (j + 1) * 128, :], T.view(w16, (3, 8, 128, 16))[j % 3, :, :, :], l2_cache_ctrl=w_l2)
                    else: T.copy(W_fb[j * 128 : (j + 1) * 128, :], w16[j % 3, :, :], l2_cache_ctrl=w_l2)
                else:
                    if not gb_is_nd: T.copy(W_gb[:, j * 128 : (j + 1) * 128, :], T.view(w16, (3, 8, 128, 16))[j % 3, :, :, :], l2_cache_ctrl=w_l2)
                    else: T.copy(W_gb[j * 128 : (j + 1) * 128, :], w16[j % 3, :, :], l2_cache_ctrl=w_l2)
                T.ascend_set_flag("MTE2_MTE1", j % 3)
            if j >= 2:
                h_i = j - 2; pos = h_i % 2
                T.ascend_wait_flag("MTE2_MTE1", h_i % 3)
                _wait_b2("M_MTE1", 0, pos)
                T.copy(w16[h_i % 3, :, :], b16[pos, :, :])
                T.ascend_set_flag("MTE1_MTE2", h_i % 3)
                _set_b2("MTE1_M", 0, pos); _wait_b2("MTE1_M", 0, pos)
                T.gemm(a16, b16[pos, :, :], qk_acc[pos, :, :], transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                _set_b2("M_MTE1", 0, pos)
                col = h_i * HEAD_DIM
                if bx < 30: T.copy(qk_acc[pos, :, :], WsDecay[off : off + m_half, col : col + HEAD_DIM], unit_flag_ctrl=3, l2_cache_ctrl=out_l2)
                else: T.copy(qk_acc[pos, :, :], WsGate[off : off + m_half, col : col + HEAD_DIM], unit_flag_ctrl=3, l2_cache_ctrl=out_l2)
        T.ascend_wait_flag("M_MTE1", 0); T.ascend_wait_flag("M_MTE1", 1)
        for sl in T.Unroll(3, explicit=True): T.ascend_wait_flag("MTE1_MTE2", sl)
        _m10_ev("FIX_M")
@T.macro
def cube_m10_cubeh0_3head(
    RecState4d, WsKQ_3h, WsUW_3h, SsmSlots, banks, a0, b0, acc, bx, req_base, b_local: int, pad_slot_id: int, pool_s,
    *, n_reqs: int = 8, sf=None, W_o=None, SW_o=None, weight_nd: bool = True, wo_l2: str = "notalloc_clean",
    wait_start_fid: int = -1, wait_rec_fid: int = -1, preserve_wo: bool = False,
    q_reqs: int = 0, wait_q_base: int = -1, wake_q_base: int = -1, WsKQ_lo_3h=None,
):
    preload_wo = (W_o is not None and SW_o is not None and sf is not None)
    use_2slot = preload_wo or preserve_wo
    depth = 2 if use_2slot else 4
    packed_h = T.make_tensor_from_addr(T.access_ptr(banks[15 if use_2slot else 0, 0, 0], "rw", extent=depth * 384 * 128 * 2), (depth, 384, 128), RecState4d.dtype, storage_scope="shared.l1")
    kq_l1 = (
        T.make_tensor_from_addr(T.access_ptr(sf[0, 0], "rw", extent=depth * 48 * 128 * 2), (depth, 48, 128), RecState4d.dtype, storage_scope="shared.l1")
        if use_2slot else
        T.make_tensor_from_addr(T.access_ptr(banks[24, 0, 0], "rw", extent=depth * 48 * 128 * 2), (depth, 48, 128), RecState4d.dtype, storage_scope="shared.l1")
    )
    h_a = T.make_tensor_from_addr(T.access_ptr(a0[0, 0, 0], "rw", extent=2 * 4096), (2, 16, 128), RecState4d.dtype, storage_scope="shared.l0a")
    h_b = T.make_tensor_from_addr(T.access_ptr(b0[0, 0, 0], "rw", extent=2 * 32768), (2, 128, 128), RecState4d.dtype, storage_scope="shared.l0b")
    h0_acc = T.make_tensor_from_addr(T.access_ptr(acc[0, 0], "rw", extent=24 * 16 * 128), (24, 16, 128), "float32", storage_scope="shared.l0c")
    triples = T.view(h0_acc, (8, 16, 384))
    T.annotate_layout({
        packed_h: make_ascend_major_k_layout(packed_h), kq_l1: make_ascend_major_k_layout(kq_l1),
        h0_acc: make_ascend_l0c_layout(h0_acc), triples: make_ascend_l0c_layout(triples),
    })
    h_b_id = bx // 8
    r_stride = 2 if (n_reqs == 2 or q_reqs == 2) else 4
    r_blk = r_stride * 8
    if preload_wo:
        wo_pre = T.make_tensor_from_addr(T.access_ptr(banks[0, 0, 0], "rw", extent=O_BN * 1024), (O_BN, 1024), "float8_e4m3fn", storage_scope="shared.l1")
        wo_pre_nz = T.view(wo_pre, (32, O_BN, 32), dtype="uint8")
        swo_pre = T.make_tensor_from_addr(T.access_ptr(banks[28, 0, 0], "rw", extent=O_BN * 32 * 2), (O_BN, 32), "uint16", storage_scope="shared.l1")
        T.annotate_layout({wo_pre: make_ascend_major_k_layout(wo_pre), wo_pre_nz: make_ascend_major_k_layout(wo_pre_nz), swo_pre: make_ascend_sf_layout(swo_pre)})
        T.copy(SW_o[bx * O_BN : (bx + 1) * O_BN, :], swo_pre[:, :24], l2_cache_ctrl=wo_l2)
        if wait_start_fid >= 0:
            for ki in T.Unroll(4, explicit=True):
                if weight_nd: T.copy(W_o[bx * O_BN : (bx + 1) * O_BN, ki * 256 : (ki + 1) * 256], wo_pre[:, ki * 256 : (ki + 1) * 256], l2_cache_ctrl=wo_l2)
                else: T.copy(W_o[ki * 8 : (ki + 1) * 8, bx * O_BN : (bx + 1) * O_BN, :], wo_pre_nz[ki * 8 : (ki + 1) * 8, :, :], l2_cache_ctrl=wo_l2)
    if wait_rec_fid >= 0:
        _aic_wait_aiv0(bx, wait_rec_fid, 1)
        for ps in T.Unroll(2, explicit=True):
            req_p = req_base + (ps // r_stride) * r_blk + (bx % 8) * r_stride + (ps % r_stride)
            ob_p = (((req_p % r_blk) // r_stride) * b_local + (req_p // r_blk) * r_stride + (req_p % r_stride)) if b_local > 0 else req_p
            sl_p = T.Cast("int64", SsmSlots[ob_p])
            if sl_p >= T.int64(0) and sl_p > T.Cast("int64", pad_slot_id) and sl_p < T.Cast("int64", pool_s):
                T.copy(RecState4d[sl_p, h_b_id, :, :], packed_h[ps, :, :], l2_cache_ctrl="notalloc_clean")
    if wait_start_fid >= 0:
        _m10_wait_pair("PIPE_MTE2", wait_start_fid)
    ahead = 1 if use_2slot else (3 if n_reqs >= 4 else n_reqs)
    for sl in T.Unroll(depth, explicit=True): T.ascend_set_flag("MTE1_MTE2", sl)
    T.ascend_set_flag("M_MTE1", 0); T.ascend_set_flag("M_MTE1", 1)
    if n_reqs > 8:
        T.ascend_set_flag("FIX_M", 0); T.ascend_set_flag("FIX_M", 1)
    for step in T.serial(n_reqs + ahead):
        if step < n_reqs:
            if q_reqs > 0 and wait_q_base >= 0 and (step % q_reqs == 0) and (step > 0 or wait_start_fid < 0):
                _m10_wait_pair("PIPE_MTE2", wait_q_base + ((step // q_reqs) & 3))
            req = req_base + (step // r_stride) * r_blk + (bx % 8) * r_stride + (step % r_stride)
            ob = (((req % r_blk) // r_stride) * b_local + (req // r_blk) * r_stride + (req % r_stride)) if b_local > 0 else req
            sl_id = T.Cast("int64", SsmSlots[ob])
            if sl_id >= T.int64(0) and sl_id > T.Cast("int64", pad_slot_id) and sl_id < T.Cast("int64", pool_s):
                T.ascend_wait_flag("MTE1_MTE2", step % depth)
                if wait_rec_fid < 0 or step >= 2:
                    T.copy(RecState4d[sl_id, h_b_id, :, :], packed_h[step % depth, :, :], l2_cache_ctrl="notalloc_clean")
                T.copy(WsKQ_3h[req, h_b_id, :, :], kq_l1[step % depth, :, :], l2_cache_ctrl="notalloc_clean")
                T.ascend_set_flag("MTE2_MTE1", step % depth)
            if preload_wo and wait_start_fid < 0 and step < 4:
                if weight_nd: T.copy(W_o[bx * O_BN : (bx + 1) * O_BN, step * 256 : (step + 1) * 256], wo_pre[:, step * 256 : (step + 1) * 256], l2_cache_ctrl=wo_l2)
                else: T.copy(W_o[step * 8 : (step + 1) * 8, bx * O_BN : (bx + 1) * O_BN, :], wo_pre_nz[step * 8 : (step + 1) * 8, :, :], l2_cache_ctrl=wo_l2)
        if step >= ahead:
            loc = step - ahead
            if n_reqs > 8 and (loc & 3) == 0:
                _wait_b2("FIX_M", 0, (loc >> 2) & 1)
            r = req_base + (loc // r_stride) * r_blk + (bx % 8) * r_stride + (loc % r_stride)
            ob_r = (((r % r_blk) // r_stride) * b_local + (r // r_blk) * r_stride + (r % r_stride)) if b_local > 0 else r
            src = T.Cast("int64", SsmSlots[ob_r])
            if src >= T.int64(0) and src > T.Cast("int64", pad_slot_id) and src < T.Cast("int64", pool_s):
                T.ascend_wait_flag("MTE2_MTE1", loc % depth)
                loc_c = loc & 7
                for side in T.serial(3):
                    bank = (loc + side) % 2
                    _wait_b2("M_MTE1", 0, bank)
                    T.copy(packed_h[loc % depth, side * 128 : side * 128 + 128, :], h_b[bank, :, :])
                    T.copy(kq_l1[loc % depth, side * 16 : side * 16 + 16, :], h_a[bank, :, :])
                    _set_b2("MTE1_M", 0, bank); _wait_b2("MTE1_M", 0, bank)
                    T.gemm(h_a[bank, :, :], h_b[bank, :, :], h0_acc[loc_c * 3 + side, :, :], transpose_B=True, clear_accum=True)
                    _set_b2("M_MTE1", 0, bank)
                if WsKQ_lo_3h is not None:
                    T.ascend_set_flag("MTE1_MTE2", 4); T.ascend_wait_flag("MTE1_MTE2", 4)
                    T.copy(WsKQ_lo_3h[r, h_b_id, :, :], kq_l1[loc % depth, :, :], l2_cache_ctrl="notalloc_clean")
                    T.ascend_set_flag("MTE2_MTE1", 4); T.ascend_wait_flag("MTE2_MTE1", 4)
                    for side in T.serial(3):
                        bank = (loc + side) % 2
                        _wait_b2("M_MTE1", 0, bank)
                        T.copy(packed_h[loc % depth, side * 128 : side * 128 + 128, :], h_b[bank, :, :])
                        T.copy(kq_l1[loc % depth, side * 16 : side * 16 + 16, :], h_a[bank, :, :])
                        _set_b2("MTE1_M", 0, bank); _wait_b2("MTE1_M", 0, bank)
                        T.gemm(h_a[bank, :, :], h_b[bank, :, :], h0_acc[loc_c * 3 + side, :, :], transpose_B=True, clear_accum=False)
                        _set_b2("M_MTE1", 0, bank)
                T.ascend_set_flag("MTE1_MTE2", loc % depth)
                _m10_ev("M_FIX")
                T.copy(triples[loc_c, :, :], WsUW_3h[r, h_b_id, :, :], l2_cache_ctrl="normal_lv")
            if n_reqs > 8 and (loc & 3) == 3:
                _set_b2("FIX_M", 0, (loc >> 2) & 1)
            if q_reqs > 0 and wake_q_base >= 0 and (loc % q_reqs == q_reqs - 1):
                q_done = loc // q_reqs
                T.ascend_pipe_barrier("PIPE_FIX")
                if (q_done & 1) == 0:
                    T.ascend_sync_inter_arrive("PIPE_FIX", 4); T.ascend_sync_inter_wait("PIPE_FIX", 4)
                else:
                    T.ascend_sync_inter_arrive("PIPE_FIX", 5); T.ascend_sync_inter_wait("PIPE_FIX", 5)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", wake_q_base + (q_done & 3))
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", wake_q_base + (q_done & 3) + 16)
    for sl in T.Unroll(depth, explicit=True): T.ascend_wait_flag("MTE1_MTE2", sl)
    T.ascend_wait_flag("M_MTE1", 0); T.ascend_wait_flag("M_MTE1", 1)
    if n_reqs > 8:
        T.ascend_wait_flag("FIX_M", 0); T.ascend_wait_flag("FIX_M", 1)
    if preload_wo: _m10_ev("MTE2_MTE1")
    _m10_ev("FIX_M")
@T.macro
def cube_m10_oproj_quarter(
    WsYgFP8, WsYgSc, W_o, SW_o, Out3d, s_slot, banks, sf, a0, b0, sa0, sb0, acc, bx,
    *, groups: int = 4, m_q: int = M10_M, wake_every: int = 2, weight_nd: bool = True,
    w_l2: str = "notalloc_clean", out_l2: str = "normal_lv",
    wait_q_base: int = 8, wake_q_base: int = 8, early_q0_fid: int = 12, wake_bx_lim: int = 4,
    preloaded_wo: int = 0, q_offset: int = 0,
):
    o_lhs = T.make_tensor_from_addr(T.access_ptr(banks[21, 0, 0], "rw", extent=2 * m_q * M10_KT), (2, m_q, M10_KT), "float8_e4m3fn", storage_scope="shared.l1")
    o_weight = T.make_tensor_from_addr(T.access_ptr(banks[0, 0, 0], "rw", extent=O_BN * P_DIM), (O_BN, P_DIM), "float8_e4m3fn", storage_scope="shared.l1")
    o_weight_nz = T.view(o_weight, (48, O_BN, 32), dtype="uint8")
    o_scales = T.make_tensor_from_addr(T.access_ptr(banks[28, 0, 0], "rw", extent=O_BN * 32 * 2), (O_BN, 32), "uint16", storage_scope="shared.l1")
    o_acc = T.make_tensor_from_addr(T.access_ptr(acc[0, 0], "rw", extent=m_q * O_BN), (m_q, O_BN), "float32", storage_scope="shared.l0c")
    T.annotate_layout({
        o_lhs: make_ascend_major_k_layout(o_lhs), o_weight: make_ascend_major_k_layout(o_weight),
        o_weight_nz: make_ascend_major_k_layout(o_weight_nz), o_scales: make_ascend_sf_layout(o_scales),
        o_acc: make_ascend_l0c_layout(o_acc),
    })
    if preloaded_wo == 0:
        T.copy(SW_o[bx * O_BN : (bx + 1) * O_BN, :], o_scales[:, :24], l2_cache_ctrl=w_l2)
        for kc in T.Unroll(3, explicit=True):
            if weight_nd:
                T.copy(W_o[bx * O_BN : (bx + 1) * O_BN, kc * 512 : kc * 512 + 256], o_weight[:, kc * 512 : kc * 512 + 256], l2_cache_ctrl=w_l2)
                T.copy(W_o[bx * O_BN : (bx + 1) * O_BN, kc * 512 + 256 : (kc + 1) * 512], o_weight[:, kc * 512 + 256 : (kc + 1) * 512], l2_cache_ctrl=w_l2)
            else:
                T.copy(W_o[kc * 16 : kc * 16 + 8, bx * O_BN : (bx + 1) * O_BN, :], o_weight_nz[kc * 16 : kc * 16 + 8, :, :], l2_cache_ctrl=w_l2)
                T.copy(W_o[kc * 16 + 8 : (kc + 1) * 16, bx * O_BN : (bx + 1) * O_BN, :], o_weight_nz[kc * 16 + 8 : (kc + 1) * 16, :, :], l2_cache_ctrl=w_l2)
            T.ascend_set_flag("MTE2_MTE1", 3 + kc)
    else:
        if weight_nd:
            T.copy(W_o[bx * O_BN : (bx + 1) * O_BN, 1024:1280], o_weight[:, 1024:1280], l2_cache_ctrl=w_l2)
            T.copy(W_o[bx * O_BN : (bx + 1) * O_BN, 1280:1536], o_weight[:, 1280:1536], l2_cache_ctrl=w_l2)
        else:
            T.copy(W_o[32:40, bx * O_BN : (bx + 1) * O_BN, :], o_weight_nz[32:40, :, :], l2_cache_ctrl=w_l2)
            T.copy(W_o[40:48, bx * O_BN : (bx + 1) * O_BN, :], o_weight_nz[40:48, :, :], l2_cache_ctrl=w_l2)
        T.ascend_set_flag("MTE2_MTE1", 5)
    _m10_acq(2)
    n_pub = groups // wake_every
    for h_o in T.serial(n_pub):
        if wait_q_base >= 0: _m10_wait_pair("PIPE_MTE2", wait_q_base + (h_o & 3))
        for j in T.serial(wake_every * 6 + 1):
            if j < wake_every * 6:
                ob, jk = q_offset + h_o * wake_every + j // 6, j % 6
                T.ascend_wait_flag("MTE1_MTE2", j % 2)
                T.copy(WsYgFP8[ob * m_q : (ob + 1) * m_q, jk * 256 : (jk + 1) * 256], o_lhs[j % 2, :, :], l2_cache_ctrl="normal_fv")
                if jk == 0: T.copy(WsYgSc[ob * m_q : (ob + 1) * m_q, :], sf[:m_q, (ob % 2) * 32 : (ob % 2) * 32 + 24], l2_cache_ctrl="normal_fv")
                T.ascend_set_flag("MTE2_MTE1", j % 2)
            if j >= 1:
                tid = j - 1
                or_q, tk = q_offset + h_o * wake_every + tid // 6, tid % 6
                if h_o == 0:
                    if preloaded_wo == 0:
                        if tid == 0: T.ascend_wait_flag("MTE2_MTE1", 3)
                        elif tid == 2: T.ascend_wait_flag("MTE2_MTE1", 4)
                        elif tid == 4: T.ascend_wait_flag("MTE2_MTE1", 5)
                    elif tid == 4:
                        T.ascend_wait_flag("MTE2_MTE1", 5)
                T.ascend_wait_flag("MTE2_MTE1", tid % 2)
                for frag in T.serial(2):
                    ii = tk * 2 + frag
                    at = (or_q % 2) * 32 + ii * 2
                    _wait_b2("M_MTE1", 0, ii % 2)
                    T.copy(o_lhs[tid % 2, :, frag * 128 : (frag + 1) * 128], a0[ii % 2, :m_q, :])
                    T.copy(sf[:m_q, at : at + 2], sa0[ii % 2, :m_q, :])
                    T.copy(o_weight[:, ii * 128 : (ii + 1) * 128], b0[ii % 2, :O_BN, :])
                    T.copy(o_scales[:, ii * 2 : ii * 2 + 2], sb0[ii % 2, :O_BN, :])
                    _set_b2("MTE1_M", 0, ii % 2); _wait_b2("MTE1_M", 0, ii % 2)
                    T.gemm_blockscaled(a0[ii % 2, :m_q, :], b0[ii % 2, :O_BN, :], o_acc, sa0[ii % 2, :m_q, :], sb0[ii % 2, :O_BN, :], transpose_B=True, clear_accum=(ii == 0), unit_flag_ctrl=T.Select(ii == 11, 3, 2))
                    _set_b2("M_MTE1", 0, ii % 2)
                T.ascend_set_flag("MTE1_MTE2", tid % 2)
                if tk == 5:
                    T.copy(o_acc, Out3d[s_slot, or_q * m_q : (or_q + 1) * m_q, bx * O_BN : (bx + 1) * O_BN], unit_flag_ctrl=3, l2_cache_ctrl=out_l2)
                    if early_q0_fid >= 0 and h_o == 0 and tid == 5:
                        T.ascend_pipe_barrier("PIPE_FIX")
                        T.ascend_sync_inter_arrive("PIPE_FIX", 5); T.ascend_sync_inter_wait("PIPE_FIX", 5)
                        if bx < wake_bx_lim:
                            T.ascend_cross_core_set_flag(4, "PIPE_FIX", early_q0_fid); T.ascend_cross_core_set_flag(4, "PIPE_FIX", early_q0_fid + 16)
        if wake_q_base >= 0:
            T.ascend_pipe_barrier("PIPE_FIX")
            if (h_o & 1) == 0:
                T.ascend_sync_inter_arrive("PIPE_FIX", 6); T.ascend_sync_inter_wait("PIPE_FIX", 6)
            else:
                T.ascend_sync_inter_arrive("PIPE_FIX", 7); T.ascend_sync_inter_wait("PIPE_FIX", 7)
            if wake_bx_lim >= 32 or bx < wake_bx_lim:
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", wake_q_base + (h_o & 3)); T.ascend_cross_core_set_flag(4, "PIPE_FIX", wake_q_base + (h_o & 3) + 16)
    _m10_drain(2)
@T.macro
def _ch0_run_seq4(RecState4d, WsKQ_3h, WsUW_3h, packed_h, kq_l1, h_a, h_b, h0_acc, triples, seq_s, sl_id, l0c_grp: int, preloaded_h: bool, has_pc, mark: int = -1, next_ss=None, next_valid=None, use_slot0: bool = False, WsKQ_lo_3h=None):
    _wait_b2("FIX_M", 0, l0c_grp)
    for step in T.serial(5):
        if step < 4:
            ss = step % 2
            if step >= (1 if use_slot0 else (2 if preloaded_h else 0)):
                T.ascend_wait_flag("MTE1_MTE2", ss)
                if has_pc != 0: T.copy(RecState4d[sl_id, step, :, :], packed_h[ss, :, :], l2_cache_ctrl="normal_fv")
                else: T.copy(RecState4d[sl_id, step, :, :], packed_h[ss, :, :], l2_cache_ctrl="notalloc_clean")
            T.copy(WsKQ_3h[seq_s, step, :, :], kq_l1[ss, :, :], l2_cache_ctrl="notalloc_clean")
            T.ascend_set_flag("MTE2_MTE1", ss)
        elif next_ss is not None:
            if next_valid:
                T.ascend_wait_flag("MTE1_MTE2", 0)
                T.copy(RecState4d[next_ss, 0, :, :], packed_h[0, :, :], l2_cache_ctrl="notalloc_clean")
        if step >= 1:
            b = step - 1; bs = b % 2
            T.ascend_wait_flag("MTE2_MTE1", bs)
            slot = l0c_grp * 4 + b
            for side in T.Unroll(3, explicit=True):
                bk = (b + side) % 2
                _wait_b2("M_MTE1", 0, bk)
                T.copy(packed_h[bs, side * 128 : side * 128 + 128, :], h_b[bk, :, :])
                T.copy(kq_l1[bs, side * 16 : side * 16 + 16, :], h_a[bk, :, :])
                _set_b2("MTE1_M", 0, bk); _wait_b2("MTE1_M", 0, bk)
                T.gemm(h_a[bk, :, :], h_b[bk, :, :], h0_acc[slot * 3 + side, :, :], transpose_B=True, clear_accum=True)
                _set_b2("M_MTE1", 0, bk)
            if WsKQ_lo_3h is not None:
                T.ascend_set_flag("MTE1_MTE2", 4); T.ascend_wait_flag("MTE1_MTE2", 4)
                T.copy(WsKQ_lo_3h[seq_s, b, :, :], kq_l1[bs, :, :], l2_cache_ctrl="notalloc_clean")
                T.ascend_set_flag("MTE2_MTE1", 4); T.ascend_wait_flag("MTE2_MTE1", 4)
                for side in T.Unroll(3, explicit=True):
                    bk = (b + side) % 2
                    _wait_b2("M_MTE1", 0, bk)
                    T.copy(packed_h[bs, side * 128 : side * 128 + 128, :], h_b[bk, :, :])
                    T.copy(kq_l1[bs, side * 16 : side * 16 + 16, :], h_a[bk, :, :])
                    _set_b2("MTE1_M", 0, bk); _wait_b2("MTE1_M", 0, bk)
                    T.gemm(h_a[bk, :, :], h_b[bk, :, :], h0_acc[slot * 3 + side, :, :], transpose_B=True, clear_accum=False)
                    _set_b2("M_MTE1", 0, bk)
            T.ascend_set_flag("MTE1_MTE2", bs)
            _set_b2("M_FIX", 0, bs); _wait_b2("M_FIX", 0, bs)
            T.copy(triples[slot, :, :], WsUW_3h[seq_s, b, :, :], l2_cache_ctrl="normal_lv")
            if mark >= 0 and step == 2: T.ascend_cross_core_set_flag(4, "PIPE_FIX", mark)
    _set_b2("FIX_M", 0, l0c_grp)
@T.macro
def cube_m10_cubeh0_paired(RecState4d, WsKQ_3h, WsUW_3h, SsmSlots, banks, sf, a0, b0, acc, bx, b_local: int, pad_slot_id: int, pool_s, W_o, SW_o, has_pc, *, weight_nd: bool = True, wo_l2: str = "notalloc_clean", s8_map: bool = False, WsKQ_lo_3h=None):
    wo_pre = T.make_tensor_from_addr(T.access_ptr(banks[0, 0, 0], "rw", extent=O_BN * 1024), (O_BN, 1024), "float8_e4m3fn", storage_scope="shared.l1")
    wo_pre_nz = T.view(wo_pre, (32, O_BN, 32), dtype="uint8")
    swo_pre = T.make_tensor_from_addr(T.access_ptr(sf[0, 0], "rw", extent=O_BN * 32 * 2), (O_BN, 32), "uint16", storage_scope="shared.l1")
    packed_h = T.make_tensor_from_addr(T.access_ptr(banks[14, 0, 0], "rw", extent=2 * 384 * 128 * 2), (2, 384, 128), RecState4d.dtype, storage_scope="shared.l1")
    kq_l1 = T.make_tensor_from_addr(T.access_ptr(sf[64, 0], "rw", extent=2 * 48 * 128 * 2), (2, 48, 128), RecState4d.dtype, storage_scope="shared.l1")
    h_a = T.make_tensor_from_addr(T.access_ptr(a0[0, 0, 0], "rw", extent=2 * 4096), (2, 16, 128), RecState4d.dtype, storage_scope="shared.l0a")
    h_b = T.make_tensor_from_addr(T.access_ptr(b0[0, 0, 0], "rw", extent=2 * 32768), (2, 128, 128), RecState4d.dtype, storage_scope="shared.l0b")
    h0_acc = T.make_tensor_from_addr(T.access_ptr(acc[0, 0], "rw", extent=24 * 16 * 128), (24, 16, 128), "float32", storage_scope="shared.l0c")
    triples = T.view(h0_acc, (8, 16, 384))
    T.annotate_layout({wo_pre: make_ascend_major_k_layout(wo_pre), wo_pre_nz: make_ascend_major_k_layout(wo_pre_nz), swo_pre: make_ascend_sf_layout(swo_pre), packed_h: make_ascend_major_k_layout(packed_h), kq_l1: make_ascend_major_k_layout(kq_l1), h0_acc: make_ascend_l0c_layout(h0_acc), triples: make_ascend_l0c_layout(triples)})
    T.ascend_set_flag("MTE1_MTE2", 0); T.ascend_set_flag("MTE1_MTE2", 1)
    T.ascend_set_flag("M_MTE1", 0); T.ascend_set_flag("M_MTE1", 1)
    T.ascend_set_flag("FIX_M", 0); T.ascend_set_flag("FIX_M", 1)
    for h in (0, 1):
        s0, s1 = h * 64 + bx * 2, h * 64 + bx * 2 + 1
        ob0 = (((s0 % 16) // 2) * b_local + (s0 // 16) * 2 + (s0 % 2)) if s8_map else (((s0 % 32) // 4) * b_local + (s0 // 32) * 4 + (s0 % 4))
        ob1 = (((s1 % 16) // 2) * b_local + (s1 // 16) * 2 + (s1 % 2)) if s8_map else (((s1 % 32) // 4) * b_local + (s1 // 32) * 4 + (s1 % 4))
        sl0, sl1 = T.Cast("int64", SsmSlots[ob0]), T.Cast("int64", SsmSlots[ob1])
        v_sl0 = (sl0 >= T.int64(0)) and (sl0 > T.Cast("int64", pad_slot_id)) and (sl0 < T.Cast("int64", pool_s))
        v_sl1 = (sl1 >= T.int64(0)) and (sl1 > T.Cast("int64", pad_slot_id)) and (sl1 < T.Cast("int64", pool_s))
        if (h == 0) if s8_map else (h == 1):
            T.copy(SW_o[bx * O_BN : (bx + 1) * O_BN, :], swo_pre[:, :24], l2_cache_ctrl=wo_l2)
            for kc in T.Unroll(2, explicit=True):
                if weight_nd: T.copy(W_o[bx * O_BN : (bx + 1) * O_BN, kc * 512 : (kc + 1) * 512], wo_pre[:, kc * 512 : (kc + 1) * 512], l2_cache_ctrl=wo_l2)
                else: T.copy(W_o[kc * 16 : (kc + 1) * 16, bx * O_BN : (bx + 1) * O_BN, :], wo_pre_nz[kc * 16 : (kc + 1) * 16, :, :], l2_cache_ctrl=wo_l2)
            T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 14)
        if s8_map or (h == 1):
            if v_sl0:
                for b in T.Unroll(2, explicit=True):
                    T.ascend_wait_flag("MTE1_MTE2", b)
                    if has_pc != 0: T.copy(RecState4d[sl0, b, :, :], packed_h[b, :, :], l2_cache_ctrl="normal_fv")
                    else: T.copy(RecState4d[sl0, b, :, :], packed_h[b, :, :], l2_cache_ctrl="notalloc_clean")
        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 4 + h)
        if v_sl0: _ch0_run_seq4(RecState4d, WsKQ_3h, WsUW_3h, packed_h, kq_l1, h_a, h_b, h0_acc, triples, s0, sl0, 0, s8_map or (h == 1), has_pc, 10 + h, sl1, v_sl1, WsKQ_lo_3h=WsKQ_lo_3h)
        elif v_sl1:
            T.ascend_wait_flag("MTE1_MTE2", 0)
            T.copy(RecState4d[sl1, 0, :, :], packed_h[0, :, :], l2_cache_ctrl="notalloc_clean")
        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 4 + h)
        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 4 + h + 16)
        if v_sl1: _ch0_run_seq4(RecState4d, WsKQ_3h, WsUW_3h, packed_h, kq_l1, h_a, h_b, h0_acc, triples, s1, sl1, 1, False, has_pc, 26 + h, use_slot0=True, WsKQ_lo_3h=WsKQ_lo_3h)
        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 4 + h + 16)
    T.ascend_wait_flag("MTE1_MTE2", 0); T.ascend_wait_flag("MTE1_MTE2", 1)
    T.ascend_wait_flag("M_MTE1", 0); T.ascend_wait_flag("M_MTE1", 1)
    T.ascend_wait_flag("FIX_M", 0); T.ascend_wait_flag("FIX_M", 1)
    _m10_ev("MTE2_MTE1")
@T.macro
def cube_m10_oproj_6x128(WsYgFP8, WsYgSc, W_o, SW_o, Out3d, s_slot, banks, sf, a0, b0, sa0, sb0, acc, bx, *, weight_nd: bool = True, w_l2: str = "notalloc_clean", out_l2: str = "normal_lv", preloaded_wo: int = 0, tph: int = 3, rs_mode: int = 0):
    o_weight = T.make_tensor_from_addr(T.access_ptr(banks[0, 0, 0], "rw", extent=O_BN * P_DIM), (O_BN, P_DIM), "float8_e4m3fn", storage_scope="shared.l1")
    o_weight_nz = T.view(o_weight, (48, O_BN, 32), dtype="uint8")
    o_lhs = T.make_tensor_from_addr(T.access_ptr(banks[21, 0, 0], "rw", extent=2 * 128 * 512), (2, 128, 512), "float8_e4m3fn", storage_scope="shared.l1")
    o_scales = T.make_tensor_from_addr(T.access_ptr(sf[0, 0], "rw", extent=O_BN * 32 * 2), (O_BN, 32), "uint16", storage_scope="shared.l1")
    o_sa = T.make_tensor_from_addr(T.access_ptr(sf[64, 0], "rw", extent=2 * 128 * 32 * 2), (2, 128, 32), "uint16", storage_scope="shared.l1")
    o_acc = T.make_tensor_from_addr(T.access_ptr(acc[0, 0], "rw", extent=2 * 128 * O_BN), (2, 128, O_BN), "float32", storage_scope="shared.l0c")
    T.annotate_layout({o_lhs: make_ascend_major_k_layout(o_lhs), o_weight: make_ascend_major_k_layout(o_weight), o_weight_nz: make_ascend_major_k_layout(o_weight_nz), o_scales: make_ascend_sf_layout(o_scales), o_sa: make_ascend_sf_layout(o_sa), o_acc: make_ascend_l0c_layout(o_acc)})
    if preloaded_wo == 0:
        T.copy(SW_o[bx * O_BN : (bx + 1) * O_BN, :], o_scales[:, :24], l2_cache_ctrl=w_l2)
        for kc in T.Unroll(3, explicit=True):
            if weight_nd: T.copy(W_o[bx * O_BN : (bx + 1) * O_BN, kc * 512 : (kc + 1) * 512], o_weight[:, kc * 512 : (kc + 1) * 512], l2_cache_ctrl=w_l2)
            else: T.copy(W_o[kc * 16 : (kc + 1) * 16, bx * O_BN : (bx + 1) * O_BN, :], o_weight_nz[kc * 16 : (kc + 1) * 16, :, :], l2_cache_ctrl=w_l2)
            T.ascend_set_flag("MTE2_MTE1", 3 + kc)
    else:
        if weight_nd: T.copy(W_o[bx * O_BN : (bx + 1) * O_BN, 1024:1536], o_weight[:, 1024:1536], l2_cache_ctrl=w_l2)
        else: T.copy(W_o[32:48, bx * O_BN : (bx + 1) * O_BN, :], o_weight_nz[32:48, :, :], l2_cache_ctrl=w_l2)
        T.ascend_set_flag("MTE2_MTE1", 5)
    _m10_acq(2)
    T.ascend_set_flag("FIX_M", 0); T.ascend_set_flag("FIX_M", 1)
    for h_o in T.serial(2):
        _m10_wait_pair("PIPE_MTE2", 8 + h_o)
        for j in T.serial(tph * 3 + 1):
            if j < tph * 3:
                tb, jk = h_o * tph + j // 3, j % 3
                T.ascend_wait_flag("MTE1_MTE2", j & 1)
                T.copy(WsYgFP8[tb * 128 : (tb + 1) * 128, jk * 512 : (jk + 1) * 512], o_lhs[j & 1, :, :], l2_cache_ctrl="normal_fv")
                if jk == 0: T.copy(WsYgSc[tb * 128 : (tb + 1) * 128, :], o_sa[tb & 1, :, :24], l2_cache_ctrl="normal_fv")
                T.ascend_set_flag("MTE2_MTE1", j & 1)
            if j >= 1:
                tid = j - 1
                tr, tk = h_o * tph + tid // 3, tid % 3
                cs = tr & 1
                if h_o == 0:
                    if preloaded_wo == 0 and tid < 3: T.ascend_wait_flag("MTE2_MTE1", 3 + tid)
                    elif preloaded_wo != 0 and tid == 2: T.ascend_wait_flag("MTE2_MTE1", 5)
                T.ascend_wait_flag("MTE2_MTE1", tid & 1)
                if tk == 0: _wait_b2("FIX_M", 0, cs)
                for frag in T.Unroll(4, explicit=True):
                    ii = tk * 4 + frag
                    _wait_b2("M_MTE1", 0, ii & 1)
                    T.copy(o_lhs[tid & 1, :, frag * 128 : (frag + 1) * 128], a0[ii & 1, :128, :])
                    T.copy(o_sa[cs, :, ii * 2 : ii * 2 + 2], sa0[ii & 1, :128, :])
                    T.copy(o_weight[:, ii * 128 : (ii + 1) * 128], b0[ii & 1, :O_BN, :])
                    T.copy(o_scales[:, ii * 2 : ii * 2 + 2], sb0[ii & 1, :O_BN, :])
                    _set_b2("MTE1_M", 0, ii & 1); _wait_b2("MTE1_M", 0, ii & 1)
                    T.gemm_blockscaled(a0[ii & 1, :128, :], b0[ii & 1, :O_BN, :], o_acc[cs, :, :], sa0[ii & 1, :128, :], sb0[ii & 1, :O_BN, :], transpose_B=True, clear_accum=(ii == 0))
                    _set_b2("M_MTE1", 0, ii & 1)
                T.ascend_set_flag("MTE1_MTE2", tid & 1)
                if tk == 2:
                    _set_b2("M_FIX", 0, cs); _wait_b2("M_FIX", 0, cs)
                    T.copy(o_acc[cs, :, :], Out3d[s_slot, tr * 128 : (tr + 1) * 128, bx * O_BN : (bx + 1) * O_BN], l2_cache_ctrl=out_l2)
                    _set_b2("FIX_M", 0, cs)
                    if ((rs_mode == 2) and tr == 0) or ((rs_mode != 2) and tr == (1 if tph == 4 else 0)):
                        T.ascend_pipe_barrier("PIPE_FIX"); T.ascend_sync_inter_arrive("PIPE_FIX", 5); T.ascend_sync_inter_wait("PIPE_FIX", 5)
                        if bx < 4: T.ascend_cross_core_set_flag(4, "PIPE_FIX", 12); T.ascend_cross_core_set_flag(4, "PIPE_FIX", 28)
                    elif (rs_mode == 2) and tr == 2:
                        T.ascend_pipe_barrier("PIPE_FIX"); T.ascend_sync_inter_arrive("PIPE_FIX", 5); T.ascend_sync_inter_wait("PIPE_FIX", 5)
                        if bx < 4: T.ascend_cross_core_set_flag(4, "PIPE_FIX", 6); T.ascend_cross_core_set_flag(4, "PIPE_FIX", 22)
                    elif ((rs_mode == 2) and tr == 5) or ((rs_mode == 3) and tr == 3):
                        T.ascend_pipe_barrier("PIPE_FIX"); T.ascend_sync_inter_arrive("PIPE_FIX", 5); T.ascend_sync_inter_wait("PIPE_FIX", 5)
                        if bx < 4: T.ascend_cross_core_set_flag(4, "PIPE_FIX", 3); T.ascend_cross_core_set_flag(4, "PIPE_FIX", 19)
        if (rs_mode != 1) or (h_o == 1):
            T.ascend_pipe_barrier("PIPE_FIX")
            if h_o == 0: T.ascend_sync_inter_arrive("PIPE_FIX", 6); T.ascend_sync_inter_wait("PIPE_FIX", 6)
            else: T.ascend_sync_inter_arrive("PIPE_FIX", 7); T.ascend_sync_inter_wait("PIPE_FIX", 7)
            if bx < 4:
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 8 + h_o); T.ascend_cross_core_set_flag(4, "PIPE_FIX", 8 + h_o + 16)
    T.ascend_wait_flag("FIX_M", 0); T.ascend_wait_flag("FIX_M", 1)
    _m10_drain(2)
@T.macro
def _m10_fma(a, b, c, m32):
    acc = T.alloc_var("float32x64", init=c); S_SIMD.vmula(acc, a, b, m32); return acc
@T.macro
def _m10_unpk_2d(buf, r, c, m32):
    return T.reinterpret(S_SIMD.vshls(T.reinterpret(S_SIMD.vld(buf[r, c], "UNPK_B16"), "uint32x64"), 16, m32), "float32x64")
@T.macro
def _m10_unpk_3d(buf, i0, i1, i2, m32):
    return T.reinterpret(S_SIMD.vshls(T.reinterpret(S_SIMD.vld(buf[i0, i1, i2], "UNPK_B16"), "uint32x64"), 16, m32), "float32x64")
@T.macro
def _m10_unpk_4d(buf, i0, i1, i2, i3, m32):
    return T.reinterpret(S_SIMD.vshls(T.reinterpret(S_SIMD.vld(buf[i0, i1, i2, i3], "UNPK_B16"), "uint32x64"), 16, m32), "float32x64")
@T.macro
def vf_pre_deinterleave_convw_3h(src_bf16, dst_bf16, dst_row_off, full: bool = False):
    with T.SimdVF():
        m16 = S_SIMD.pset(16, "PAT_ALL")
        for i in range(36 if full else 9):
            off = i * 512
            dst = (i % 12) * 12 + (i // 12) * 4 if full else dst_row_off + (i % 3) * 12 + (i // 3) * 4
            v0 = T.reinterpret(S_SIMD.vld(src_bf16[off], "NORM"), "uint16x128")
            v1 = T.reinterpret(S_SIMD.vld(src_bf16[off + 128], "NORM"), "uint16x128")
            v2 = T.reinterpret(S_SIMD.vld(src_bf16[off + 256], "NORM"), "uint16x128")
            v3 = T.reinterpret(S_SIMD.vld(src_bf16[off + 384], "NORM"), "uint16x128")
            a, b = S_SIMD.vdintlv(v0, v1); c, d = S_SIMD.vdintlv(v2, v3)
            k0, k2 = S_SIMD.vdintlv(a, c); k1, k3 = S_SIMD.vdintlv(b, d)
            S_SIMD.vsts(dst_bf16[dst + 0, 0], T.reinterpret(k0, "bfloat16x128"), m16, "NORM_B16")
            S_SIMD.vsts(dst_bf16[dst + 1, 0], T.reinterpret(k1, "bfloat16x128"), m16, "NORM_B16")
            S_SIMD.vsts(dst_bf16[dst + 2, 0], T.reinterpret(k2, "bfloat16x128"), m16, "NORM_B16")
            S_SIMD.vsts(dst_bf16[dst + 3, 0], T.reinterpret(k3, "bfloat16x128"), m16, "NORM_B16")
@T.macro
def vf_stage_a_m10(sa_cs_3h, sa_qkv_3h, sa_dec_3h, sa_beta, filters, log_a, dt_bias, sa_acts, ub_rawv, sa_g, sa_b, sa_kq, sa_qknorm, local_coef, bsl, side, sl, head, rawv_idx, coef_row_base, lower_bound, persist_rawv: bool, S_tok: int = 6, sa_kq_lo=None, sa_inv=None):
    fbase, scol = head * 12, side * HEAD_DIM
    m_off, b_col = (8, 7) if S_tok == 8 else (6, 12)
    for p in range(2):
        with T.SimdVF():
            m32, m1 = S_SIMD.pset(32, "PAT_ALL"), S_SIMD.pset(32, "PAT_VL1")
            if S_tok != 8: one = S_SIMD.vdup(T.float32(1.0), "float32")
            w0_l, w1_l = _m10_unpk_2d(filters, fbase + p * 4 + 0, 0, m32), _m10_unpk_2d(filters, fbase + p * 4 + 1, 0, m32)
            w2_l, w3_l = _m10_unpk_2d(filters, fbase + p * 4 + 2, 0, m32), _m10_unpk_2d(filters, fbase + p * 4 + 3, 0, m32)
            w0_h, w1_h = _m10_unpk_2d(filters, fbase + p * 4 + 0, 64, m32), _m10_unpk_2d(filters, fbase + p * 4 + 1, 64, m32)
            w2_h, w3_h = _m10_unpk_2d(filters, fbase + p * 4 + 2, 64, m32), _m10_unpk_2d(filters, fbase + p * 4 + 3, 64, m32)
            xl, xh = S_SIMD.alloc_local(3, "float32"), S_SIMD.alloc_local(3, "float32")
            for i in T.Unroll(3, explicit=True):
                xl[i] = _m10_unpk_4d(sa_cs_3h, bsl, p, i, scol, m32)
                xh[i] = _m10_unpk_4d(sa_cs_3h, bsl, p, i, scol + 64, m32)
            nb = (1 - p) * S_tok
            for qb in (T.serial(4) if S_tok == 8 else range(1)):
                for qt in T.Unroll(2 if S_tok == 8 else S_tok, explicit=True):
                    t = qb * 2 + qt if S_tok == 8 else qt
                    nwl, nwh = _m10_unpk_4d(sa_qkv_3h, bsl, p, t, scol, m32), _m10_unpk_4d(sa_qkv_3h, bsl, p, t, scol + 64, m32)
                    if S_tok == 8:
                        fl = _m10_fma(nwl, w3_l, _m10_fma(xl[2], w2_l, _m10_fma(xl[1], w1_l, S_SIMD.vmul(xl[0], w0_l, m32), m32), m32), m32)
                        fh = _m10_fma(nwh, w3_h, _m10_fma(xh[2], w2_h, _m10_fma(xh[1], w1_h, S_SIMD.vmul(xh[0], w0_h, m32), m32), m32), m32)
                        sl_f = S_SIMD.vdiv(fl, S_SIMD.vadds(S_SIMD.vexp(S_SIMD.vneg(fl, m32), m32), T.float32(1.0), m32), m32, precision="ftz_true")
                        sh_f = S_SIMD.vdiv(fh, S_SIMD.vadds(S_SIMD.vexp(S_SIMD.vneg(fh, m32), m32), T.float32(1.0), m32), m32, precision="ftz_true")
                    else:
                        fl = S_SIMD.vadd(_m10_fma(xl[1], w1_l, S_SIMD.vmul(xl[0], w0_l, m32), m32), _m10_fma(nwl, w3_l, S_SIMD.vmul(xl[2], w2_l, m32), m32), m32)
                        fh = S_SIMD.vadd(_m10_fma(xh[1], w1_h, S_SIMD.vmul(xh[0], w0_h, m32), m32), _m10_fma(nwh, w3_h, S_SIMD.vmul(xh[2], w2_h, m32), m32), m32)
                        sl_f = S_SIMD.vdiv(fl, S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vneg(fl, m32), m32), m32), m32, precision="ftz_true")
                        sh_f = S_SIMD.vdiv(fh, S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vneg(fh, m32), m32), m32), m32, precision="ftz_true")
                    xl[0] = xl[1]; xl[1] = xl[2]; xl[2] = nwl; xh[0] = xh[1]; xh[1] = xh[2]; xh[2] = nwh
                    bfl, bfh = S_SIMD.vcvt(sl_f, "bfloat16", m32, round="ROUND_R"), S_SIMD.vcvt(sh_f, "bfloat16", m32, round="ROUND_R")
                    S_SIMD.vsts(sa_acts[sl, p, t, 0], bfl, m32, "PK_B32"); S_SIMD.vsts(sa_acts[sl, p, t, 64], bfh, m32, "PK_B32")
                    rl = T.reinterpret(S_SIMD.vshls(T.reinterpret(bfl, "uint32x64"), 16, m32), "float32x64")
                    rh = T.reinterpret(S_SIMD.vshls(T.reinterpret(bfh, "uint32x64"), 16, m32), "float32x64")
                    S_SIMD.vsts(sa_qknorm[nb + t], S_SIMD.vcadd(_m10_fma(rh, rh, S_SIMD.vmul(rl, rl, m32), m32), m32), m1, "ONEPT_B32")
    with T.SimdVF():
        m32 = S_SIMD.pset(32, "PAT_ALL")
        if S_tok != 8: one = S_SIMD.vdup(T.float32(1.0), "float32")
        for half in range(2):
            w0, w1 = _m10_unpk_2d(filters, fbase + 8, half * 64, m32), _m10_unpk_2d(filters, fbase + 9, half * 64, m32)
            w2, w3 = _m10_unpk_2d(filters, fbase + 10, half * 64, m32), _m10_unpk_2d(filters, fbase + 11, half * 64, m32)
            x = S_SIMD.alloc_local(3, "float32")
            for i in T.Unroll(3, explicit=True): x[i] = _m10_unpk_4d(sa_cs_3h, bsl, 2, i, scol + half * 64, m32)
            for t in range(S_tok):
                nw = _m10_unpk_4d(sa_qkv_3h, bsl, 2, t, scol + half * 64, m32)
                if S_tok == 8:
                    f = _m10_fma(nw, w3, _m10_fma(x[2], w2, _m10_fma(x[1], w1, S_SIMD.vmul(x[0], w0, m32), m32), m32), m32)
                    silu = S_SIMD.vdiv(f, S_SIMD.vadds(S_SIMD.vexp(S_SIMD.vneg(f, m32), m32), T.float32(1.0), m32), m32, precision="ftz_true")
                else:
                    f = S_SIMD.vadd(_m10_fma(x[1], w1, S_SIMD.vmul(x[0], w0, m32), m32), _m10_fma(nw, w3, S_SIMD.vmul(x[2], w2, m32), m32), m32)
                    silu = S_SIMD.vdiv(f, S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vneg(f, m32), m32), m32), m32, precision="ftz_true")
                x[0] = x[1]; x[1] = x[2]; x[2] = nw
                if persist_rawv: S_SIMD.vsts(ub_rawv[rawv_idx, t, half * 64], S_SIMD.vcvt(silu, "bfloat16", m32, round="ROUND_R"), m32, "PK_B32")
                else: S_SIMD.vsts(sa_acts[sl, 2, t, half * 64], S_SIMD.vcvt(silu, "bfloat16", m32, round="ROUND_R"), m32, "PK_B32")
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        m32, m16, m8, m16_32 = S_SIMD.pset(32, "PAT_ALL"), S_SIMD.pset(16, "PAT_ALL"), S_SIMD.pset(32, "PAT_VL8"), S_SIMD.pset(32, "PAT_VL16")
        one, lb = S_SIMD.vdup(T.float32(1.0), "float32"), S_SIMD.vdup(lower_bound, "float32")
        rate = S_SIMD.vneg(S_SIMD.vexp(S_SIMD.vld(log_a[head], "BRC_B32"), m32), m32)
        b_lo, b_hi = S_SIMD.vld(dt_bias[head, 0], "NORM"), S_SIMD.vld(dt_bias[head, 64], "NORM")
        if S_tok == 8:
            rb_lo, rb_hi = S_SIMD.vmul(rate, b_lo, m32), S_SIMD.vmul(rate, b_hi, m32)
            S_SIMD.vsts(sa_qknorm[0], S_SIMD.vdiv(one, S_SIMD.vsqrt(S_SIMD.vadds(S_SIMD.vld(sa_qknorm[0], "NORM"), T.float32(QK_L2NORM_EPS), m16_32), m16_32), m16_32, precision="ftz_true"), m16_32, "NORM_B32")
            row = S_SIMD.vshrs(T.reinterpret(S_SIMD.vci(0, "int16"), "uint16x128"), 1, m16)
            offs = S_SIMD.vadds(S_SIMD.vshls(S_SIMD.vand(row, S_SIMD.vdup(T.uint16(7), "uint16"), m16), 4, m16), T.Cast("uint16", head), m16)
            bx = S_SIMD.vcvt(S_SIMD.vgather2(sa_beta[0, 0], offs, m16), "float32", m32)
            S_SIMD.vsts(sa_b[sl, 0], S_SIMD.vdiv(one, S_SIMD.vadds(S_SIMD.vexp(S_SIMD.vneg(bx, m32), m32), T.float32(1.0), m32), m32, precision="ftz_true"), m8, "NORM_B32", extent=8)
            for t in range(S_tok):
                x0, x1 = _m10_unpk_3d(sa_dec_3h, bsl, t, scol, m32), _m10_unpk_3d(sa_dec_3h, bsl, t, scol + 64, m32)
                d0, d1 = S_SIMD.vadds(S_SIMD.vexp(_m10_fma(x0, rate, rb_lo, m32), m32), T.float32(1.0), m32), S_SIMD.vadds(S_SIMD.vexp(_m10_fma(x1, rate, rb_hi, m32), m32), T.float32(1.0), m32)
                S_SIMD.vsts(sa_g[sl, t, 0], S_SIMD.vdiv(lb, d0, m32, precision="ftz_true"), m32, "NORM_B32"); S_SIMD.vsts(sa_g[sl, t, 64], S_SIMD.vdiv(lb, d1, m32, precision="ftz_true"), m32, "NORM_B32")
        else:
            for t in range(S_tok):
                x0, x1 = _m10_unpk_3d(sa_dec_3h, bsl, t, scol, m32), _m10_unpk_3d(sa_dec_3h, bsl, t, scol + 64, m32)
                d0 = S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vmul(rate, S_SIMD.vadd(x0, b_lo, m32), m32), m32), m32)
                d1 = S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vmul(rate, S_SIMD.vadd(x1, b_hi, m32), m32), m32), m32)
                S_SIMD.vsts(sa_g[sl, t, 0], S_SIMD.vdiv(lb, d0, m32, precision="ftz_true"), m32, "NORM_B32")
                S_SIMD.vsts(sa_g[sl, t, 64], S_SIMD.vdiv(lb, d1, m32, precision="ftz_true"), m32, "NORM_B32")
            row = S_SIMD.vshrs(T.reinterpret(S_SIMD.vci(0, "int16"), "uint16x128"), 1, m16)
            safe = S_SIMD.vsel(row, S_SIMD.vdup(T.uint16(0), "uint16"), S_SIMD.vcmps(row, T.uint16(S_tok), m16, "lt"))
            offs = S_SIMD.vadds(S_SIMD.vshls(safe, 4, m16), T.Cast("uint16", head), m16)
            bx = S_SIMD.vcvt(S_SIMD.vgather2(sa_beta[0, 0], offs, m16), "float32", m32)
            S_SIMD.vsts(sa_b[sl, 0], S_SIMD.vdiv(one, S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vneg(bx, m32), m32), m32), m32, precision="ftz_true"), m8, "NORM_B32", extent=8)
            n16 = S_SIMD.vsqrt(S_SIMD.vadds(S_SIMD.vld(sa_qknorm[0], "NORM"), T.float32(QK_L2NORM_EPS), m16_32), m16_32)
            S_SIMD.vsts(sa_qknorm[0], S_SIMD.vdiv(one, n16, m16_32, precision="ftz_true"), m16_32, "NORM_B32")
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        m32, m1, m16 = S_SIMD.pset(32, "PAT_ALL"), S_SIMD.pset(32, "PAT_VL1"), S_SIMD.pset(16, "PAT_VL128")
        if S_tok < 8:
            zero16 = T.reinterpret(S_SIMD.vdup(T.float32(0.0), "float32"), "float16x128" if sa_kq.dtype == "float16" else "bfloat16x128")
            S_SIMD.vsts(sa_kq[sl, 6, 0], zero16, m16, "NORM_B16"); S_SIMD.vsts(sa_kq[sl, 7, 0], zero16, m16, "NORM_B16")
            S_SIMD.vsts(sa_kq[sl, 14, 0], zero16, m16, "NORM_B16"); S_SIMD.vsts(sa_kq[sl, 15, 0], zero16, m16, "NORM_B16")
            if sa_kq_lo is not None and sa_inv is not None:
                S_SIMD.vsts(sa_kq_lo[sl, 6, 0], zero16, m16, "NORM_B16"); S_SIMD.vsts(sa_kq_lo[sl, 7, 0], zero16, m16, "NORM_B16")
                S_SIMD.vsts(sa_kq_lo[sl, 14, 0], zero16, m16, "NORM_B16"); S_SIMD.vsts(sa_kq_lo[sl, 15, 0], zero16, m16, "NORM_B16")
                one_inv = S_SIMD.vdup(T.float32(1.0), "float32")
                S_SIMD.vsts(sa_inv[sl, 6], one_inv, m1, "ONEPT_B32"); S_SIMD.vsts(sa_inv[sl, 7], one_inv, m1, "ONEPT_B32")
                S_SIMD.vsts(sa_inv[sl, 14], one_inv, m1, "ONEPT_B32"); S_SIMD.vsts(sa_inv[sl, 15], one_inv, m1, "ONEPT_B32")
        G0, G1 = T.alloc_var("float32x64", init=S_SIMD.vdup(T.float32(0.0), "float32")), T.alloc_var("float32x64", init=S_SIMD.vdup(T.float32(0.0), "float32"))
        ki = S_SIMD.alloc_local((S_tok - 1) * 2, "float32")
        for t in T.Unroll(S_tok, explicit=True):
            if S_tok == 8 and t == 0: G0 = S_SIMD.vld(sa_g[sl, 0, 0], "NORM"); G1 = S_SIMD.vld(sa_g[sl, 0, 64], "NORM")
            else: G0 = S_SIMD.vadd(G0, S_SIMD.vld(sa_g[sl, t, 0], "NORM"), m32); G1 = S_SIMD.vadd(G1, S_SIMD.vld(sa_g[sl, t, 64], "NORM"), m32)
            ep0, ep1 = S_SIMD.vexp(G0, m32), S_SIMD.vexp(G1, m32)
            ik = S_SIMD.vld(sa_qknorm[t], "BRC_B32")
            k0, k1 = S_SIMD.vmul(_m10_unpk_4d(sa_acts, sl, 1, t, 0, m32), ik, m32), S_SIMD.vmul(_m10_unpk_4d(sa_acts, sl, 1, t, 64, m32), ik, m32)
            kf0, kf1 = S_SIMD.vmul(k0, ep0, m32), S_SIMD.vmul(k1, ep1, m32)
            if sa_kq.dtype == "float16" and sa_kq_lo is not None and sa_inv is not None:
                _store_fp16_dyn_split2_128(sa_kq, sa_kq_lo, sa_inv, sl, t, kf0, kf1, m32, m1)
            else:
                S_SIMD.vsts(sa_kq[sl, t, 0], S_SIMD.vcvt(kf0, sa_kq.dtype, m32, round="ROUND_R"), m32, "PK_B32")
                S_SIMD.vsts(sa_kq[sl, t, 64], S_SIMD.vcvt(kf1, sa_kq.dtype, m32, round="ROUND_R"), m32, "PK_B32")
            for j in T.Unroll(S_tok - 1, explicit=True):
                if j < t:
                    S_SIMD.vsts(local_coef[coef_row_base + t, j], S_SIMD.vcadd(_m10_fma(ki[2 * j + 1], kf1, S_SIMD.vmul(ki[2 * j], kf0, m32), m32), m32), m1, "ONEPT_B32")
            iq = S_SIMD.vld(sa_qknorm[S_tok + t], "BRC_B32")
            q0, q1 = S_SIMD.vmul(_m10_unpk_4d(sa_acts, sl, 0, t, 0, m32), iq, m32), S_SIMD.vmul(_m10_unpk_4d(sa_acts, sl, 0, t, 64, m32), iq, m32)
            S_SIMD.vsts(local_coef[coef_row_base + t, t + m_off], S_SIMD.vcadd(_m10_fma(k1, q1, S_SIMD.vmul(k0, q0, m32), m32), m32), m1, "ONEPT_B32")
            if t < S_tok - 1:
                ki[2 * t] = S_SIMD.vmul(k0, S_SIMD.vexp(S_SIMD.vneg(G0, m32), m32), m32)
                ki[2 * t + 1] = S_SIMD.vmul(k1, S_SIMD.vexp(S_SIMD.vneg(G1, m32), m32), m32)
            qf0, qf1 = S_SIMD.vmul(q0, ep0, m32), S_SIMD.vmul(q1, ep1, m32)
            if sa_kq.dtype == "float16" and sa_kq_lo is not None and sa_inv is not None:
                _store_fp16_dyn_split2_128(sa_kq, sa_kq_lo, sa_inv, sl, 8 + t, qf0, qf1, m32, m1)
            else:
                S_SIMD.vsts(sa_kq[sl, 8 + t, 0], S_SIMD.vcvt(qf0, sa_kq.dtype, m32, round="ROUND_R"), m32, "PK_B32")
                S_SIMD.vsts(sa_kq[sl, 8 + t, 64], S_SIMD.vcvt(qf1, sa_kq.dtype, m32, round="ROUND_R"), m32, "PK_B32")
            for j in T.Unroll(S_tok - 1, explicit=True):
                if j < t:
                    S_SIMD.vsts(local_coef[coef_row_base + t, j + m_off], S_SIMD.vcadd(_m10_fma(ki[2 * j + 1], qf1, S_SIMD.vmul(ki[2 * j], qf0, m32), m32), m32), m1, "ONEPT_B32")
            S_SIMD.vsts(local_coef[coef_row_base + t, b_col], S_SIMD.vld(sa_b[sl, t], "BRC_B32"), m1, "ONEPT_B32")
@T.macro
def vf_stage_cd_m10(uv3h, local_coef, cd_v, cd_gate_all, norm_w, cd_q_all, words_mat, scale, eps, alg, bsl, vsl, side, head, coef_row_base, S_tok: int = 6, cd_inv=None):
    m_off, b_col = (8, 7) if S_tok == 8 else (6, 12)
    with T.SimdVF():
        m32, m16, m1 = S_SIMD.pset(32, "PAT_ALL"), S_SIMD.pset(16, "PAT_ALL"), S_SIMD.pset(32, "PAT_VL1")
        ucol, hcol = side * HEAD_DIM, head * HEAD_DIM
        deltas = S_SIMD.alloc_local((S_tok - 1) * 2, "float32")
        for t in T.Unroll(S_tok, explicit=True):
            u0, u1 = T.alloc_var("float32x64", init=S_SIMD.vld(uv3h[bsl, t, ucol], "NORM")), T.alloc_var("float32x64", init=S_SIMD.vld(uv3h[bsl, t, ucol + 64], "NORM"))
            w0, w1 = T.alloc_var("float32x64", init=S_SIMD.vld(uv3h[bsl, t + 8, ucol], "NORM")), T.alloc_var("float32x64", init=S_SIMD.vld(uv3h[bsl, t + 8, ucol + 64], "NORM"))
            if cd_inv is not None:
                ik_inv, iq_inv = S_SIMD.vld(cd_inv[head, t], "BRC_B32"), S_SIMD.vld(cd_inv[head, 8 + t], "BRC_B32")
                u0, u1 = S_SIMD.vmul(u0, ik_inv, m32), S_SIMD.vmul(u1, ik_inv, m32)
                w0, w1 = S_SIMD.vmul(w0, iq_inv, m32), S_SIMD.vmul(w1, iq_inv, m32)
            for j in T.Unroll(S_tok - 1, explicit=True):
                if j < t:
                    a, m = S_SIMD.vld(local_coef[coef_row_base + t, j], "BRC_B32"), S_SIMD.vld(local_coef[coef_row_base + t, j + m_off], "BRC_B32")
                    S_SIMD.vmula(u0, deltas[2 * j], a, m32); S_SIMD.vmula(u1, deltas[2 * j + 1], a, m32)
                    S_SIMD.vmula(w0, deltas[2 * j], m, m32); S_SIMD.vmula(w1, deltas[2 * j + 1], m, m32)
            step, diag = S_SIMD.vld(local_coef[coef_row_base + t, b_col], "BRC_B32"), S_SIMD.vld(local_coef[coef_row_base + t, t + m_off], "BRC_B32")
            v0, v1 = _m10_unpk_3d(cd_v, vsl, t, 0, m32), _m10_unpk_3d(cd_v, vsl, t, 64, m32)
            d0, d1 = S_SIMD.vmul(S_SIMD.vsub(v0, u0, m32), step, m32), S_SIMD.vmul(S_SIMD.vsub(v1, u1, m32), step, m32)
            if t < S_tok - 1: deltas[2 * t] = d0; deltas[2 * t + 1] = d1
            S_SIMD.vmula(w0, d0, diag, m32); S_SIMD.vmula(w1, d1, diag, m32)
            g0, g1 = _m10_unpk_2d(cd_gate_all, t, hcol, m32), _m10_unpk_2d(cd_gate_all, t, hcol + 64, m32)
            if S_tok == 8:
                ssum = S_SIMD.vcadd(_m10_fma(w1, w1, S_SIMD.vmul(w0, w0, m32), m32), m32)
                rms = S_SIMD.vsqrt(S_SIMD.vadds(S_SIMD.vmuls(ssum, T.float32(INV_HEAD_DIM) * scale * scale, m1), eps, m1), m1)
                dg0, dg1 = S_SIMD.vadds(S_SIMD.vexp(S_SIMD.vneg(g0, m32), m32), T.float32(1.0), m32), S_SIMD.vadds(S_SIMD.vexp(S_SIMD.vneg(g1, m32), m32), T.float32(1.0), m32)
                rmsv = S_SIMD.vdupv(rms, m32, "POS_LOWEST")
                out0 = S_SIMD.vdiv(S_SIMD.vmul(w0, S_SIMD.vld(norm_w[0], "NORM"), m32), S_SIMD.vmul(dg0, rmsv, m32), m32, precision="ftz_true")
                out1 = S_SIMD.vdiv(S_SIMD.vmul(w1, S_SIMD.vld(norm_w[64], "NORM"), m32), S_SIMD.vmul(dg1, rmsv, m32), m32, precision="ftz_true")
            else:
                y0, y1 = S_SIMD.vmuls(w0, scale, m32), S_SIMD.vmuls(w1, scale, m32)
                ssum = S_SIMD.vcadd(_m10_fma(y1, y1, S_SIMD.vmul(y0, y0, m32), m32), m32)
                one = S_SIMD.vdup(T.float32(1.0), "float32")
                sig0 = S_SIMD.vdiv(one, S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vneg(g0, m32), m32), m32), m32, precision="ftz_true")
                inv_rms = S_SIMD.vdupv(S_SIMD.vdiv(one, S_SIMD.vsqrt(S_SIMD.vadds(S_SIMD.vmuls(ssum, T.float32(INV_HEAD_DIM), m1), eps, m1), m1), m1, precision="ftz_true"), m32, "POS_LOWEST")
                sig1 = S_SIMD.vdiv(one, S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vneg(g1, m32), m32), m32), m32, precision="ftz_true")
                out0 = S_SIMD.vmul(S_SIMD.vmul(y0, S_SIMD.vld(norm_w[0], "NORM"), m32), S_SIMD.vmul(sig0, inv_rms, m32), m32)
                out1 = S_SIMD.vmul(S_SIMD.vmul(y1, S_SIMD.vld(norm_w[64], "NORM"), m32), S_SIMD.vmul(sig1, inv_rms, m32), m32)
            # The PART0 casts place BF16 words in even lanes. Gather them in row order.
            bits, unused_odd = S_SIMD.vdintlv(T.reinterpret("uint16x128", S_SIMD.vcvt(out0, "bfloat16", m32, round="ROUND_R", part=0)), T.reinterpret("uint16x128", S_SIMD.vcvt(out1, "bfloat16", m32, round="ROUND_R", part=0)))
            z16, v8, v255 = S_SIMD.vdup(T.uint16(0), "uint16"), S_SIMD.vdup(T.uint16(8), "uint16"), S_SIMD.vdup(T.uint16(255), "uint16")
            per16 = S_SIMD.vcgmax(S_SIMD.vand(bits, S_SIMD.vdup(T.uint16(0x7FFF), "uint16"), m16), m16)
            p_ev, p_od = S_SIMD.vdintlv(per16, per16); peak = S_SIMD.vmax(p_ev, p_od, m16)
            # Alg 1 increments iff the 7-bit mantissa exceeds 96. Clamp finite exponents and detect non-finites on the original bits.
            inv_m = S_SIMD.vcmps(peak, T.uint16(32640), m16, "ge")
            rounded = S_SIMD.vshrs(S_SIMD.vadds(peak, T.Cast("uint16", alg * 31), m16), 7, m16)
            e16 = S_SIMD.vmax(S_SIMD.vmins(rounded, T.uint16(254), m16), v8, m16)
            ue = S_SIMD.vsel(v255, S_SIMD.vsub(e16, v8, m16), inv_m)
            S_SIMD.vsts(words_mat[t, head], T.reinterpret(S_SIMD.vpack(ue), "uint32x64"), m1, "ONEPT_B32")
            rec = S_SIMD.vsel(z16, S_SIMD.vshls(S_SIMD.vsub(S_SIMD.vdup(T.uint16(262), "uint16"), e16, m16), 7, m16), S_SIMD.por(S_SIMD.vcmps(e16, T.uint16(8), m16, "eq"), inv_m, m16))
            b_idx = S_SIMD.vshrs(T.reinterpret(S_SIMD.vci(0, "int16"), "uint16x128"), 5, m16)
            sc_bf = S_SIMD.vmul(T.reinterpret("bfloat16x128", bits), T.reinterpret("bfloat16x128", S_SIMD.vselr(rec, b_idx)), m16)
            # Zero the low halves while widening both BF16 subvectors to FP32.
            lo16, hi16 = S_SIMD.vintlv(z16, T.reinterpret("uint16x128", sc_bf))
            sc0, sc1 = T.reinterpret("float32x64", lo16), T.reinterpret("float32x64", hi16)
            sc0 = S_SIMD.vmins(S_SIMD.vmaxs(sc0, T.float32(-448.0), m32), T.float32(448.0), m32)
            sc1 = S_SIMD.vmins(S_SIMD.vmaxs(sc1, T.float32(-448.0), m32), T.float32(448.0), m32)
            S_SIMD.vsts(cd_q_all[t, hcol], S_SIMD.vcvt(sc0, "float8_e4m3fn", m32, round="ROUND_R", sat=True), m32, "PK4_B32")
            S_SIMD.vsts(cd_q_all[t, hcol + 64], S_SIMD.vcvt(sc1, "float8_e4m3fn", m32, round="ROUND_R", sat=True), m32, "PK4_B32")
@T.macro
def _load_sanitize_slot_ub(SrcSlots, dst_ub_i32, n_elems, pad_slot_id, pool_lim):
    if SrcSlots.dtype == "int64":
        p_id64 = T.Cast("int64", pad_slot_id)
        p_lim64 = T.Cast("int64", pool_lim)
        for i in T.serial(n_elems):
            v = SrcSlots[i]
            dst_ub_i32[i] = T.if_then_else((v >= T.int64(0)) and (v > p_id64) and (v < p_lim64), T.Cast("int32", v), T.int32(-1))
        T.ascend_set_flag("S_MTE2", 0); T.ascend_wait_flag("S_MTE2", 0)
        T.ascend_set_flag("S_V", 0); T.ascend_wait_flag("S_V", 0)
    else:
        T.copy(SrcSlots[:n_elems], dst_ub_i32[:n_elems], l2_cache_ctrl="normal_fv")
@T.macro
def vf_sanitize_slots_m10(ub_csl, ub_ssl, ub_rsl, pad_slot_id: int, pool_c, pool_s, pool_r, n_chunks64: int):
    with T.SimdVF():
        m32 = S_SIMD.pset(32, "PAT_ALL")
        neg1 = S_SIMD.vdup(T.int32(-1), "int32")
        pc_i, ps_i, pr_i = T.Cast("int32", pool_c), T.Cast("int32", pool_s), T.Cast("int32", pool_r)
        for c in T.Unroll(n_chunks64, explicit=True):
            off = c * 64
            cs, ss, rs = S_SIMD.vld(ub_csl[off], "NORM"), S_SIMD.vld(ub_ssl[off], "NORM"), S_SIMD.vld(ub_rsl[off], "NORM")
            vc = S_SIMD.pand(S_SIMD.pand(S_SIMD.vcmps(cs, T.int32(0), m32, "ge"), S_SIMD.vcmps(cs, pad_slot_id, m32, "gt"), m32), S_SIMD.vcmps(cs, pc_i, m32, "lt"), m32)
            vs = S_SIMD.pand(S_SIMD.pand(S_SIMD.vcmps(ss, T.int32(0), m32, "ge"), S_SIMD.vcmps(ss, pad_slot_id, m32, "gt"), m32), S_SIMD.vcmps(ss, ps_i, m32, "lt"), m32)
            vr = S_SIMD.pand(S_SIMD.pand(S_SIMD.vcmps(rs, T.int32(0), m32, "ge"), S_SIMD.vcmps(rs, pad_slot_id, m32, "gt"), m32), S_SIMD.vcmps(rs, pr_i, m32, "lt"), m32)
            S_SIMD.vsts(ub_csl[off], S_SIMD.vsel(cs, neg1, vc), m32, "NORM_B32")
            S_SIMD.vsts(ub_ssl[off], S_SIMD.vsel(ss, neg1, vs), m32, "NORM_B32")
            S_SIMD.vsts(ub_rsl[off], S_SIMD.vsel(rs, neg1, vr), m32, "NORM_B32")
        S_SIMD.mem_bar("VST_VLD")
@T.macro
def vf_pc_meta_classify_m10(ub_nacc, ub_ssl, ub_rsl, ub_vflag, ub_meta_sum, n_chunks64: int, b_total: int = 0, ub_csl=None, pad_slot_id=0, pool_c=0, pool_s=0, pool_r=0, b_dyn=None, work8: bool = False):
    with T.SimdVF():
        m32, m1 = S_SIMD.pset(32, "PAT_ALL"), S_SIMD.pset(32, "PAT_VL1")
        z32, one32, neg1 = S_SIMD.vdup(T.int32(0), "int32"), S_SIMD.vdup(T.int32(1), "int32"), S_SIMD.vdup(T.int32(-1), "int32")
        tot_v = T.alloc_var("int32x64", init=z32)
        max_v = T.alloc_var("int32x64", init=z32)
        for c in T.Unroll(n_chunks64, explicit=True):
            off = c * 64
            na, ss, rs = S_SIMD.vld(ub_nacc[off], "NORM"), S_SIMD.vld(ub_ssl[off], "NORM"), S_SIMD.vld(ub_rsl[off], "NORM")
            if ub_csl is not None:
                cs = S_SIMD.vld(ub_csl[off], "NORM")
                pc_i, ps_i, pr_i = T.Cast("int32", pool_c), T.Cast("int32", pool_s), T.Cast("int32", pool_r)
                vc = S_SIMD.pand(S_SIMD.pand(S_SIMD.vcmps(cs, T.int32(0), m32, "ge"), S_SIMD.vcmps(cs, pad_slot_id, m32, "gt"), m32), S_SIMD.vcmps(cs, pc_i, m32, "lt"), m32)
                vs = S_SIMD.pand(S_SIMD.pand(S_SIMD.vcmps(ss, T.int32(0), m32, "ge"), S_SIMD.vcmps(ss, pad_slot_id, m32, "gt"), m32), S_SIMD.vcmps(ss, ps_i, m32, "lt"), m32)
                vr = S_SIMD.pand(S_SIMD.pand(S_SIMD.vcmps(rs, T.int32(0), m32, "ge"), S_SIMD.vcmps(rs, pad_slot_id, m32, "gt"), m32), S_SIMD.vcmps(rs, pr_i, m32, "lt"), m32)
                ss = S_SIMD.vsel(ss, neg1, vs)
                rs = S_SIMD.vsel(rs, neg1, vr)
                S_SIMD.vsts(ub_csl[off], S_SIMD.vsel(cs, neg1, vc), m32, "NORM_B32")
                S_SIMD.vsts(ub_ssl[off], ss, m32, "NORM_B32")
                S_SIMD.vsts(ub_rsl[off], rs, m32, "NORM_B32")
            p_ok = S_SIMD.pand(S_SIMD.vcmps(na, T.int32(0), m32, "gt"), S_SIMD.vcmps(ss, T.int32(0), m32, "ge"), m32)
            p_ok = S_SIMD.pand(p_ok, S_SIMD.vcmps(rs, T.int32(0), m32, "ge"), m32)
            if b_dyn is not None:
                p_ok = S_SIMD.pand(p_ok, S_SIMD.vcmps(S_SIMD.vadds(S_SIMD.vci(0, "int32"), T.int32(off), m32), b_dyn, m32, "lt"), m32)
            elif b_total > 0 and b_total < 64:
                p_ok = S_SIMD.pand(p_ok, S_SIMD.vcmps(S_SIMD.vci(0, "int32"), T.int32(b_total), m32, "lt"), m32)
            vf, na_v = S_SIMD.vsel(one32, z32, p_ok), S_SIMD.vsel(na, z32, p_ok)
            S_SIMD.vsts(ub_vflag[off], vf, m32, "NORM_B32")
            tot_v, max_v = S_SIMD.vadd(tot_v, vf, m32), (S_SIMD.vadd(max_v, S_SIMD.vmins(na_v, T.int32(8), m32), m32) if work8 else S_SIMD.vmax(max_v, na_v, m32))
        tot_i = S_SIMD.vcvt(S_SIMD.vcadd(S_SIMD.vcvt(tot_v, "float32", m32), m32), "int32", m32, round="ROUND_R")
        max_i = S_SIMD.vcvt(S_SIMD.vcadd(S_SIMD.vcvt(max_v, "float32", m32), m32), "int32", m32, round="ROUND_R") if work8 else S_SIMD.vcmax(max_v, m32)
        S_SIMD.vsts(ub_meta_sum[0], tot_i, m1, "ONEPT_B32")
        S_SIMD.vsts(ub_meta_sum[1], max_i, m1, "ONEPT_B32")
        if ub_csl is not None: S_SIMD.mem_bar("VST_VLD")
@T.macro
def _pc_load_ring(RawK, RawV, RingG, RingBeta, rs, hd, r0, cnt, ring_l, pc_rkv, pc_rvv, pc_gkv, pc_bt, sl):
    T.copy(RawK[rs, hd, r0 : r0 + cnt, :], pc_rkv[sl, :cnt, :], l2_cache_ctrl="notalloc_keep")
    T.copy(RawV[rs, hd, r0 : r0 + cnt, :], pc_rvv[sl, :cnt, :], l2_cache_ctrl="notalloc_keep")
    T.copy(RingG[rs, hd, r0 : r0 + cnt, :], pc_gkv[sl, :cnt, :], l2_cache_ctrl="notalloc_keep")
    r0_al = (r0 // 8) * 8
    if r0_al + 16 <= ring_l:
        T.copy(RingBeta[rs, hd, r0_al : r0_al + 16], pc_bt[sl * 64 : sl * 64 + 16], l2_cache_ctrl="notalloc_keep")
    else:
        T.copy(RingBeta[rs, hd, r0_al : r0_al + 8], pc_bt[sl * 64 : sl * 64 + 8], l2_cache_ctrl="notalloc_keep")
@T.macro
def aiv_pc_half_pp_m10(
    rec_1d, RawK, RawV, RingG, RingBeta, ub_ssl, ub_rsl, ub_nacc, ub_pc_valid,
    pc_st, pc_st2, pc_rk, pc_rv, pc_gk, pc_bt, pc_sc, pc_dum, pc_rkv, pc_rvv, pc_gkv,
    half, ring_l: int, b_local: int, pc_is_dense, start_it, end_it, wid, n_workers,
    *, b_half: int = 64, use_f32_cache: bool = False, rec_st_l2: str = "normal_lv", max_k: int = 6,
):
    if start_it + wid < end_it:
        s_step, h_step = n_workers // N_HEADS, n_workers % N_HEADS
        cur = T.alloc_var("int32", init=start_it + wid)
        c_seq, c_hd = T.alloc_var("int32", init=cur // N_HEADS), T.alloc_var("int32", init=cur % N_HEADS)
        s0_g = half * b_half + c_seq
        ob0 = T.if_then_else(pc_is_dense != 0, ((((s0_g & 31) >> 2) * b_local) + ((s0_g >> 5) * 4) + (s0_g & 3)) if b_local > 0 else s0_g, ub_pc_valid[half, c_seq])
        c_ss, c_rs = T.alloc_var("int32", init=ub_ssl[ob0]), T.alloc_var("int32", init=ub_rsl[ob0])
        c_ac = T.alloc_var("int32", init=T.if_then_else(ub_nacc[ob0] <= ring_l, ub_nacc[ob0], ring_l))
        c0_i = T.if_then_else(c_ac <= max_k, c_ac, max_k)
        T.copy(rec_1d[c_ss, c_hd, :], pc_st2[0, :], l2_cache_ctrl="notalloc_keep")
        _pc_load_ring(RawK, RawV, RingG, RingBeta, c_rs, c_hd, 0, c0_i, ring_l, pc_rkv, pc_rvv, pc_gkv, pc_bt, 0)
        T.ascend_set_flag("MTE2_V", 0)
        step, bzy0, bzy1 = T.alloc_var("int32", init=T.int32(0)), T.alloc_var("int32", init=T.int32(0)), T.alloc_var("int32", init=T.int32(0))
        while cur < end_it:
            sl, nxt, nxt_it = step & 1, (step & 1) ^ 1, cur + n_workers
            _wait_b2("MTE2_V", 0, sl)
            n_seq, n_hd = T.alloc_var("int32", init=c_seq + s_step), T.alloc_var("int32", init=c_hd)
            if h_step != 0:
                n_hd = n_hd + h_step
                if n_hd >= N_HEADS: n_hd = n_hd - N_HEADS; n_seq = n_seq + 1
            n_ss, n_rs, n_ac = T.alloc_var("int32", init=0), T.alloc_var("int32", init=0), T.alloc_var("int32", init=0)
            if nxt_it < end_it:
                if nxt == 0 and bzy0 != 0: T.ascend_wait_flag("MTE3_MTE2", 0); bzy0 = T.int32(0)
                elif nxt == 1 and bzy1 != 0: T.ascend_wait_flag("MTE3_MTE2", 1); bzy1 = T.int32(0)
                n_loc = T.alloc_var("int32", init=n_seq)
                if max_k == 8:
                    if n_workers == 48 and (n_seq // 4 + 1) * 48 <= end_it: n_loc = (n_seq & -4) + ((n_seq + (n_seq >> 3)) & 3)
                elif b_local == 16:
                    if n_workers == 48 and (n_seq // 4 + 1) * 48 <= end_it: n_loc = (n_seq & -4) + ((n_seq + (n_seq >> 2)) & 3)
                sn_g = half * b_half + n_loc
                obn = T.if_then_else(pc_is_dense != 0, ((((sn_g & 31) >> 2) * b_local) + ((sn_g >> 5) * 4) + (sn_g & 3)) if b_local > 0 else sn_g, ub_pc_valid[half, n_loc])
                n_ss, n_rs, n_ac = ub_ssl[obn], ub_rsl[obn], T.if_then_else(ub_nacc[obn] <= ring_l, ub_nacc[obn], ring_l)
                c0_n = T.if_then_else(n_ac <= max_k, n_ac, max_k)
                T.copy(rec_1d[n_ss, n_hd, :], pc_st2[nxt, :], l2_cache_ctrl="notalloc_keep")
                _pc_load_ring(RawK, RawV, RingG, RingBeta, n_rs, n_hd, 0, c0_n, ring_l, pc_rkv, pc_rvv, pc_gkv, pc_bt, nxt)
                _set_b2("MTE2_V", 0, nxt)
            vf_replay_chunk(pc_st, pc_dum, sl * 16384, pc_sc, 0, pc_rk, sl * (max_k * 128), pc_rv, sl * (max_k * 128), pc_gk, sl * (max_k * 128), pc_bt, sl * 64, T.if_then_else(c_ac <= max_k, c_ac, max_k), True, use_f32_cache, max_k=max_k)
            if c_ac > max_k:
                for ch in T.serial((c_ac - 1) // max_k):
                    r0_c = (ch + 1) * max_k
                    c1_c = T.if_then_else(c_ac - r0_c <= max_k, c_ac - r0_c, max_k)
                    _set_b2("V_MTE2", 0, sl); _wait_b2("V_MTE2", 0, sl)
                    _pc_load_ring(RawK, RawV, RingG, RingBeta, c_rs, c_hd, r0_c, c1_c, ring_l, pc_rkv, pc_rvv, pc_gkv, pc_bt, sl)
                    _set_b2("MTE2_V", 0, sl); _wait_b2("MTE2_V", 0, sl)
                    vf_replay_chunk(pc_st, pc_dum, sl * 16384, pc_sc, 0, pc_rk, sl * (max_k * 128), pc_rv, sl * (max_k * 128), pc_gk, sl * (max_k * 128), pc_bt, sl * 64 + (r0_c % 8), c1_c, True, use_f32_cache, max_k=max_k)
            _set_b2("V_MTE3", 0, sl); _wait_b2("V_MTE3", 0, sl)
            T.copy(pc_st2[sl, :], rec_1d[c_ss, c_hd, :], l2_cache_ctrl=rec_st_l2)
            _set_b2("MTE3_MTE2", 0, sl)
            if sl == 0: bzy0 = T.int32(1)
            else: bzy1 = T.int32(1)
            cur, c_seq, c_hd, c_ss, c_rs, c_ac, step = nxt_it, n_seq, n_hd, n_ss, n_rs, n_ac, step + 1
        if bzy0 != 0: T.ascend_wait_flag("MTE3_MTE2", 0)
        if bzy1 != 0: T.ascend_wait_flag("MTE3_MTE2", 1)
        T.ascend_pipe_barrier("PIPE_MTE3")
@T.macro
def tp_ag_push_fp8_half_m10(local_x, local_sc, scratch_u8, worker, rank, half, x_base, sc_base, b_local: int, ub_csl, ub_ssl, pad_slot_id: int, p0, p1, p2, p3, p4, p5, p6, p7):
    q_bytes, q_sc = 24 * H_DIM, 24 * 224
    if worker < 56:
        gb = rank * b_local + half * 8 + (worker // 7)
        if (ub_csl[gb] >= 0) or (ub_ssl[gb] >= 0):
            off = half * (2 * q_bytes) + worker * 6144
            tgt = x_base + ((half * 2 + (worker // 28)) * 8 + rank) * q_bytes + (worker % 28) * 6144
            T.copy(local_x[off : off + 6144], scratch_u8[:6144], l2_cache_ctrl="normal_fv")
            _m10_ev("MTE2_MTE3")
            _push_8peers_u8(scratch_u8, 0, 6144, tgt, p0, p1, p2, p3, p4, p5, p6, p7)
            _m10_ev("MTE3_MTE2")
    else:
        sw = worker - 56
        gb = rank * b_local + half * 8 + sw
        if (ub_csl[gb] >= 0) or (ub_ssl[gb] >= 0):
            sc_off = half * (2 * q_sc) + sw * 1344
            sc_tgt = sc_base + ((half * 2 + (sw // 4)) * 8 + rank) * q_sc + (sw % 4) * 1344
            T.copy(local_sc[sc_off : sc_off + 1344], scratch_u8[:1344], l2_cache_ctrl="normal_fv")
            _m10_ev("MTE2_MTE3")
            _push_8peers_u8(scratch_u8, 0, 1344, sc_tgt, p0, p1, p2, p3, p4, p5, p6, p7)
            _m10_ev("MTE3_MTE2")
@T.macro
def vf_quant_bf16_rows_m10(rows_2d, q_2d, sc_1d, alg, n_blk, row_off=0, fast: bool = False):
    with T.SimdVF():
        all16, all32, one32 = S_SIMD.pset(16, "PAT_ALL"), S_SIMD.pset(32, "PAT_ALL"), S_SIMD.pset(32, "PAT_VL1")
        idx = T.reinterpret(S_SIMD.vci(0, "int16"), "uint16x128")
        b_idx = S_SIMD.vshrs(idx, 5, all16)
        if not fast: ev, od = S_SIMD.vshls(idx, 1, all16), S_SIMD.vadds(S_SIMD.vshls(idx, 1, all16), T.uint16(1), all16)
        z16, mag, mant, v8, v255, v262 = S_SIMD.vdup(T.uint16(0), "uint16"), S_SIMD.vdup(T.uint16(32767), "uint16"), S_SIMD.vdup(T.uint16(127), "uint16"), S_SIMD.vdup(T.uint16(8), "uint16"), S_SIMD.vdup(T.uint16(255), "uint16"), S_SIMD.vdup(T.uint16(262), "uint16")
        flag = S_SIMD.vdup(T.Cast("uint16", alg), "uint16")
        for r in T.serial(n_blk):
            rr = row_off + r
            bits = T.reinterpret(S_SIMD.vld(rows_2d[rr, 0], "NORM"), "uint16x128")
            p16 = S_SIMD.vcgmax(S_SIMD.vand(bits, mag, all16), all16)
            if fast: p_ev, p_od = S_SIMD.vdintlv(p16, p16); pk = S_SIMD.vmax(p_ev, p_od, all16)
            else: pk = S_SIMD.vmax(S_SIMD.vselr(p16, ev), S_SIMD.vselr(p16, od), all16)
            ex = S_SIMD.vshrs(pk, 7, all16)
            inc = S_SIMD.vsel(flag, z16, S_SIMD.pand(S_SIMD.vcmps(S_SIMD.vand(pk, mant, all16), T.uint16(96), all16, "gt"), S_SIMD.vcmps(ex, T.uint16(254), all16, "lt"), all16))
            e = S_SIMD.vmax(S_SIMD.vadd(ex, inc, all16), v8, all16)
            inv_m = S_SIMD.vcmps(e, T.uint16(255), all16, "eq")
            S_SIMD.vsts(sc_1d[rr], T.reinterpret(S_SIMD.vpack(S_SIMD.vsel(v255, S_SIMD.vsub(e, v8, all16), inv_m)), "uint32x64"), one32, "ONEPT_B32")
            rec = S_SIMD.vsel(z16, S_SIMD.vshls(S_SIMD.vsub(v262, e, all16), 7, all16), S_SIMD.por(S_SIMD.vcmps(e, T.uint16(8), all16, "eq"), inv_m, all16))
            sc_bf = S_SIMD.vmul(T.reinterpret("bfloat16x128", bits), T.reinterpret("bfloat16x128", S_SIMD.vselr(rec, b_idx)), all16)
            u_sc = T.reinterpret("uint32x64", sc_bf)
            x0, x1 = S_SIMD.vintlv(T.reinterpret("float32x64", S_SIMD.vshls(u_sc, 16, all32)), T.reinterpret("float32x64", S_SIMD.vshls(S_SIMD.vshrs(u_sc, 16, all32), 16, all32)))
            S_SIMD.vsts(q_2d[rr, 0], S_SIMD.vcvt(S_SIMD.vmins(S_SIMD.vmaxs(x0, T.float32(-448.0), all32), T.float32(448.0), all32), "float8_e4m3fn", all32, round="ROUND_R", sat=True), all32, "PK4_B32")
            S_SIMD.vsts(q_2d[rr, 64], S_SIMD.vcvt(S_SIMD.vmins(S_SIMD.vmaxs(x1, T.float32(-448.0), all32), T.float32(448.0), all32), "float8_e4m3fn", all32, round="ROUND_R", sat=True), all32, "PK4_B32")
@T.macro
def tp_quant_local_bf16_64aiv_pp(X_bf16, X_loc, SC_loc, ub_u8, aiv_id, rank, b_local: int, alg, ub_csl, ub_ssl, pad_slot_id: int):
    aps = 64 // b_local
    seq_i, sub = aiv_id // aps, aiv_id % aps
    gb = rank * b_local + seq_i
    if (ub_csl[gb] >= 0) or (ub_ssl[gb] >= 0):
        n_ch = 3 if b_local == 32 else 2
        b0_s = (sub * 168) if b_local == 32 else ((sub * 80 + T.min(sub, 2) * 8) if b_local == 16 else (sub * 40 + T.min(sub, 2) * 8))
        c0_b = 56 if b_local == 32 else (40 if b_local == 16 else T.if_then_else(sub < 2, 24, 16))
        c1_b = 56 if b_local == 32 else (T.if_then_else(sub < 2, 48, 40) if b_local == 16 else 24)
        base_b = seq_i * 336 + b0_s
        bf2 = T.make_tensor_from_addr(T.access_ptr(ub_u8[0], "rw", extent=112 * 256), (112, 128), "bfloat16", storage_scope="shared")
        bf2_1d = T.view(bf2, (2, 7168), "bfloat16")
        q2 = T.make_tensor_from_addr(T.access_ptr(ub_u8[28672], "rw", extent=112 * 128), (112, 128), "float8_e4m3fn", storage_scope="shared")
        q2_u8 = T.view(q2, (2, 7168), "uint8")
        sc2 = T.make_tensor_from_addr(T.access_ptr(ub_u8[43008], "rw", extent=112 * 4), (112,), "uint32", storage_scope="shared")
        sc2_u8 = T.view(sc2, (2, 224), "uint8")
        for it in T.serial(n_ch + 1):
            if it < n_ch:
                sl = it & 1
                if it >= 2: _wait_b2("MTE3_MTE2", 0, sl)
                ob = base_b + (it * 56 if b_local == 32 else it * c0_b)
                nb = 56 if b_local == 32 else T.if_then_else(it == 0, c0_b, c1_b)
                T.copy(X_bf16[ob * 128 : (ob + nb) * 128], bf2_1d[sl, : nb * 128], l2_cache_ctrl="normal_fv")
                _set_b2("MTE2_V", 0, sl)
            if it >= 1:
                c = it - 1; sl = c & 1
                ob_c = base_b + (c * 56 if b_local == 32 else c * c0_b)
                nb_c = 56 if b_local == 32 else T.if_then_else(c == 0, c0_b, c1_b)
                _wait_b2("MTE2_V", 0, sl)
                vf_quant_bf16_rows_m10(bf2, q2, sc2, alg, nb_c, sl * 56)
                _set_b2("V_MTE3", 0, sl); _wait_b2("V_MTE3", 0, sl)
                T.copy(q2_u8[sl, : nb_c * 128], X_loc[ob_c * 128 : (ob_c + nb_c) * 128], l2_cache_ctrl="normal_lv")
                T.copy(sc2_u8[sl, : nb_c * 4], SC_loc[ob_c * 4 : (ob_c + nb_c) * 4], l2_cache_ctrl="normal_lv")
                if c + 2 < n_ch: _set_b2("MTE3_MTE2", 0, sl)
        _m10_ev("MTE3_MTE2")
@T.macro
def tp_ag_push_bf16_48aiv(X_bf16, ub_u8, worker, rank, alg, x_base, sc_base, b_local: int, ub_csl, ub_ssl, pad_slot_id: int, p0, p1, p2, p3, p4, p5, p6, p7, phase_k: int = 0, pool_c=None, pool_s=None):
    nb = 16 if phase_k == 0 else (40 if phase_k == 1 else 56)
    r_off, k_off, sc_off = (48 if phase_k == 2 else 0), (2048 if phase_k == 1 else 0), (64 if phase_k == 1 else 0)
    bf_b, q_b, sc_b = nb * 256, nb * 128, nb * 4
    if worker < 48:
        gb = rank * b_local + (8 if phase_k == 2 else 0) + (worker // 6)
        cs, ss = ub_csl[gb], ub_ssl[gb]
        vd = (
            T.if_then_else(((cs >= 0) and (cs > pad_slot_id) and (cs < pool_c)) or ((ss >= 0) and (ss > pad_slot_id) and (ss < pool_s)), T.int32(1), T.int32(0))
            if (phase_k == 0 and pool_c is not None) else
            T.if_then_else((cs >= 0) or (ss >= 0), T.int32(1), T.int32(0))
        )
        if vd != 0:
            dst_row = (((2 if phase_k == 2 else 0) + (worker // 24)) * 8 + rank) * 24 + (worker % 24)
            bf_t = T.make_tensor_from_addr(T.access_ptr(ub_u8[0], "rw", extent=bf_b), (nb, 128), "bfloat16", storage_scope="shared")
            q_t = T.make_tensor_from_addr(T.access_ptr(ub_u8[bf_b], "rw", extent=q_b), (nb, 128), "float8_e4m3fn", storage_scope="shared")
            sc_t = T.make_tensor_from_addr(T.access_ptr(ub_u8[bf_b + q_b], "rw", extent=sc_b), (nb,), "uint32", storage_scope="shared")
            T.copy(X_bf16[(r_off + worker) * H_DIM + k_off : (r_off + worker) * H_DIM + k_off + q_b], T.view(bf_t, (q_b,), "bfloat16"), l2_cache_ctrl="normal_fv")
            _m10_ev("MTE2_V"); vf_quant_bf16_rows_m10(bf_t, q_t, sc_t, alg, nb, fast=(b_local == 16)); _m10_ev("V_MTE3")
            _push_8peers_u8(ub_u8, bf_b, q_b, x_base + dst_row * H_DIM + k_off, p0, p1, p2, p3, p4, p5, p6, p7)
            _push_8peers_u8(ub_u8, bf_b + q_b, sc_b, sc_base + dst_row * 224 + sc_off, p0, p1, p2, p3, p4, p5, p6, p7)
            _m10_ev("MTE3_MTE2")
@T.macro
def tp_ag_push_wide16_k1_m10(X_bf16, local_x, local_sc, scratch_u8, worker, rank, alg, x_base, sc_base, b_local: int, ub_csl, ub_ssl, pad_slot_id: int, p0, p1, p2, p3, p4, p5, p6, p7, in_is_bf16: bool = False):
    gb = rank * b_local + (worker // 2)
    if (ub_csl[gb] >= 0) or (ub_ssl[gb] >= 0):
        dst_row0, r0_loc = ((worker // 8) * 8 + rank) * 24 + (worker % 8) * 3, worker * 3
        if not in_is_bf16:
            for j in T.Unroll(3, explicit=True):
                T.copy(local_x[(r0_loc + j) * H_DIM + 2048 : (r0_loc + j) * H_DIM + 7168], scratch_u8[j * 5120 : (j + 1) * 5120], l2_cache_ctrl="normal_fv")
            _m10_ev("MTE2_MTE3")
            for j in T.Unroll(3, explicit=True):
                _push_8peers_u8(scratch_u8, j * 5120, 5120, x_base + (dst_row0 + j) * H_DIM + 2048, p0, p1, p2, p3, p4, p5, p6, p7)
            _m10_ev("MTE3_MTE2")
        else:
            bf_k = T.make_tensor_from_addr(T.access_ptr(scratch_u8[0], "rw", extent=30720), (120, 128), "bfloat16", storage_scope="shared")
            q_k = T.make_tensor_from_addr(T.access_ptr(scratch_u8[30720], "rw", extent=15360), (120, 128), "float8_e4m3fn", storage_scope="shared")
            sc_k = T.make_tensor_from_addr(T.access_ptr(scratch_u8[46080], "rw", extent=480), (120,), "uint32", storage_scope="shared")
            T.copy(T.view(X_bf16, (96, H_DIM), "bfloat16")[r0_loc:r0_loc+3, 2048:H_DIM], T.view(bf_k, (3, 5120), "bfloat16")[:, :], l2_cache_ctrl="normal_fv")
            _m10_ev("MTE2_V"); vf_quant_bf16_rows_m10(bf_k, q_k, sc_k, alg, 120, fast=True); _m10_ev("V_MTE3")
            for j in T.serial(3):
                _push_8peers_u8(scratch_u8, 30720 + j * 5120, 5120, x_base + (dst_row0 + j) * H_DIM + 2048, p0, p1, p2, p3, p4, p5, p6, p7)
                _push_8peers_u8(scratch_u8, 46080 + j * 160, 160, sc_base + (dst_row0 + j) * 224 + 64, p0, p1, p2, p3, p4, p5, p6, p7)
            _m10_ev("MTE3_MTE2")
@T.macro
def tp_ag_push_wide16_half1_m10(X_bf16, local_x, local_sc, scratch_u8, worker, rank, alg, x_base, sc_base, b_local: int, ub_csl, ub_ssl, pad_slot_id: int, p0, p1, p2, p3, p4, p5, p6, p7, in_is_bf16: bool = False):
    gb = rank * b_local + 8 + (worker // 2)
    if (ub_csl[gb] >= 0) or (ub_ssl[gb] >= 0):
        dst_row0, r0_loc = ((2 + (worker // 8)) * 8 + rank) * 24 + (worker % 8) * 3, 48 + worker * 3
        if not in_is_bf16:
            T.copy(local_x[r0_loc * H_DIM : (r0_loc + 3) * H_DIM], scratch_u8[:21504], l2_cache_ctrl="normal_fv")
            T.copy(local_sc[r0_loc * 224 : (r0_loc + 3) * 224], scratch_u8[21504:22176], l2_cache_ctrl="normal_fv")
            _m10_ev("MTE2_MTE3")
            _push_8peers_u8(scratch_u8, 0, 21504, x_base + dst_row0 * H_DIM, p0, p1, p2, p3, p4, p5, p6, p7)
            _push_8peers_u8(scratch_u8, 21504, 672, sc_base + dst_row0 * 224, p0, p1, p2, p3, p4, p5, p6, p7)
            _m10_ev("MTE3_MTE2")
        else:
            bf_h = T.make_tensor_from_addr(T.access_ptr(scratch_u8[0], "rw", extent=43008), (168, 128), "bfloat16", storage_scope="shared")
            q_h = T.make_tensor_from_addr(T.access_ptr(scratch_u8[43008], "rw", extent=21504), (168, 128), "float8_e4m3fn", storage_scope="shared")
            sc_h = T.make_tensor_from_addr(T.access_ptr(scratch_u8[64512], "rw", extent=672), (168,), "uint32", storage_scope="shared")
            T.copy(X_bf16[r0_loc * H_DIM : (r0_loc + 3) * H_DIM], T.view(bf_h, (21504,), "bfloat16"), l2_cache_ctrl="normal_fv")
            _m10_ev("MTE2_V"); vf_quant_bf16_rows_m10(bf_h, q_h, sc_h, alg, 168, fast=True); _m10_ev("V_MTE3")
            _push_8peers_u8(scratch_u8, 43008, 21504, x_base + dst_row0 * H_DIM, p0, p1, p2, p3, p4, p5, p6, p7)
            _push_8peers_u8(scratch_u8, 64512, 672, sc_base + dst_row0 * 224, p0, p1, p2, p3, p4, p5, p6, p7)
            _m10_ev("MTE3_MTE2")
@T.macro
def tp_ag_push_fp8_kslice24_m1010(local_x, local_sc, scratch_u8, worker, rank, x_base, sc_base, b_local: int, ub_csl, ub_ssl, pad_slot_id: int, p0, p1, p2, p3, p4, p5, p6, p7, push_sc_k1: bool = False):
    gb = rank * b_local + (worker // 3)
    if (ub_csl[gb] >= 0) or (ub_ssl[gb] >= 0):
        for j in T.Unroll(2, explicit=True):
            r_i = worker * 2 + j
            T.copy(local_x[r_i * H_DIM + 2048 : r_i * H_DIM + 7168], scratch_u8[j * 5120 : (j + 1) * 5120], l2_cache_ctrl="normal_fv")
            if push_sc_k1: T.copy(local_sc[r_i * 224 + 64 : r_i * 224 + 224], scratch_u8[10240 + j * 160 : 10240 + (j + 1) * 160], l2_cache_ctrl="normal_fv")
        _m10_ev("MTE2_MTE3")
        for j in T.Unroll(2, explicit=True):
            r_i = worker * 2 + j
            dst_row = ((r_i // 24) * 8 + rank) * 24 + (r_i % 24)
            _push_8peers_u8(scratch_u8, j * 5120, 5120, x_base + dst_row * H_DIM + 2048, p0, p1, p2, p3, p4, p5, p6, p7)
            if push_sc_k1: _push_8peers_u8(scratch_u8, 10240 + j * 160, 160, sc_base + dst_row * 224 + 64, p0, p1, p2, p3, p4, p5, p6, p7)
        _m10_ev("MTE3_MTE2")
@T.macro
def tp_ag_push_fp8_wide24_m1010(local_x, local_sc, scratch_u8, worker, rank, half, x_base, sc_base, b_local: int, ub_csl, ub_ssl, pad_slot_id: int, p0, p1, p2, p3, p4, p5, p6, p7):
    q_bytes, q_sc = 24 * H_DIM, 24 * 224
    gb = rank * b_local + half * 8 + (worker // 3)
    if (ub_csl[gb] >= 0) or (ub_ssl[gb] >= 0):
        sub_q, w12 = worker // 12, worker % 12
        off, sc_off = half * (2 * q_bytes) + worker * 14336, half * (2 * q_sc) + worker * 448
        tgt = x_base + ((half * 2 + sub_q) * 8 + rank) * q_bytes + w12 * 14336
        sc_tgt = sc_base + ((half * 2 + sub_q) * 8 + rank) * q_sc + w12 * 448
        T.copy(local_x[off : off + 14336], scratch_u8[:14336], l2_cache_ctrl="normal_fv")
        T.copy(local_sc[sc_off : sc_off + 448], scratch_u8[14336:14784], l2_cache_ctrl="normal_fv")
        _m10_ev("MTE2_MTE3")
        _push_8peers_u8(scratch_u8, 0, 14336, tgt, p0, p1, p2, p3, p4, p5, p6, p7)
        _push_8peers_u8(scratch_u8, 14336, 448, sc_tgt, p0, p1, p2, p3, p4, p5, p6, p7)
        _m10_ev("MTE3_MTE2")
@T.macro
def tp_ag_push_fp8_kslice_m10(local_x, local_sc, scratch_u8, worker, rank, phase_k: int, x_base, sc_base, b_local: int, ub_csl, ub_ssl, pad_slot_id: int, p0, p1, p2, p3, p4, p5, p6, p7, push_sc_k1: bool = False, pool_c=None, pool_s=None):
    k_off, k_len = (0, 2048) if phase_k == 0 else (2048, 5120)
    if worker < 48:
        gb = rank * b_local + (worker // 6)
        cs, ss = ub_csl[gb], ub_ssl[gb]
        vd = (
            T.if_then_else(((cs >= 0) and (cs > pad_slot_id) and (cs < pool_c)) or ((ss >= 0) and (ss > pad_slot_id) and (ss < pool_s)), T.int32(1), T.int32(0))
            if (phase_k == 0 and pool_c is not None) else
            T.if_then_else((cs >= 0) or (ss >= 0), T.int32(1), T.int32(0))
        )
        if vd != 0:
            dst_row = ((worker // 24) * 8 + rank) * 24 + (worker % 24)
            T.copy(local_x[worker * H_DIM + k_off : worker * H_DIM + k_off + k_len], scratch_u8[:k_len], l2_cache_ctrl="normal_fv")
            if phase_k == 1 and push_sc_k1: T.copy(local_sc[worker * 224 + 64 : worker * 224 + 224], scratch_u8[5120:5280], l2_cache_ctrl="normal_fv")
            _m10_ev("MTE2_MTE3")
            _push_8peers_u8(scratch_u8, 0, k_len, x_base + dst_row * H_DIM + k_off, p0, p1, p2, p3, p4, p5, p6, p7)
            if phase_k == 1 and push_sc_k1: _push_8peers_u8(scratch_u8, 5120, 160, sc_base + dst_row * 224 + 64, p0, p1, p2, p3, p4, p5, p6, p7)
            _m10_ev("MTE3_MTE2")
    elif phase_k == 0 and worker < 56:
        sw = worker - 48
        gb = rank * b_local + sw
        cs, ss = ub_csl[gb], ub_ssl[gb]
        vsc = (
            T.if_then_else(((cs >= 0) and (cs > pad_slot_id) and (cs < pool_c)) or ((ss >= 0) and (ss > pad_slot_id) and (ss < pool_s)), T.int32(1), T.int32(0))
            if pool_c is not None else
            T.if_then_else((cs >= 0) or (ss >= 0), T.int32(1), T.int32(0))
        )
        if vsc != 0:
            q_sc = 24 * 224
            T.copy(local_sc[sw * 1344 : sw * 1344 + 1344], scratch_u8[:1344], l2_cache_ctrl="normal_fv")
            _m10_ev("MTE2_MTE3")
            sc_tgt = sc_base + ((sw // 4) * 8 + rank) * q_sc + (sw % 4) * 1344
            _push_8peers_u8(scratch_u8, 0, 1344, sc_tgt, p0, p1, p2, p3, p4, p5, p6, p7)
            _m10_ev("MTE3_MTE2")
@T.macro
def tp_ag_barrier_sub_m1010(rank, n_sub: int, sub_step: int, phase_rem: int, wake_fid: int, off_sig0_u32: int, aiv_id, slot, ep_u32, sym_u32, loc_u32, PeerPtrs, ub_sig):
    loc_base = off_sig0_u32 + slot * 2048 + 11 * 128
    rem_base = off_sig0_u32 + slot * 2048 + phase_rem * 128
    ep_loc = ep_u32 * T.uint32(8) + T.uint32(sub_step)
    if aiv_id < n_sub:
        ub_sig[0] = ep_loc
        T.ascend_set_flag("S_MTE3", 5); T.ascend_wait_flag("S_MTE3", 5)
        T.copy(ub_sig[:8], loc_u32[loc_base + aiv_id * 16 : loc_base + aiv_id * 16 + 8], l2_cache_ctrl="normal_lv")
        T.ascend_set_flag("MTE3_S", 5); T.ascend_wait_flag("MTE3_S", 5)
    if aiv_id == 0:
        for k in T.serial(1, n_sub):
            while loc_u32[loc_base + k * 16] < ep_loc:
                pass
        ub_sig[0] = ep_u32
        T.ascend_set_flag("S_MTE3", 5); T.ascend_wait_flag("S_MTE3", 5)
        for r in T.serial(8):
            if r == rank: loc_u32[rem_base + rank * 16] = ep_u32
            else: T.copy(ub_sig[:8], T.make_tensor_from_addr(PeerPtrs[r], (sym_u32,), "uint32")[rem_base + rank * 16 : rem_base + rank * 16 + 8], l2_cache_ctrl="notalloc_clean")
        T.ascend_set_flag("MTE3_S", 5); T.ascend_wait_flag("MTE3_S", 5)
        for r in T.serial(8):
            while loc_u32[rem_base + r * 16] < ep_u32:
                pass
        T.ascend_cross_core_set_flag(4, "PIPE_S", wake_fid)
@T.macro
def tp_rs_tile_pp_m10(
    Out, rs_recv2, rs_out2, rs_zero, wid, rank, t_start, n_tiles: int, n_workers: int,
    my_has_holes, b_local: int, pad_slot_id: int, ub_csl, ub_ssl, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7,
    s_tok: int = 6, off_sig0_u32: int = 0, slot=0, ep_u32=0, sym_u32: int = 0, loc_u32=None, PeerPtrs=None, ub_sig=None, ub_poll=None,
):
    t_elems = 16 * H_DIM
    chunk = t_elems // n_workers
    for it in T.serial(n_tiles + 1):
        if n_tiles > 1 and it < n_tiles:
            sl_w = it % 2
            if it >= 2: _wait_b2("V_MTE2", 0, sl_w)
            loc_e = (t_start + it) * t_elems + wid * chunk
            if ub_ssl[rank * 16 + loc_e // 43008] >= 0:
                src = slot_p_bf + ((t_start + it) * 8 + rank) * t_elems + wid * chunk
                T.copy(pb0[src : src + chunk], rs_recv2[sl_w, 0, :chunk], l2_cache_ctrl="normal_fv")
                for pi, pb in ((1, pb1), (2, pb2), (3, pb3), (4, pb4), (5, pb5), (6, pb6), (7, pb7)):
                    T.copy(pb[src : src + chunk], rs_recv2[sl_w, pi, :chunk], l2_cache_ctrl="notalloc_clean")
            _set_b2("MTE2_V", 0, sl_w)
            if n_tiles == 3 and it == 0:
                if wid < 8: _aiv_wait_aic(9); tp_push_barrier_8aiv(rank, 5, off_sig0_u32, wid, slot, ep_u32, sym_u32, loc_u32, PeerPtrs, ub_sig, ub_poll)
                aiv_sync_inter(7)
        if it >= 1:
            c = it - 1
            sl = c % 2
            dst = (t_start + c) * t_elems + wid * chunk
            if n_tiles == 1: T.ascend_wait_flag("MTE2_V", 6)
            else: _wait_b2("MTE2_V", 0, sl)
            if c >= 2: _wait_b2("MTE3_V", 0, sl)
            if ub_ssl[rank * 16 + dst // 43008] < 0:
                T.copy(rs_zero[:chunk], Out[dst : dst + chunk], l2_cache_ctrl="normal_lv")
            else:
                with T.SimdVF():
                    m32 = S_SIMD.pset(32, "PAT_ALL")
                    for bi in T.serial(chunk // 64):
                        o = bi * 64
                        s0v = S_SIMD.vadd(_m10_unpk_3d(rs_recv2, sl, 0, o, m32), _m10_unpk_3d(rs_recv2, sl, 1, o, m32), m32)
                        s1v = S_SIMD.vadd(_m10_unpk_3d(rs_recv2, sl, 2, o, m32), _m10_unpk_3d(rs_recv2, sl, 3, o, m32), m32)
                        s2v = S_SIMD.vadd(_m10_unpk_3d(rs_recv2, sl, 4, o, m32), _m10_unpk_3d(rs_recv2, sl, 5, o, m32), m32)
                        s3v = S_SIMD.vadd(_m10_unpk_3d(rs_recv2, sl, 6, o, m32), _m10_unpk_3d(rs_recv2, sl, 7, o, m32), m32)
                        tot = S_SIMD.vadd(S_SIMD.vadd(s0v, s1v, m32), S_SIMD.vadd(s2v, s3v, m32), m32)
                        S_SIMD.vsts(rs_out2[sl, o], S_SIMD.vcvt(tot, "bfloat16", m32, round="ROUND_R"), m32, "PK_B32")
                _set_b2("V_MTE3", 0, sl); _wait_b2("V_MTE3", 0, sl)
                T.copy(rs_out2[sl, :chunk], Out[dst : dst + chunk], l2_cache_ctrl="normal_lv")
            if c + 2 < n_tiles: _set_b2("V_MTE2", 0, sl); _set_b2("MTE3_V", 0, sl)
    _m10_ev("MTE3_V"); _m10_ev("V_MTE2"); T.ascend_pipe_barrier("PIPE_MTE3")
@T.macro
def _rs_ring4_pair_vf(rs_ring, s0: int, s1: int, rs_acc, rs_out, os, mode: int, chunk: int = 3584):
    with T.SimdVF():
        m32 = S_SIMD.pset(32, "PAT_ALL")
        for bi in T.serial(chunk // 128):
            o0, o1 = bi * 128, bi * 128 + 64
            a0 = S_SIMD.vadd(_m10_unpk_2d(rs_ring, s0, o0, m32), _m10_unpk_2d(rs_ring, s1, o0, m32), m32)
            a1 = S_SIMD.vadd(_m10_unpk_2d(rs_ring, s0, o1, m32), _m10_unpk_2d(rs_ring, s1, o1, m32), m32)
            if mode == 0: S_SIMD.vsts(rs_acc[o0], a0, m32, "NORM_B32"); S_SIMD.vsts(rs_acc[o1], a1, m32, "NORM_B32")
            elif mode == 1: S_SIMD.vsts(rs_acc[o0], S_SIMD.vadd(S_SIMD.vld(rs_acc[o0], "NORM"), a0, m32), m32, "NORM_B32"); S_SIMD.vsts(rs_acc[o1], S_SIMD.vadd(S_SIMD.vld(rs_acc[o1], "NORM"), a1, m32), m32, "NORM_B32")
            else: S_SIMD.vsts(rs_out[os, o0], S_SIMD.vcvt(S_SIMD.vadd(S_SIMD.vld(rs_acc[o0], "NORM"), a0, m32), "bfloat16", m32, round="ROUND_R"), m32, "PK_B32"); S_SIMD.vsts(rs_out[os, o1], S_SIMD.vcvt(S_SIMD.vadd(S_SIMD.vld(rs_acc[o1], "NORM"), a1, m32), "bfloat16", m32, round="ROUND_R"), m32, "PK_B32")
@T.macro
def _rs_ring4_src(ub_v, u_idx, rank, slot_p_bf, chunk: int = 3584):
    ups = 57344 // chunk
    s_l = ub_v[u_idx >> 4] if ups == 16 else u_idx // ups
    return slot_p_bf + ((s_l >> 1) * 8 + rank) * (16 * H_DIM) + (s_l & 1) * 57344 + ((u_idx & 15) if ups == 16 else (u_idx % ups)) * chunk
@T.macro
def _rs22_arrive(fid: int):
    T.ascend_pipe_barrier("PIPE_MTE3"); T.ascend_set_flag("S_MTE3", 5); T.ascend_wait_flag("S_MTE3", 5)
    T.ascend_sync_inter_arrive("PIPE_MTE3", fid)
@T.macro
def _rs22_wait(fid: int):
    T.ascend_sync_inter_wait("PIPE_S", fid)
    T.ascend_set_flag("S_MTE2", 5); T.ascend_wait_flag("S_MTE2", 5)
@T.macro
def tp_rs_ring4_comp_m10(Out, rs_ring, rs_acc, rs_out, rs_zero, ub_v, ub_h, ub_ssl, wid, rank, s_start: int, n_seqs: int, n_workers: int, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7, chunk: int = 3584, nv_full=0, ready_count=0):
    ups = 57344 // chunk
    tot_v = (s_start + n_seqs) * ups if n_workers == 56 else nv_full * 16
    if n_workers == 64 and wid >= ready_count: _rs22_wait(4)
    if wid < tot_v:
        cur = T.alloc_var("int32", init=wid + (s_start * ups if n_workers == 56 else 0)); u_st = T.alloc_var("int32", init=T.int32(0)); src_c = T.alloc_var("int32", init=_rs_ring4_src(ub_v, cur, rank, slot_p_bf, chunk))
        if n_workers == 56 or wid >= ready_count:
            T.copy(pb0[src_c : src_c + chunk], rs_ring[0, :chunk], l2_cache_ctrl="normal_fv"); T.ascend_set_flag("MTE2_V", 0)
            T.copy(pb1[src_c : src_c + chunk], rs_ring[1, :chunk], l2_cache_ctrl="notalloc_clean"); T.ascend_set_flag("MTE2_V", 1)
            T.copy(pb2[src_c : src_c + chunk], rs_ring[2, :chunk], l2_cache_ctrl="notalloc_clean"); T.ascend_set_flag("MTE2_V", 2)
        T.ascend_set_flag("V_MTE2", 3); T.ascend_set_flag("MTE3_V", 0); T.ascend_set_flag("MTE3_V", 1)
        while cur < tot_v:
            nxt = cur + n_workers; os = u_st & 1
            T.ascend_wait_flag("V_MTE2", 3); T.copy(pb3[src_c : src_c + chunk], rs_ring[3, :chunk], l2_cache_ctrl="notalloc_clean"); T.ascend_set_flag("MTE2_V", 3)
            T.ascend_wait_flag("MTE2_V", 0); T.ascend_wait_flag("MTE2_V", 1); _rs_ring4_pair_vf(rs_ring, 0, 1, rs_acc, rs_out, os, 0, chunk); T.ascend_set_flag("V_MTE2", 0); T.ascend_set_flag("V_MTE2", 1)
            for p_a, p_b, s_a, s_b, v_a, v_b in ((pb4, pb5, 0, 1, 2, 3), (pb6, pb7, 2, 3, 0, 1)):
                T.ascend_wait_flag("V_MTE2", s_a); T.copy(p_a[src_c : src_c + chunk], rs_ring[s_a, :chunk], l2_cache_ctrl="notalloc_clean"); T.ascend_set_flag("MTE2_V", s_a)
                T.ascend_wait_flag("V_MTE2", s_b); T.copy(p_b[src_c : src_c + chunk], rs_ring[s_b, :chunk], l2_cache_ctrl="notalloc_clean"); T.ascend_set_flag("MTE2_V", s_b)
                T.ascend_wait_flag("MTE2_V", v_a); T.ascend_wait_flag("MTE2_V", v_b); _rs_ring4_pair_vf(rs_ring, v_a, v_b, rs_acc, rs_out, os, 1, chunk); T.ascend_set_flag("V_MTE2", v_a); T.ascend_set_flag("V_MTE2", v_b)
            if n_workers == 64 and wid < ready_count and u_st == 0: _rs22_wait(4)
            src_n = T.alloc_var("int32", init=T.int32(0))
            if nxt < tot_v:
                src_n = _rs_ring4_src(ub_v, nxt, rank, slot_p_bf, chunk)
                T.ascend_wait_flag("V_MTE2", 0); T.copy(pb0[src_n : src_n + chunk], rs_ring[0, :chunk], l2_cache_ctrl="normal_fv"); T.ascend_set_flag("MTE2_V", 0)
                T.ascend_wait_flag("V_MTE2", 1); T.copy(pb1[src_n : src_n + chunk], rs_ring[1, :chunk], l2_cache_ctrl="notalloc_clean"); T.ascend_set_flag("MTE2_V", 1)
            T.ascend_wait_flag("MTE2_V", 2); T.ascend_wait_flag("MTE2_V", 3); _wait_b2("MTE3_V", 0, os); _rs_ring4_pair_vf(rs_ring, 2, 3, rs_acc, rs_out, os, 2, chunk); T.ascend_set_flag("V_MTE2", 2); T.ascend_set_flag("V_MTE2", 3)
            _set_b2("V_MTE3", 0, os); _wait_b2("V_MTE3", 0, os)
            dst_c = cur * chunk if n_workers == 56 else ub_v[cur >> 4] * 57344 + (cur & 15) * chunk
            if n_workers == 56 and ub_ssl[rank * 16 + cur // ups] < 0: T.copy(rs_zero[:chunk], Out[dst_c : dst_c + chunk], l2_cache_ctrl="normal_lv")
            else: T.copy(rs_out[os, :chunk], Out[dst_c : dst_c + chunk], l2_cache_ctrl="normal_lv")
            _set_b2("MTE3_V", 0, os)
            if nxt < tot_v: T.ascend_wait_flag("V_MTE2", 2); T.copy(pb2[src_n : src_n + chunk], rs_ring[2, :chunk], l2_cache_ctrl="notalloc_clean"); T.ascend_set_flag("MTE2_V", 2)
            cur = nxt; src_c = src_n; u_st = u_st + 1
        for sl in T.Unroll(4, explicit=True): T.ascend_wait_flag("V_MTE2", sl)
        T.ascend_wait_flag("MTE3_V", 0); T.ascend_wait_flag("MTE3_V", 1)
    T.ascend_pipe_barrier("PIPE_MTE3")
@T.macro
def _reduce_early(rs_recv,rs_out):
    with T.SimdVF():
        m32 = S_SIMD.pset(32, "PAT_ALL")
        for bi in T.serial(32):
            o = bi * 64
            a = S_SIMD.vadd(_m10_unpk_2d(rs_recv, 0, o, m32), _m10_unpk_2d(rs_recv, 1, o, m32), m32)
            b = S_SIMD.vadd(_m10_unpk_2d(rs_recv, 2, o, m32), _m10_unpk_2d(rs_recv, 3, o, m32), m32)
            c = S_SIMD.vadd(_m10_unpk_2d(rs_recv, 4, o, m32), _m10_unpk_2d(rs_recv, 5, o, m32), m32)
            d = S_SIMD.vadd(_m10_unpk_2d(rs_recv, 6, o, m32), _m10_unpk_2d(rs_recv, 7, o, m32), m32)
            S_SIMD.vsts(rs_out[0, o], S_SIMD.vcvt(S_SIMD.vadd(S_SIMD.vadd(S_SIMD.vadd(a,b,m32),c,m32),d,m32), "bfloat16", m32, round="ROUND_R"), m32, "PK_B32")
@T.macro
def _rs24_poll(rank, ph: int, off_sig0_u32: int, aiv_id, slot, ep_u32, loc_u32):
    if aiv_id < 8 and aiv_id != rank:
        while loc_u32[off_sig0_u32 + slot * 2048 + ph * 128 + aiv_id * 16] < ep_u32: pass
@T.macro
def _early_m14(rank, off_sig0_u32: int, aiv_id, slot, ep_u32, loc_u32, dest, more, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7, second: bool = False, first_phase: int = 7):
    if second:
        _rs24_poll(rank, 6, off_sig0_u32, aiv_id, slot, ep_u32, loc_u32)
        aiv_sync_inter(7)
        if aiv_id >= 8:
            src2 = slot_p_bf + (rank + 8) * (16*H_DIM) + (aiv_id-8) * 2048
            T.copy(pb0[src2 : src2 + 2048], more[0, :2048], l2_cache_ctrl="normal_fv")
            for pp, idx in ((pb1,1),(pb2,2),(pb3,3),(pb4,4),(pb5,5),(pb6,6),(pb7,7)):
                T.copy(pp[src2:src2+2048], more[idx,:2048], l2_cache_ctrl="notalloc_clean")
            T.ascend_set_flag("MTE2_V", 7)
    else:
        if first_phase == 7: _rs24_poll(rank, 7, off_sig0_u32, aiv_id, slot, ep_u32, loc_u32)
        else: tp_poll_only_8aiv(first_phase, off_sig0_u32, aiv_id, slot, ep_u32, loc_u32)
        aiv_sync_inter(5)
        if aiv_id >= 8:
            src = slot_p_bf + rank * (16*H_DIM) + (aiv_id-8) * 2048
            T.copy(pb0[src : src + 2048], dest[0, :2048], l2_cache_ctrl="normal_fv")
            for pp, idx in ((pb1,1),(pb2,2),(pb3,3),(pb4,4),(pb5,5),(pb6,6),(pb7,7)):
                T.copy(pp[src:src+2048], dest[idx,:2048], l2_cache_ctrl="notalloc_clean")
            T.ascend_set_flag("MTE2_V", 6)
@T.macro
def _aiv_stagecd_core_m10(
    WsGate, WsUW3h, RawV, cd_gate_b, cd_uw_3h, cd_v, ub_lcoef, ub_rawv, ub_normw, cd_q_b, cd_w,
    seq_s, rsl, row0, b_start, h0_col, h0_sc, rv_base, z0, n_bundles: int, heads_per_aiv: int,
    scale_val, rms_norm_eps, scale_alg, persist_rawv: bool,
    do_split_bar: bool = False, is_last_h=0, aiv_id=0, rank=0, off_sig0_u32: int = 0, slot=0, ep_u32=0, sym_u32: int = 0, loc_u32=None, PeerPtrs=None, ub_sig=None,
    WsDecay=None, S_tok: int = 6, split_fid: int = 12, preloaded_gate: bool = False, early=None, more=None, slot_p_bf=0, pb0=None, pb1=None, pb2=None, pb3=None, pb4=None, pb5=None, pb6=None, pb7=None, pre6: bool = False,
    WsKQ_inv=None, cd_inv=None,
):
    if WsKQ_inv is not None and cd_inv is not None:
        T.copy(WsKQ_inv[seq_s, h0_sc : h0_sc + heads_per_aiv, :], cd_inv[0:heads_per_aiv, :], l2_cache_ctrl="normal_fv")
    if not preloaded_gate: T.copy(WsGate[row0 : row0 + S_tok, h0_col : h0_col + heads_per_aiv * HEAD_DIM], cd_gate_b[:, :], l2_cache_ctrl="normal_fv")
    T.copy(WsUW3h[seq_s, b_start, :, :], cd_uw_3h[0, :, :], l2_cache_ctrl="normal_fv")
    if not persist_rawv:
        if rsl >= 0: T.copy(RawV[rsl, h0_sc, 0:S_tok, :], cd_v[0, :, :], l2_cache_ctrl="normal_fv")
        else: T.copy(WsDecay[row0 : row0 + S_tok, h0_sc * HEAD_DIM : (h0_sc + 1) * HEAD_DIM], cd_v[0, :, :], l2_cache_ctrl="normal_fv")
    T.ascend_set_flag("MTE2_V", 2)
    if not persist_rawv: T.ascend_set_flag("MTE2_V", 0)
    for lhd in T.serial(heads_per_aiv + z0):
        bi, side = lhd // 3, lhd % 3
        hd, bsl, bnxt, vsl, vnxt = h0_sc + lhd, bi & 1, (bi & 1) ^ 1, lhd & 1, (lhd & 1) ^ 1
        if side == 0:
            _wait_b2("MTE2_V", 2, bsl)
            if bi + 1 < n_bundles:
                if bi >= 1: _wait_b2("V_MTE2", 2, bnxt)
                if preloaded_gate and bi + 1 == 2:
                    if is_last_h == 0: _aiv_wait_aic(4)
                    else: _aiv_wait_aic(5)
                T.copy(WsUW3h[seq_s, b_start + bi + 1, :, :], cd_uw_3h[bnxt, :, :], l2_cache_ctrl="normal_fv")
                _set_b2("MTE2_V", 2, bnxt)
        if S_tok == 8 and do_split_bar and is_last_h != 0 and lhd == 3 and aiv_id < 8:
            _aiv_wait_aic(12); tp_push_sig_only_8aiv(rank, 7, off_sig0_u32, aiv_id, slot, ep_u32, sym_u32, loc_u32, PeerPtrs, ub_sig)
        if do_split_bar and is_last_h != 0 and lhd == (8 if S_tok == 8 else 7) and aiv_id < 8:
            _aiv_wait_aic(split_fid); tp_push_sig_only_8aiv(rank, (6 if S_tok == 8 else 8), off_sig0_u32, aiv_id, slot, ep_u32, sym_u32, loc_u32, PeerPtrs, ub_sig)
        if pre6 and is_last_h != 0 and lhd == 7: _early_m14(rank, off_sig0_u32, aiv_id, slot, ep_u32, loc_u32, early, early, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7, first_phase=8)
        if S_tok == 8 and do_split_bar and early is not None and is_last_h != 0 and lhd == 4: _early_m14(rank, off_sig0_u32, aiv_id, slot, ep_u32, loc_u32, early, more, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7)
        if S_tok == 8 and do_split_bar and early is not None and is_last_h != 0 and lhd == 9: _early_m14(rank, off_sig0_u32, aiv_id, slot, ep_u32, loc_u32, early, more, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7, second=True)
        rv_i = rv_base + lhd
        if persist_rawv:
            vf_stage_cd_m10(cd_uw_3h, ub_lcoef, ub_rawv, cd_gate_b, ub_normw, cd_q_b, cd_w, scale_val, rms_norm_eps, scale_alg, bsl, rv_i, side, lhd, rv_i * S_tok, S_tok=S_tok, cd_inv=cd_inv)
        else:
            _wait_b2("MTE2_V", 0, vsl)
            if lhd + 1 < heads_per_aiv:
                if lhd >= 1: _wait_b2("V_MTE2", 0, vnxt)
                if rsl >= 0: T.copy(RawV[rsl, hd + 1, 0:S_tok, :], cd_v[vnxt, :, :], l2_cache_ctrl="normal_fv")
                else: T.copy(WsDecay[row0 : row0 + S_tok, (hd + 1) * HEAD_DIM : (hd + 2) * HEAD_DIM], cd_v[vnxt, :, :], l2_cache_ctrl="normal_fv")
                _set_b2("MTE2_V", 0, vnxt)
            vf_stage_cd_m10(cd_uw_3h, ub_lcoef, cd_v, cd_gate_b, ub_normw, cd_q_b, cd_w, scale_val, rms_norm_eps, scale_alg, bsl, vsl, side, lhd, rv_i * S_tok, S_tok=S_tok, cd_inv=cd_inv)
            if lhd + 2 < heads_per_aiv: _set_b2("V_MTE2", 0, vsl)
        if side == 2 and bi + 2 < n_bundles: _set_b2("V_MTE2", 2, bsl)
    _m10_ev("V_MTE3")
@T.macro
def _aiv_store_yg_rc4_m10(src_q, src_w, WsYgFP8, WsYgSc, ob, b_local: int):
    r_ob, ls_ob = ob // b_local, ob % b_local
    lr0 = ls_ob * 6; t0, it0 = lr0 // 16, lr0 % 16; o_row0 = (t0 * 8 + r_ob) * 16 + it0; o_row1 = ((t0 + 1) * 8 + r_ob) * 16
    if it0 <= 10:
        T.copy(src_q[0:6, :], WsYgFP8[o_row0 : o_row0 + 6, :], l2_cache_ctrl="normal_lv"); T.copy(src_w[0:6, :], WsYgSc[o_row0 : o_row0 + 6, :], l2_cache_ctrl="normal_lv")
    elif it0 == 12:
        T.copy(src_q[0:4, :], WsYgFP8[o_row0 : o_row0 + 4, :], l2_cache_ctrl="normal_lv"); T.copy(src_w[0:4, :], WsYgSc[o_row0 : o_row0 + 4, :], l2_cache_ctrl="normal_lv")
        T.copy(src_q[4:6, :], WsYgFP8[o_row1 : o_row1 + 2, :], l2_cache_ctrl="normal_lv"); T.copy(src_w[4:6, :], WsYgSc[o_row1 : o_row1 + 2, :], l2_cache_ctrl="normal_lv")
    else:
        T.copy(src_q[0:2, :], WsYgFP8[o_row0 : o_row0 + 2, :], l2_cache_ctrl="normal_lv"); T.copy(src_w[0:2, :], WsYgSc[o_row0 : o_row0 + 2, :], l2_cache_ctrl="normal_lv")
        T.copy(src_q[2:6, :], WsYgFP8[o_row1 : o_row1 + 4, :], l2_cache_ctrl="normal_lv"); T.copy(src_w[2:6, :], WsYgSc[o_row1 : o_row1 + 4, :], l2_cache_ctrl="normal_lv")
@T.macro
def _rs_load8_reduce_m10(Out, rs_recv, rs_out, dst, s0, stripe: int, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7):
    T.copy(pb0[s0 : s0 + stripe], rs_recv[0, :stripe], l2_cache_ctrl="normal_fv")
    for pi, pb in ((1, pb1), (2, pb2), (3, pb3), (4, pb4), (5, pb5), (6, pb6), (7, pb7)):
        T.copy(pb[s0 : s0 + stripe], rs_recv[pi, :stripe], l2_cache_ctrl="notalloc_keep")
    _m10_ev("MTE2_V")
    with T.SimdVF():
        m32 = S_SIMD.pset(32, "PAT_ALL")
        for bi in T.serial(stripe // 64):
            o = bi * 64
            s0v = S_SIMD.vadd(_m10_unpk_2d(rs_recv, 0, o, m32), _m10_unpk_2d(rs_recv, 1, o, m32), m32)
            s1v = S_SIMD.vadd(_m10_unpk_2d(rs_recv, 2, o, m32), _m10_unpk_2d(rs_recv, 3, o, m32), m32)
            s2v = S_SIMD.vadd(_m10_unpk_2d(rs_recv, 4, o, m32), _m10_unpk_2d(rs_recv, 5, o, m32), m32)
            s3v = S_SIMD.vadd(_m10_unpk_2d(rs_recv, 6, o, m32), _m10_unpk_2d(rs_recv, 7, o, m32), m32)
            S_SIMD.vsts(rs_out[o], S_SIMD.vcvt(S_SIMD.vadd(S_SIMD.vadd(s0v, s1v, m32), S_SIMD.vadd(s2v, s3v, m32), m32), "bfloat16", m32, round="ROUND_R"), m32, "PK_B32")
    _m10_ev("V_MTE3")
    T.copy(rs_out[:stripe], Out[dst : dst + stripe], l2_cache_ctrl="notalloc_clean")
    _m10_ev("MTE3_V"); _m10_ev("V_MTE2")
@T.macro
def tp_rs_quarter_56_m10(
    Out, rs_recv, rs_out, rs_zero, rs_wid, rank, q, my_has_holes, b_local: int, pad_slot_id: int,
    ub_csl, ub_ssl, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7,
):
    q_elems, stripe = 24 * H_DIM, 3072
    row_off = rs_wid * stripe
    dst = q * q_elems + row_off
    is_h = T.alloc_var("int32", init=T.int32(0))
    if my_has_holes != 0:
        gb = rank * b_local + q * 4 + (rs_wid // 14)
        is_h = T.if_then_else(ub_ssl[gb] < 0, T.int32(1), T.int32(0))
    if is_h != 0: T.copy(rs_zero[:stripe], Out[dst : dst + stripe], l2_cache_ctrl="notalloc_clean")
    else: _rs_load8_reduce_m10(Out, rs_recv, rs_out, dst, slot_p_bf + (q * 8 + rank) * q_elems + row_off, stripe, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7)
@T.macro
def aiv_quant_bf16_local_m10(X_bf16, WsX, WsSc, scratch_bf16, scratch_u8, aiv_id, M_rows: int, alg):
    rows = T.view(scratch_bf16, (128, 128), dtype="bfloat16")
    q_u = T.make_tensor_from_addr(T.access_ptr(scratch_u8[14336], "rw", extent=7168), (56, 128), "float8_e4m3fn", storage_scope="shared")
    sc_u = T.make_tensor_from_addr(T.access_ptr(scratch_u8[21504], "rw", extent=224), (56,), "uint32", storage_scope="shared")
    q_1d = T.make_tensor_from_addr(T.access_ptr(scratch_u8[14336], "rw", extent=7168), (7168,), "float8_e4m3fn", storage_scope="shared")
    sc_u16 = T.make_tensor_from_addr(T.access_ptr(scratch_u8[21504], "rw", extent=224), (112,), "uint16", storage_scope="shared")
    for r in T.serial(aiv_id, M_rows, NUM_AIV):
        T.copy(X_bf16[r * H_DIM : (r + 1) * H_DIM], scratch_bf16[:H_DIM], l2_cache_ctrl="normal_fv")
        _m10_ev("MTE2_V")
        vf_quant_bf16_rows_m10(rows, q_u, sc_u, alg, 56)
        _m10_ev("V_MTE3")
        T.copy(q_1d[:], WsX[r, :], l2_cache_ctrl="normal_lv")
        T.copy(sc_u16[:], WsSc[r, :], l2_cache_ctrl="normal_lv")
        _m10_ev("MTE3_MTE2")
@T.macro
def aiv_copy_fp8_local_m10(X_loc, SC_loc, WsX, WsSc, scratch_u8, aiv_id, M_rows, M_alloc_sym):
    ws_x_u8 = T.view(WsX, shape=(M_alloc_sym, H_DIM), dtype="uint8")
    ws_sc_u8 = T.view(WsSc, shape=(M_alloc_sym, 224), dtype="uint8")
    for r in T.serial(aiv_id, M_rows, NUM_AIV):
        T.copy(X_loc[r * H_DIM : (r + 1) * H_DIM], scratch_u8[:H_DIM], l2_cache_ctrl="normal_fv")
        T.copy(SC_loc[r * 224 : (r + 1) * 224], scratch_u8[H_DIM : H_DIM + 224], l2_cache_ctrl="normal_fv")
        _m10_ev("MTE2_MTE3")
        T.copy(scratch_u8[:H_DIM], ws_x_u8[r, :], l2_cache_ctrl="normal_lv")
        T.copy(scratch_u8[H_DIM : H_DIM + 224], ws_sc_u8[r, :], l2_cache_ctrl="normal_lv")
        _m10_ev("MTE3_MTE2")
@T.macro
def cube_m10_cubeh0_dyn(
    RecState4d, WsKQ_3h, WsUW_3h, SsmSlots, banks, sf, a0, b0, acc, bx, B_rt, pad_slot_id, pool_s,
    W_o, SW_o, split, stripes: int, prefetch_state, *, weight_nd: bool = True, wo_l2: str = "notalloc_clean", wait_start_fid: int = 4, WsKQ_lo_3h=None,
):
    wo_pre = T.make_tensor_from_addr(T.access_ptr(banks[0, 0, 0], "rw", extent=O_BN * 1024), (O_BN, 1024), "float8_e4m3fn", storage_scope="shared.l1")
    wo_pre_nz = T.view(wo_pre, (32, O_BN, 32), dtype="uint8")
    swo_pre = T.make_tensor_from_addr(T.access_ptr(banks[28, 0, 0], "rw", extent=O_BN * 32 * 2), (O_BN, 32), "uint16", storage_scope="shared.l1")
    packed_h = T.make_tensor_from_addr(T.access_ptr(banks[15, 0, 0], "rw", extent=2 * 384 * 128 * 2), (2, 384, 128), RecState4d.dtype, storage_scope="shared.l1")
    kq_l1 = T.make_tensor_from_addr(T.access_ptr(sf[0, 0], "rw", extent=2 * 48 * 128 * 2), (2, 48, 128), RecState4d.dtype, storage_scope="shared.l1")
    h_a = T.make_tensor_from_addr(T.access_ptr(a0[0, 0, 0], "rw", extent=2 * 4096), (2, 16, 128), RecState4d.dtype, storage_scope="shared.l0a")
    h_b = T.make_tensor_from_addr(T.access_ptr(b0[0, 0, 0], "rw", extent=2 * 32768), (2, 128, 128), RecState4d.dtype, storage_scope="shared.l0b")
    h0_acc = T.make_tensor_from_addr(T.access_ptr(acc[0, 0], "rw", extent=6 * 16 * 128), (6, 16, 128), "float32", storage_scope="shared.l0c")
    triples = T.view(h0_acc, (2, 16, 384))
    _hl = {
        packed_h: make_ascend_major_k_layout(packed_h), kq_l1: make_ascend_major_k_layout(kq_l1),
        h0_acc: make_ascend_l0c_layout(h0_acc), triples: make_ascend_l0c_layout(triples),
        swo_pre: make_ascend_sf_layout(swo_pre),
    }
    if weight_nd: _hl[wo_pre] = make_ascend_major_k_layout(wo_pre)
    else: _hl[wo_pre_nz] = make_ascend_major_k_layout(wo_pre_nz)
    T.annotate_layout(_hl)
    T.copy(SW_o[bx * O_BN : (bx + 1) * O_BN, :], swo_pre[:, :24], l2_cache_ctrl=wo_l2)
    for ki in T.Unroll(4, explicit=True):
        if weight_nd: T.copy(W_o[bx * O_BN : (bx + 1) * O_BN, ki * 256 : (ki + 1) * 256], wo_pre[:, ki * 256 : (ki + 1) * 256], l2_cache_ctrl=wo_l2)
        else: T.copy(W_o[ki * 8 : (ki + 1) * 8, bx * O_BN : (bx + 1) * O_BN, :], wo_pre_nz[ki * 8 : (ki + 1) * 8, :, :], l2_cache_ctrl=wo_l2)
    if prefetch_state:
        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 14)
        first_sl = T.Cast("int64", SsmSlots[bx // 4])
        if first_sl >= T.int64(0) and first_sl > T.Cast("int64", pad_slot_id) and first_sl < T.Cast("int64", pool_s): T.copy(RecState4d[first_sl, bx % 4, :, :], packed_h[0, :, :], l2_cache_ctrl="notalloc_clean")
    if split: _m10_wait_pair("PIPE_MTE2", 5)
    else: _m10_wait_pair("PIPE_MTE2", wait_start_fid)
    total_it = B_rt * 4
    n_it = T.if_then_else(bx < total_it, (total_it - 1 - bx) // 32 + 1, T.int32(0))
    if n_it > 0:
        T.ascend_set_flag("MTE1_MTE2", 0); T.ascend_set_flag("MTE1_MTE2", 1)
        T.ascend_set_flag("M_MTE1", 0); T.ascend_set_flag("M_MTE1", 1)
        T.ascend_set_flag("FIX_M", 0); T.ascend_set_flag("FIX_M", 1)
        for step in T.serial(n_it + 1):
            if step < n_it:
                if split and step * 16 == B_rt: _m10_wait_pair("PIPE_MTE2", wait_start_fid)
                it = bx + step * 32
                seq_i, b_id = it // 4, it % 4
                sl_id = T.Cast("int64", SsmSlots[((seq_i // (B_rt // 8 // 2)) % 8 * (B_rt // 8) + (seq_i // (B_rt // 2)) * (B_rt // 8 // 2) + seq_i % (B_rt // 8 // 2))] if stripes > 1 else SsmSlots[seq_i])
                if sl_id >= T.int64(0) and sl_id > T.Cast("int64", pad_slot_id) and sl_id < T.Cast("int64", pool_s):
                    st = step % 2
                    _wait_b2("MTE1_MTE2", 0, st)
                    if not prefetch_state: T.copy(RecState4d[sl_id, b_id, :, :], packed_h[st, :, :], l2_cache_ctrl="notalloc_clean")
                    T.copy(WsKQ_3h[seq_i, b_id, :, :], kq_l1[st, :, :], l2_cache_ctrl="notalloc_clean")
                    _set_b2("MTE2_MTE1", 0, st)
            if step >= 1:
                loc = step - 1
                it_c = bx + loc * 32
                seq_c, b_c = it_c // 4, it_c % 4
                sl_c = T.Cast("int64", SsmSlots[((seq_c // (B_rt // 8 // 2)) % 8 * (B_rt // 8) + (seq_c // (B_rt // 2)) * (B_rt // 8 // 2) + seq_c % (B_rt // 8 // 2))] if stripes > 1 else SsmSlots[seq_c])
                if sl_c >= T.int64(0) and sl_c > T.Cast("int64", pad_slot_id) and sl_c < T.Cast("int64", pool_s):
                    sc = loc % 2
                    _wait_b2("MTE2_MTE1", 0, sc)
                    _wait_b2("FIX_M", 0, sc)
                    for side in T.serial(3):
                        bk = (loc + side) % 2
                        _wait_b2("M_MTE1", 0, bk)
                        T.copy(packed_h[sc, side * 128 : side * 128 + 128, :], h_b[bk, :, :])
                        T.copy(kq_l1[sc, side * 16 : side * 16 + 16, :], h_a[bk, :, :])
                        _set_b2("MTE1_M", 0, bk); _wait_b2("MTE1_M", 0, bk)
                        T.gemm(h_a[bk, :, :], h_b[bk, :, :], h0_acc[sc * 3 + side, :, :], transpose_B=True, clear_accum=True)
                        _set_b2("M_MTE1", 0, bk)
                    if WsKQ_lo_3h is not None:
                        T.ascend_set_flag("MTE1_MTE2", 4); T.ascend_wait_flag("MTE1_MTE2", 4)
                        T.copy(WsKQ_lo_3h[seq_c, b_c, :, :], kq_l1[sc, :, :], l2_cache_ctrl="notalloc_clean")
                        T.ascend_set_flag("MTE2_MTE1", 4); T.ascend_wait_flag("MTE2_MTE1", 4)
                        for side in T.serial(3):
                            bk = (loc + side) % 2
                            _wait_b2("M_MTE1", 0, bk)
                            T.copy(packed_h[sc, side * 128 : side * 128 + 128, :], h_b[bk, :, :])
                            T.copy(kq_l1[sc, side * 16 : side * 16 + 16, :], h_a[bk, :, :])
                            _set_b2("MTE1_M", 0, bk); _wait_b2("MTE1_M", 0, bk)
                            T.gemm(h_a[bk, :, :], h_b[bk, :, :], h0_acc[sc * 3 + side, :, :], transpose_B=True, clear_accum=False)
                            _set_b2("M_MTE1", 0, bk)
                    _set_b2("MTE1_MTE2", 0, sc)
                    _set_b2("M_FIX", 0, sc); _wait_b2("M_FIX", 0, sc)
                    T.copy(triples[sc, :, :], WsUW_3h[seq_c, b_c, :, :], l2_cache_ctrl="normal_lv")
                    _set_b2("FIX_M", 0, sc)
                if stripes > 1 and step * 32 == B_rt: T.ascend_cross_core_set_flag(4, "PIPE_FIX", 2); T.ascend_cross_core_set_flag(4, "PIPE_FIX", 18)
                if stripes > 1 and step * 32 == B_rt * 3: T.ascend_cross_core_set_flag(4, "PIPE_FIX", 3); T.ascend_cross_core_set_flag(4, "PIPE_FIX", 19)
                if stripes > 1 and step * 16 == B_rt: T.ascend_cross_core_set_flag(4, "PIPE_FIX", 6); T.ascend_cross_core_set_flag(4, "PIPE_FIX", 22)
                elif split and step * 16 == B_rt: _aic_barrier_and_wake_aiv(6, 5)
        T.ascend_wait_flag("MTE1_MTE2", 0); T.ascend_wait_flag("MTE1_MTE2", 1)
        T.ascend_wait_flag("M_MTE1", 0); T.ascend_wait_flag("M_MTE1", 1)
        T.ascend_wait_flag("FIX_M", 0); T.ascend_wait_flag("FIX_M", 1)
    _m10_ev("MTE2_MTE1")
    _m10_ev("FIX_M")
@T.macro
def cube_m10_oproj_dyn(
    WsYgFP8, WsYgSc, W_o, SW_o, Out3d, TailPP, s_slot, banks, sf, a0, b0, sa0, sb0, acc, bx,
    M_rt, M_alloc_sym, split, stripes: int = 1, *, weight_nd: bool = True, w_l2: str = "notalloc_clean", out_l2: str = "normal_lv", wait_fid: int = 8,
):
    o_lhs = T.make_tensor_from_addr(T.access_ptr(banks[21, 0, 0], "rw", extent=2 * 128 * M10_KT), (2, 128, M10_KT), "float8_e4m3fn", storage_scope="shared.l1")
    o_weight = T.make_tensor_from_addr(T.access_ptr(banks[0, 0, 0], "rw", extent=O_BN * P_DIM), (O_BN, P_DIM), "float8_e4m3fn", storage_scope="shared.l1")
    o_weight_nz = T.view(o_weight, (48, O_BN, 32), dtype="uint8")
    o_scales = T.make_tensor_from_addr(T.access_ptr(banks[28, 0, 0], "rw", extent=O_BN * 32 * 2), (O_BN, 32), "uint16", storage_scope="shared.l1")
    o_acc = T.make_tensor_from_addr(T.access_ptr(acc[0, 0], "rw", extent=2 * 128 * O_BN), (2, 128, O_BN), "float32", storage_scope="shared.l0c")
    _ol = {
        o_lhs: make_ascend_major_k_layout(o_lhs), o_weight: make_ascend_major_k_layout(o_weight),
        o_scales: make_ascend_sf_layout(o_scales), o_acc: make_ascend_l0c_layout(o_acc),
    }
    if not weight_nd: _ol[o_weight_nz] = make_ascend_major_k_layout(o_weight_nz)
    T.annotate_layout(_ol)
    if weight_nd:
        T.copy(W_o[bx * O_BN : (bx + 1) * O_BN, 1024:1280], o_weight[:, 1024:1280], l2_cache_ctrl=w_l2)
        T.copy(W_o[bx * O_BN : (bx + 1) * O_BN, 1280:1536], o_weight[:, 1280:1536], l2_cache_ctrl=w_l2)
    else:
        T.copy(W_o[32:40, bx * O_BN : (bx + 1) * O_BN, :], o_weight_nz[32:40, :, :], l2_cache_ctrl=w_l2)
        T.copy(W_o[40:48, bx * O_BN : (bx + 1) * O_BN, :], o_weight_nz[40:48, :, :], l2_cache_ctrl=w_l2)
    T.ascend_set_flag("MTE2_MTE1", 5)
    if split: _m10_wait_pair("PIPE_MTE2", 9)
    else: _m10_wait_pair("PIPE_MTE2", wait_fid)
    n_tiles = (M_rt + 127) // 128
    _m10_acq(2)
    T.ascend_set_flag("FIX_M", 0); T.ascend_set_flag("FIX_M", 1)
    for j in T.serial(n_tiles * 6 + 1):
        if j < n_tiles * 6:
            if split and j == n_tiles * 3: _m10_wait_pair("PIPE_MTE2", wait_fid)
            ob, jk = j // 6, j % 6
            r0 = T.min(ob * 128, M_alloc_sym - 128)
            T.ascend_wait_flag("MTE1_MTE2", j % 2)
            T.copy(WsYgFP8[r0 : r0 + 128, jk * 256 : (jk + 1) * 256], o_lhs[j % 2, :, :], l2_cache_ctrl="normal_fv")
            if jk == 0: T.copy(WsYgSc[r0 : r0 + 128, :], sf[:128, (ob % 2) * 32 : (ob % 2) * 32 + 24], l2_cache_ctrl="normal_fv")
            T.ascend_set_flag("MTE2_MTE1", j % 2)
        if j >= 1:
            tid = j - 1
            or_q, tk = tid // 6, tid % 6
            if tid == 4: T.ascend_wait_flag("MTE2_MTE1", 5)
            T.ascend_wait_flag("MTE2_MTE1", tid % 2)
            oc_sl = or_q % 2
            if tk == 0: _wait_b2("FIX_M", 0, oc_sl)
            for frag in T.serial(2):
                ii = tk * 2 + frag
                at = oc_sl * 32 + ii * 2
                _wait_b2("M_MTE1", 0, ii % 2)
                T.copy(o_lhs[tid % 2, :, frag * 128 : (frag + 1) * 128], a0[ii % 2, :128, :])
                T.copy(sf[:128, at : at + 2], sa0[ii % 2, :128, :])
                T.copy(o_weight[:, ii * 128 : (ii + 1) * 128], b0[ii % 2, :O_BN, :])
                T.copy(o_scales[:, ii * 2 : ii * 2 + 2], sb0[ii % 2, :O_BN, :])
                _set_b2("MTE1_M", 0, ii % 2); _wait_b2("MTE1_M", 0, ii % 2)
                T.gemm_blockscaled(a0[ii % 2, :128, :], b0[ii % 2, :O_BN, :], o_acc[oc_sl, :, :], sa0[ii % 2, :128, :], sb0[ii % 2, :O_BN, :], transpose_B=True, clear_accum=(ii == 0), unit_flag_ctrl=T.Select(ii == 11, 3, 2))
                _set_b2("M_MTE1", 0, ii % 2)
            T.ascend_set_flag("MTE1_MTE2", tid % 2)
            if tk == 5:
                if or_q * 128 + 128 <= M_rt:
                    r_fix = T.min(or_q * 128, M_alloc_sym - 128)
                    T.copy(o_acc[oc_sl, :, :], Out3d[s_slot, r_fix : r_fix + 128, bx * O_BN : (bx + 1) * O_BN], unit_flag_ctrl=3, l2_cache_ctrl=out_l2)
                else:
                    T.copy(o_acc[oc_sl, :, :], TailPP[:, bx * O_BN : (bx + 1) * O_BN], unit_flag_ctrl=3, l2_cache_ctrl="normal_lv")
                _set_b2("FIX_M", 0, oc_sl)
                if stripes > 1 and (or_q + 1) % 2 == 0 and or_q < 3: _aic_barrier_and_wake_aiv(7, 7)
    T.ascend_wait_flag("FIX_M", 0); T.ascend_wait_flag("FIX_M", 1)
    _m10_drain(2)
@T.macro
def vf_stage_a_dyn_m10(sa_cs_3h, sa_qkv_3h, sa_dec_3h, sa_beta, filters, log_a, dt_bias, sa_acts, sa_g, sa_b, sa_kq, sa_qknorm, sa_ki, sa_am, cache_v, ci, side, sl, head, s_c, lower_bound, seq_const: int = 0, sa_kq_lo=None, sa_inv=None):
    fbase, scol = side * 12, side * HEAD_DIM
    for p in T.serial(2):
        with T.SimdVF():
            m32, m1 = S_SIMD.pset(32, "PAT_ALL"), S_SIMD.pset(32, "PAT_VL1")
            one = S_SIMD.vdup(T.float32(1.0), "float32")
            w0_l, w1_l = _m10_unpk_2d(filters, fbase + p * 4 + 0, 0, m32), _m10_unpk_2d(filters, fbase + p * 4 + 1, 0, m32)
            w2_l, w3_l = _m10_unpk_2d(filters, fbase + p * 4 + 2, 0, m32), _m10_unpk_2d(filters, fbase + p * 4 + 3, 0, m32)
            w0_h, w1_h = _m10_unpk_2d(filters, fbase + p * 4 + 0, 64, m32), _m10_unpk_2d(filters, fbase + p * 4 + 1, 64, m32)
            w2_h, w3_h = _m10_unpk_2d(filters, fbase + p * 4 + 2, 64, m32), _m10_unpk_2d(filters, fbase + p * 4 + 3, 64, m32)
            xl, xh = S_SIMD.alloc_local(3, "float32"), S_SIMD.alloc_local(3, "float32")
            for i in T.Unroll(3, explicit=True):
                xl[i] = _m10_unpk_3d(sa_cs_3h, p, i, scol, m32)
                xh[i] = _m10_unpk_3d(sa_cs_3h, p, i, scol + 64, m32)
            nb = (1 - p) * 8
            for t in (T.Unroll(seq_const, explicit=True) if seq_const else T.serial(s_c)):
                nwl, nwh = _m10_unpk_3d(sa_qkv_3h, p, t, scol, m32), _m10_unpk_3d(sa_qkv_3h, p, t, scol + 64, m32)
                fl = S_SIMD.vadd(_m10_fma(xl[1], w1_l, S_SIMD.vmul(xl[0], w0_l, m32), m32), _m10_fma(nwl, w3_l, S_SIMD.vmul(xl[2], w2_l, m32), m32), m32)
                fh = S_SIMD.vadd(_m10_fma(xh[1], w1_h, S_SIMD.vmul(xh[0], w0_h, m32), m32), _m10_fma(nwh, w3_h, S_SIMD.vmul(xh[2], w2_h, m32), m32), m32)
                xl[0] = xl[1]; xl[1] = xl[2]; xl[2] = nwl; xh[0] = xh[1]; xh[1] = xh[2]; xh[2] = nwh
                sl_f = S_SIMD.vdiv(fl, S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vneg(fl, m32), m32), m32), m32, precision="ftz_true")
                sh_f = S_SIMD.vdiv(fh, S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vneg(fh, m32), m32), m32), m32, precision="ftz_true")
                bfl, bfh = S_SIMD.vcvt(sl_f, "bfloat16", m32, round="ROUND_R"), S_SIMD.vcvt(sh_f, "bfloat16", m32, round="ROUND_R")
                S_SIMD.vsts(sa_acts[sl, p, t, 0], bfl, m32, "PK_B32"); S_SIMD.vsts(sa_acts[sl, p, t, 64], bfh, m32, "PK_B32")
                rl = T.reinterpret(S_SIMD.vshls(T.reinterpret(bfl, "uint32x64"), 16, m32), "float32x64")
                rh = T.reinterpret(S_SIMD.vshls(T.reinterpret(bfh, "uint32x64"), 16, m32), "float32x64")
                S_SIMD.vsts(sa_qknorm[nb + t], S_SIMD.vcadd(_m10_fma(rh, rh, S_SIMD.vmul(rl, rl, m32), m32), m32), m1, "ONEPT_B32")
    with T.SimdVF():
        m32 = S_SIMD.pset(32, "PAT_ALL"); one = S_SIMD.vdup(T.float32(1.0), "float32")
        for half in range(2):
            w0, w1 = _m10_unpk_2d(filters, fbase + 8, half * 64, m32), _m10_unpk_2d(filters, fbase + 9, half * 64, m32)
            w2, w3 = _m10_unpk_2d(filters, fbase + 10, half * 64, m32), _m10_unpk_2d(filters, fbase + 11, half * 64, m32)
            x = S_SIMD.alloc_local(3, "float32")
            for i in T.Unroll(3, explicit=True): x[i] = _m10_unpk_3d(sa_cs_3h, 2, i, scol + half * 64, m32)
            for t in (T.Unroll(seq_const, explicit=True) if seq_const else T.serial(s_c)):
                nw = _m10_unpk_3d(sa_qkv_3h, 2, t, scol + half * 64, m32)
                f = S_SIMD.vadd(_m10_fma(x[1], w1, S_SIMD.vmul(x[0], w0, m32), m32), _m10_fma(nw, w3, S_SIMD.vmul(x[2], w2, m32), m32), m32)
                x[0] = x[1]; x[1] = x[2]; x[2] = nw
                silu = S_SIMD.vdiv(f, S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vneg(f, m32), m32), m32), m32, precision="ftz_true")
                S_SIMD.vsts(cache_v[ci, t, half * 64], S_SIMD.vcvt(silu, "bfloat16", m32, round="ROUND_R"), m32, "PK_B32")
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        m32, m16, m8, m16_32 = S_SIMD.pset(32, "PAT_ALL"), S_SIMD.pset(16, "PAT_ALL"), S_SIMD.pset(32, "PAT_VL8"), S_SIMD.pset(32, "PAT_VL16")
        one, lb = S_SIMD.vdup(T.float32(1.0), "float32"), S_SIMD.vdup(lower_bound, "float32")
        rate = S_SIMD.vneg(S_SIMD.vexp(S_SIMD.vld(log_a[head], "BRC_B32"), m32), m32)
        b_lo, b_hi = S_SIMD.vld(dt_bias[head, 0], "NORM"), S_SIMD.vld(dt_bias[head, 64], "NORM")
        for t in (T.Unroll(seq_const, explicit=True) if seq_const else T.serial(s_c)):
            x0, x1 = _m10_unpk_2d(sa_dec_3h, t, scol, m32), _m10_unpk_2d(sa_dec_3h, t, scol + 64, m32)
            d0 = S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vmul(rate, S_SIMD.vadd(x0, b_lo, m32), m32), m32), m32)
            d1 = S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vmul(rate, S_SIMD.vadd(x1, b_hi, m32), m32), m32), m32)
            S_SIMD.vsts(sa_g[sl, t, 0], S_SIMD.vdiv(lb, d0, m32, precision="ftz_true"), m32, "NORM_B32")
            S_SIMD.vsts(sa_g[sl, t, 64], S_SIMD.vdiv(lb, d1, m32, precision="ftz_true"), m32, "NORM_B32")
        row = S_SIMD.vshrs(T.reinterpret(S_SIMD.vci(0, "int16"), "uint16x128"), 1, m16)
        safe = S_SIMD.vsel(row, S_SIMD.vdup(T.uint16(0), "uint16"), S_SIMD.vcmps(row, T.Cast("uint16", s_c), m16, "lt"))
        offs = S_SIMD.vadds(S_SIMD.vshls(safe, 4, m16), T.Cast("uint16", head), m16)
        bx = S_SIMD.vcvt(S_SIMD.vgather2(sa_beta[0, 0], offs, m16), "float32", m32)
        bsig = S_SIMD.vdiv(one, S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vneg(bx, m32), m32), m32), m32, precision="ftz_true")
        bsig = S_SIMD.vsel(bsig, S_SIMD.vdup(T.float32(0.0), "float32"), S_SIMD.vcmps(S_SIMD.vci(0, "int32"), s_c, m32, "lt"))
        S_SIMD.vsts(sa_b[sl, 0], bsig, m8, "NORM_B32", extent=8)
        n16 = S_SIMD.vsqrt(S_SIMD.vadds(S_SIMD.vld(sa_qknorm[0], "NORM"), T.float32(QK_L2NORM_EPS), m16_32), m16_32)
        S_SIMD.vsts(sa_qknorm[0], S_SIMD.vdiv(one, n16, m16_32, precision="ftz_true"), m16_32, "NORM_B32")
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        m32, m1, m16 = S_SIMD.pset(32, "PAT_ALL"), S_SIMD.pset(32, "PAT_VL1"), S_SIMD.pset(16, "PAT_VL128")
        G0, G1 = T.alloc_var("float32x64", init=S_SIMD.vdup(T.float32(0.0), "float32")), T.alloc_var("float32x64", init=S_SIMD.vdup(T.float32(0.0), "float32"))
        for t in (T.Unroll(seq_const, explicit=True) if seq_const else T.serial(s_c)):
            G0 = S_SIMD.vadd(G0, S_SIMD.vld(sa_g[sl, t, 0], "NORM"), m32); G1 = S_SIMD.vadd(G1, S_SIMD.vld(sa_g[sl, t, 64], "NORM"), m32)
            ep0, ep1 = S_SIMD.vexp(G0, m32), S_SIMD.vexp(G1, m32)
            ik, iq = S_SIMD.vld(sa_qknorm[t], "BRC_B32"), S_SIMD.vld(sa_qknorm[8 + t], "BRC_B32")
            k0, k1 = S_SIMD.vmul(_m10_unpk_4d(sa_acts, sl, 1, t, 0, m32), ik, m32), S_SIMD.vmul(_m10_unpk_4d(sa_acts, sl, 1, t, 64, m32), ik, m32)
            q0, q1 = S_SIMD.vmul(_m10_unpk_4d(sa_acts, sl, 0, t, 0, m32), iq, m32), S_SIMD.vmul(_m10_unpk_4d(sa_acts, sl, 0, t, 64, m32), iq, m32)
            if t + 1 < s_c:
                S_SIMD.vsts(sa_ki[t, 0], S_SIMD.vmul(k0, S_SIMD.vexp(S_SIMD.vneg(G0, m32), m32), m32), m32, "NORM_B32")
                S_SIMD.vsts(sa_ki[t, 64], S_SIMD.vmul(k1, S_SIMD.vexp(S_SIMD.vneg(G1, m32), m32), m32), m32, "NORM_B32")
                S_SIMD.mem_bar("VST_VLD")
            kf0, kf1, qf0, qf1 = S_SIMD.vmul(k0, ep0, m32), S_SIMD.vmul(k1, ep1, m32), S_SIMD.vmul(q0, ep0, m32), S_SIMD.vmul(q1, ep1, m32)
            if sa_kq.dtype == "float16" and sa_kq_lo is not None and sa_inv is not None:
                _store_fp16_dyn_split2_128(sa_kq, sa_kq_lo, sa_inv, sl, t, kf0, kf1, m32, m1)
                _store_fp16_dyn_split2_128(sa_kq, sa_kq_lo, sa_inv, sl, 8 + t, qf0, qf1, m32, m1)
            else:
                S_SIMD.vsts(sa_kq[sl, t, 0], S_SIMD.vcvt(kf0, sa_kq.dtype, m32, round="ROUND_R"), m32, "PK_B32")
                S_SIMD.vsts(sa_kq[sl, t, 64], S_SIMD.vcvt(kf1, sa_kq.dtype, m32, round="ROUND_R"), m32, "PK_B32")
                S_SIMD.vsts(sa_kq[sl, 8 + t, 0], S_SIMD.vcvt(qf0, sa_kq.dtype, m32, round="ROUND_R"), m32, "PK_B32")
                S_SIMD.vsts(sa_kq[sl, 8 + t, 64], S_SIMD.vcvt(qf1, sa_kq.dtype, m32, round="ROUND_R"), m32, "PK_B32")
            for j in T.serial(t):
                kj0, kj1 = S_SIMD.vld(sa_ki[j, 0], "NORM"), S_SIMD.vld(sa_ki[j, 64], "NORM")
                S_SIMD.vsts(sa_am[ci, t, j], S_SIMD.vcadd(_m10_fma(kj1, kf1, S_SIMD.vmul(kj0, kf0, m32), m32), m32), m1, "ONEPT_B32")
                S_SIMD.vsts(sa_am[ci, t, 8 + j], S_SIMD.vcadd(_m10_fma(kj1, qf1, S_SIMD.vmul(kj0, qf0, m32), m32), m32), m1, "ONEPT_B32")
            S_SIMD.vsts(sa_am[ci, t, 8 + t], S_SIMD.vcadd(_m10_fma(k1, q1, S_SIMD.vmul(k0, q0, m32), m32), m32), m1, "ONEPT_B32")
            S_SIMD.vsts(sa_am[ci, t, 7], S_SIMD.vld(sa_b[sl, t], "BRC_B32"), m1, "ONEPT_B32")
@T.macro
def _aiv_stagea_dyn_bundle(
    ConvState, WsQKV, WsDecay, WsBeta, RawV, RawK, RingG, RingBeta, WsKQ, WsAM,
    sa_cs_3h, sa_qkv_3h, sa_dec_3h, sa_beta, ub_filters, ub_alog, ub_dtbias,
    sa_acts, sa_g, sa_b, sa_kq, sa_qknorm, sa_ki, sa_am, cache_v, sa_zrow,
    seq_s, b_id, csl, rsl, ca_off, s_c, lower_bound_val, seq_const: int = 0,
    WsKQ_lo=None, WsKQ_inv=None, sa_kq_lo=None, sa_inv=None,
):
    row0, c_c, h0_sc = seq_s * s_c, b_id * 384, b_id * 3
    T.copy(WsBeta[row0 : row0 + s_c, :], sa_beta[0:s_c, :], l2_cache_ctrl="normal_fv")
    for br in T.serial(3):
        if csl >= 0: T.copy(ConvState[csl, ca_off : ca_off + 3, br * P_DIM + c_c : br * P_DIM + c_c + 384], sa_cs_3h[br, :, :], l2_cache_ctrl="notalloc_keep")
        T.copy(WsQKV[row0 : row0 + s_c, br * P_DIM + c_c : br * P_DIM + c_c + 384], sa_qkv_3h[br, 0:s_c, :], l2_cache_ctrl="normal_fv")
    T.copy(WsDecay[row0 : row0 + s_c, c_c : c_c + 384], sa_dec_3h[0:s_c, :], l2_cache_ctrl="normal_fv")
    _m10_ev("MTE2_V"); _m10_ev("MTE2_MTE3")
    if csl >= 0:
        for br in T.serial(3):
            T.copy(sa_cs_3h[br, 1:3, :], ConvState[csl, 0:2, br * P_DIM + c_c : br * P_DIM + c_c + 384], l2_cache_ctrl="notalloc_clean")
            T.copy(sa_qkv_3h[br, 0:s_c, :], ConvState[csl, 2 : 2 + s_c, br * P_DIM + c_c : br * P_DIM + c_c + 384], l2_cache_ctrl="notalloc_clean")
    for side in T.serial(3):
        hd, sl, ci = h0_sc + side, side % 2, (seq_s // 16) * 3 + side
        if side >= 2: _wait_b2("MTE3_V", 0, sl)
        vf_stage_a_dyn_m10(sa_cs_3h, sa_qkv_3h, sa_dec_3h, sa_beta, ub_filters, ub_alog, ub_dtbias, sa_acts, sa_g, sa_b, sa_kq, sa_qknorm, sa_ki, sa_am, cache_v, ci, side, sl, hd, s_c, lower_bound_val, seq_const, sa_kq_lo=sa_kq_lo, sa_inv=sa_inv)
        _set_b2("V_MTE3", 0, sl); _wait_b2("V_MTE3", 0, sl)
        if rsl >= 0:
            if csl >= 0:
                T.copy(cache_v[ci, 0:s_c, :], RawV[rsl, hd, 0:s_c, :], l2_cache_ctrl="normal_lv")
                T.copy(sa_acts[sl, 1, 0:s_c, :], RawK[rsl, hd, 0:s_c, :], l2_cache_ctrl="notalloc_clean")
            else:
                for tz in T.serial(s_c):
                    T.copy(sa_zrow[0:1, :], RawV[rsl, hd, tz : tz + 1, :], l2_cache_ctrl="notalloc_clean")
                    T.copy(sa_zrow[0:1, :], RawK[rsl, hd, tz : tz + 1, :], l2_cache_ctrl="notalloc_clean")
            T.copy(sa_g[sl, 0:s_c, :], RingG[rsl, hd, 0:s_c, :], l2_cache_ctrl="notalloc_clean")
            T.copy(sa_b[sl, 0:8], RingBeta[rsl, hd, 0:8], l2_cache_ctrl="notalloc_clean")
        T.copy(sa_kq[sl, :, :], WsKQ[seq_s, b_id, side * 16 : (side + 1) * 16, :], l2_cache_ctrl="normal_lv")
        if WsKQ_lo is not None and sa_kq_lo is not None and sa_inv is not None and WsKQ_inv is not None:
            T.copy(sa_kq_lo[sl, :, :], WsKQ_lo[seq_s, b_id, side * 16 : (side + 1) * 16, :], l2_cache_ctrl="normal_lv")
            T.copy(sa_inv[sl, :], WsKQ_inv[seq_s, hd, :], l2_cache_ctrl="normal_lv")
        if side < 1: _set_b2("MTE3_V", 0, sl)
    _m10_ev("MTE3_MTE2"); _m10_ev("V_MTE2"); _m10_ev("MTE3_V")
@T.macro
def _aiv_stagea_conv_only_dyn(ConvState, WsQKV, sa_cs_3h, sa_qkv_3h, seq_s, b_id, csl, ca_off, s_c):
    row0, c_c = seq_s * s_c, b_id * 384
    for br in T.serial(3):
        T.copy(ConvState[csl, ca_off : ca_off + 3, br * P_DIM + c_c : br * P_DIM + c_c + 384], sa_cs_3h[br, :, :], l2_cache_ctrl="notalloc_keep")
        T.copy(WsQKV[row0 : row0 + s_c, br * P_DIM + c_c : br * P_DIM + c_c + 384], sa_qkv_3h[br, 0:s_c, :], l2_cache_ctrl="normal_fv")
    _m10_ev("MTE2_MTE3")
    for br in T.serial(3):
        T.copy(sa_cs_3h[br, 1:3, :], ConvState[csl, 0:2, br * P_DIM + c_c : br * P_DIM + c_c + 384], l2_cache_ctrl="notalloc_clean")
        T.copy(sa_qkv_3h[br, 0:s_c, :], ConvState[csl, 2 : 2 + s_c, br * P_DIM + c_c : br * P_DIM + c_c + 384], l2_cache_ctrl="notalloc_clean")
    _m10_ev("MTE3_MTE2")
@T.macro
def vf_stage_cd_dyn_m10(uv3h, cd_am, cd_v, cd_gate_b, norm_w, cd_del, cd_q_b, cd_w_pad, scale, eps, alg, sl, side, s_c, seq_const: int = 0, cd_inv=None):
    with T.SimdVF():
        m32, m16, m1 = S_SIMD.pset(32, "PAT_ALL"), S_SIMD.pset(16, "PAT_ALL"), S_SIMD.pset(32, "PAT_VL1")
        one = S_SIMD.vdup(T.float32(1.0), "float32")
        nw0, nw1 = S_SIMD.vld(norm_w[0], "NORM"), S_SIMD.vld(norm_w[64], "NORM")
        idx16 = T.reinterpret(S_SIMD.vci(0, "int16"), "uint16x128")
        even16, z16, v8, v255 = S_SIMD.vshls(idx16, 1, m16), S_SIMD.vdup(T.uint16(0), "uint16"), S_SIMD.vdup(T.uint16(8), "uint16"), S_SIMD.vdup(T.uint16(255), "uint16")
        ucol = side * HEAD_DIM
        for t in (T.Unroll(seq_const, explicit=True) if seq_const else T.serial(s_c)):
            u0, u1 = T.alloc_var("float32x64", init=S_SIMD.vld(uv3h[t, ucol], "NORM")), T.alloc_var("float32x64", init=S_SIMD.vld(uv3h[t, ucol + 64], "NORM"))
            w0, w1 = T.alloc_var("float32x64", init=S_SIMD.vld(uv3h[t + 8, ucol], "NORM")), T.alloc_var("float32x64", init=S_SIMD.vld(uv3h[t + 8, ucol + 64], "NORM"))
            if cd_inv is not None:
                ik_inv, iq_inv = S_SIMD.vld(cd_inv[side, t], "BRC_B32"), S_SIMD.vld(cd_inv[side, 8 + t], "BRC_B32")
                u0, u1 = S_SIMD.vmul(u0, ik_inv, m32), S_SIMD.vmul(u1, ik_inv, m32)
                w0, w1 = S_SIMD.vmul(w0, iq_inv, m32), S_SIMD.vmul(w1, iq_inv, m32)
            for j in T.serial(t):
                a, m = S_SIMD.vld(cd_am[sl, t, j], "BRC_B32"), S_SIMD.vld(cd_am[sl, t, 8 + j], "BRC_B32")
                dj0, dj1 = S_SIMD.vld(cd_del[j, 0], "NORM"), S_SIMD.vld(cd_del[j, 64], "NORM")
                S_SIMD.vmula(u0, dj0, a, m32); S_SIMD.vmula(u1, dj1, a, m32)
                S_SIMD.vmula(w0, dj0, m, m32); S_SIMD.vmula(w1, dj1, m, m32)
            step, diag = S_SIMD.vld(cd_am[sl, t, 7], "BRC_B32"), S_SIMD.vld(cd_am[sl, t, 8 + t], "BRC_B32")
            v0, v1 = _m10_unpk_3d(cd_v, sl, t, 0, m32), _m10_unpk_3d(cd_v, sl, t, 64, m32)
            d0, d1 = S_SIMD.vmul(S_SIMD.vsub(v0, u0, m32), step, m32), S_SIMD.vmul(S_SIMD.vsub(v1, u1, m32), step, m32)
            if t + 1 < s_c:
                S_SIMD.vsts(cd_del[t, 0], d0, m32, "NORM_B32"); S_SIMD.vsts(cd_del[t, 64], d1, m32, "NORM_B32")
                S_SIMD.mem_bar("VST_VLD")
            S_SIMD.vmula(w0, d0, diag, m32); S_SIMD.vmula(w1, d1, diag, m32)
            y0, y1 = S_SIMD.vmuls(w0, scale, m32), S_SIMD.vmuls(w1, scale, m32)
            g0, g1 = _m10_unpk_2d(cd_gate_b, t, ucol, m32), _m10_unpk_2d(cd_gate_b, t, ucol + 64, m32)
            ssum = S_SIMD.vcadd(_m10_fma(y1, y1, S_SIMD.vmul(y0, y0, m32), m32), m32)
            sig0 = S_SIMD.vdiv(one, S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vneg(g0, m32), m32), m32), m32, precision="ftz_true")
            inv_rms = S_SIMD.vdupv(S_SIMD.vdiv(one, S_SIMD.vsqrt(S_SIMD.vadds(S_SIMD.vmuls(ssum, T.float32(INV_HEAD_DIM), m1), eps, m1), m1), m1, precision="ftz_true"), m32, "POS_LOWEST")
            sig1 = S_SIMD.vdiv(one, S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vneg(g1, m32), m32), m32), m32, precision="ftz_true")
            out0 = S_SIMD.vmul(S_SIMD.vmul(y0, nw0, m32), S_SIMD.vmul(sig0, inv_rms, m32), m32)
            out1 = S_SIMD.vmul(S_SIMD.vmul(y1, nw1, m32), S_SIMD.vmul(sig1, inv_rms, m32), m32)
            ev_b, od_b = S_SIMD.vdintlv(out0, out1)
            bits = S_SIMD.vor(T.reinterpret("uint16x128", S_SIMD.vcvt(ev_b, "bfloat16", m16, round="ROUND_R", part=0)), T.reinterpret("uint16x128", S_SIMD.vcvt(od_b, "bfloat16", m16, round="ROUND_R", part=1)), m16)
            per16 = S_SIMD.vcgmax(S_SIMD.vand(bits, S_SIMD.vdup(T.uint16(0x7FFF), "uint16"), m16), m16)
            peak = S_SIMD.vmax(S_SIMD.vselr(per16, even16), S_SIMD.vselr(per16, S_SIMD.vadds(even16, T.uint16(1), m16)), m16)
            exp16 = S_SIMD.vshrs(peak, 7, m16)
            inc = S_SIMD.vsel(S_SIMD.vdup(T.Cast("uint16", alg), "uint16"), z16, S_SIMD.pand(S_SIMD.vcmps(S_SIMD.vand(peak, S_SIMD.vdup(T.uint16(0x007F), "uint16"), m16), T.uint16(96), m16, "gt"), S_SIMD.vcmps(exp16, T.uint16(254), m16, "lt"), m16))
            e16 = S_SIMD.vmax(S_SIMD.vadd(exp16, inc, m16), v8, m16)
            inv_m = S_SIMD.vcmps(e16, T.uint16(255), m16, "eq")
            ue = S_SIMD.vsel(v255, S_SIMD.vsub(e16, v8, m16), inv_m)
            S_SIMD.vsts(cd_w_pad[t, side], T.reinterpret(S_SIMD.vpack(ue), "uint32x64"), m1, "ONEPT_B32")
            rec = S_SIMD.vsel(z16, S_SIMD.vshls(S_SIMD.vsub(S_SIMD.vdup(T.uint16(262), "uint16"), e16, m16), 7, m16), S_SIMD.por(S_SIMD.vcmps(e16, T.uint16(8), m16, "eq"), inv_m, m16))
            sc_bf = S_SIMD.vmul(T.reinterpret("bfloat16x128", bits), T.reinterpret("bfloat16x128", S_SIMD.vselr(rec, S_SIMD.vshrs(idx16, 5, m16))), m16)
            u_sc = T.reinterpret("uint32x64", sc_bf)
            sc0, sc1 = S_SIMD.vintlv(T.reinterpret("float32x64", S_SIMD.vshls(u_sc, 16, m32)), T.reinterpret("float32x64", S_SIMD.vshls(S_SIMD.vshrs(u_sc, 16, m32), 16, m32)))
            sc0 = S_SIMD.vmins(S_SIMD.vmaxs(sc0, T.float32(-448.0), m32), T.float32(448.0), m32)
            sc1 = S_SIMD.vmins(S_SIMD.vmaxs(sc1, T.float32(-448.0), m32), T.float32(448.0), m32)
            S_SIMD.vsts(cd_q_b[t, ucol], S_SIMD.vcvt(sc0, "float8_e4m3fn", m32, round="ROUND_R", sat=True), m32, "PK4_B32")
            S_SIMD.vsts(cd_q_b[t, ucol + 64], S_SIMD.vcvt(sc1, "float8_e4m3fn", m32, round="ROUND_R", sat=True), m32, "PK4_B32")
@T.macro
def _aiv_stagecd_dyn_bundle(
    WsGate, WsUW3h, RawV, WsDecay, WsAM, WsYgFP8, WsYgSc, cd_gate_b, cd_uw_3h, cd_v, cd_am, cd_del, ub_normw, cd_q_b, cd_w_pad,
    seq_s, b_id, rsl, s_c, scale_val, rms_norm_eps, scale_alg, seq_const: int = 0, WsKQ_inv=None, cd_inv=None,
):
    row0, h0_col, h0_sc = seq_s * s_c, b_id * 384, b_id * 3
    if WsKQ_inv is not None and cd_inv is not None:
        T.copy(WsKQ_inv[seq_s, h0_sc : h0_sc + 3, :], cd_inv[0:3, :], l2_cache_ctrl="normal_fv")
    T.copy(WsGate[row0 : row0 + s_c, h0_col : h0_col + 384], cd_gate_b[0:s_c, :], l2_cache_ctrl="normal_fv")
    T.copy(WsUW3h[seq_s, b_id, :, :], cd_uw_3h[:, :], l2_cache_ctrl="normal_fv")
    _m10_ev("MTE2_V")
    for side in T.Unroll(3, explicit=True):
        sl = (seq_s // 16) * 3 + side
        vf_stage_cd_dyn_m10(cd_uw_3h, cd_am, cd_v, cd_gate_b, ub_normw, cd_del, cd_q_b, cd_w_pad, scale_val, rms_norm_eps, scale_alg, sl, side, s_c, seq_const, cd_inv=cd_inv)
    _m10_ev("V_MTE3")
    T.copy(cd_q_b[0:s_c, :], WsYgFP8[row0 : row0 + s_c, h0_col : h0_col + 384], l2_cache_ctrl="normal_lv")
    T.copy(cd_w_pad[0:s_c, :3], WsYgSc[row0 : row0 + s_c, h0_sc : h0_sc + 3], l2_cache_ctrl="normal_lv")
    _m10_ev("MTE3_V"); _m10_ev("V_MTE2")
@T.macro
def _ag_dyn_chunk(X_bf16, X_loc, SC_loc, scratch_bf16, scratch_u8, rows, q_u, sc_u, alg, row_i, dst_row, ko, kl: int, so, sl: int, in_is_bf16: bool, x_base, sc_base, p0, p1, p2, p3, p4, p5, p6, p7):
    if not in_is_bf16:
        T.copy(X_loc[row_i * H_DIM + ko : row_i * H_DIM + ko + kl], scratch_u8[:kl], l2_cache_ctrl="normal_fv")
        T.copy(SC_loc[row_i * 224 + so : row_i * 224 + so + sl], scratch_u8[kl : kl + sl], l2_cache_ctrl="normal_fv")
        _m10_ev("MTE2_MTE3")
        _push_8peers_u8(scratch_u8, 0, kl, x_base + dst_row * H_DIM + ko, p0, p1, p2, p3, p4, p5, p6, p7)
        _push_8peers_u8(scratch_u8, kl, sl, sc_base + dst_row * 224 + so, p0, p1, p2, p3, p4, p5, p6, p7)
        _m10_ev("MTE3_MTE2")
    else:
        T.copy(X_bf16[row_i * H_DIM + ko : row_i * H_DIM + ko + kl], scratch_bf16[:kl], l2_cache_ctrl="normal_fv")
        _m10_ev("MTE2_V"); vf_quant_bf16_rows_m10(rows, q_u, sc_u, alg, kl // 128); _m10_ev("V_MTE3")
        _push_8peers_u8(scratch_u8, 14336, kl, x_base + dst_row * H_DIM + ko, p0, p1, p2, p3, p4, p5, p6, p7)
        _push_8peers_u8(scratch_u8, 21504, sl, sc_base + dst_row * 224 + so, p0, p1, p2, p3, p4, p5, p6, p7)
        _m10_ev("MTE3_MTE2")
@T.macro
def tp_ag_dyn_m10(
    X_bf16, X_loc, SC_loc, scratch_bf16, scratch_u8, aiv_id, rank, phase_k: int, alg,
    x_base, sc_base, b_local_rt, s_c, in_is_bf16: bool, ub_csl, ub_ssl, p0, p1, p2, p3, p4, p5, p6, p7, stripes: int = 1,
):
    local_rows = b_local_rt * s_c
    rows = T.view(scratch_bf16, (128, 128), dtype="bfloat16")
    q_u = T.make_tensor_from_addr(T.access_ptr(scratch_u8[14336], "rw", extent=7168), (56, 128), "float8_e4m3fn", storage_scope="shared")
    sc_u = T.make_tensor_from_addr(T.access_ptr(scratch_u8[21504], "rw", extent=224), (56,), "uint32", storage_scope="shared")
    if stripes > 1:
        row_i = aiv_id
        gb = rank * b_local_rt + row_i // s_c
        if (ub_csl[gb] >= 0) or (ub_ssl[gb] >= 0):
            if phase_k == 0: _ag_dyn_chunk(X_bf16, X_loc, SC_loc, scratch_bf16, scratch_u8, rows, q_u, sc_u, alg, row_i, (row_i // 32) * 256 + rank * 32 + row_i % 32, 0, 2048, 0, 64, in_is_bf16, x_base, sc_base, p0, p1, p2, p3, p4, p5, p6, p7)
            else: _ag_dyn_chunk(X_bf16, X_loc, SC_loc, scratch_bf16, scratch_u8, rows, q_u, sc_u, alg, row_i, (row_i // 32) * 256 + rank * 32 + row_i % 32, 2048, 5120, 64, 160, in_is_bf16, x_base, sc_base, p0, p1, p2, p3, p4, p5, p6, p7)
    elif phase_k == 0:
        for task in T.serial(aiv_id, local_rows * 2, NUM_AIV):
            row_i, sub = task // 2, task % 2
            gb = rank * b_local_rt + (row_i // s_c)
            if (ub_csl[gb] >= 0) or (ub_ssl[gb] >= 0):
                _ag_dyn_chunk(X_bf16, X_loc, SC_loc, scratch_bf16, scratch_u8, rows, q_u, sc_u, alg, row_i, rank * local_rows + row_i, sub * 1024, 1024, sub * 32, 32, in_is_bf16, x_base, sc_base, p0, p1, p2, p3, p4, p5, p6, p7)
    elif local_rows <= 16:
        for task in T.serial(aiv_id, local_rows * 5, NUM_AIV):
            row_i, sub = task // 5, task % 5
            gb = rank * b_local_rt + (row_i // s_c)
            if (ub_csl[gb] >= 0) or (ub_ssl[gb] >= 0):
                _ag_dyn_chunk(X_bf16, X_loc, SC_loc, scratch_bf16, scratch_u8, rows, q_u, sc_u, alg, row_i, rank * local_rows + row_i, 2048 + sub * 1024, 1024, 64 + sub * 32, 32, in_is_bf16, x_base, sc_base, p0, p1, p2, p3, p4, p5, p6, p7)
    else:
        for task in T.serial(aiv_id, local_rows * 2, NUM_AIV):
            row_i, sub = task // 2, task % 2
            gb = rank * b_local_rt + (row_i // s_c)
            if (ub_csl[gb] >= 0) or (ub_ssl[gb] >= 0):
                if sub == 0: _ag_dyn_chunk(X_bf16, X_loc, SC_loc, scratch_bf16, scratch_u8, rows, q_u, sc_u, alg, row_i, rank * local_rows + row_i, 2048, 3072, 64, 96, in_is_bf16, x_base, sc_base, p0, p1, p2, p3, p4, p5, p6, p7)
                else: _ag_dyn_chunk(X_bf16, X_loc, SC_loc, scratch_bf16, scratch_u8, rows, q_u, sc_u, alg, row_i, rank * local_rows + row_i, 5120, 2048, 160, 64, in_is_bf16, x_base, sc_base, p0, p1, p2, p3, p4, p5, p6, p7)
@T.macro
def _rs_dyn_pp_m10(
    Out, rs_recv2, rs_out2, rs_zero, aiv_id, rank, my_holes, b_local_rt, s_c,
    ub_ssl, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7, chunk: int, cpr: int, stride: int = 0,
):
    local_rows = b_local_rt * s_c
    total_tasks = local_rows * cpr; first = slot_p_bf + rank * local_rows * H_DIM
    n_it = T.if_then_else(aiv_id < total_tasks, (total_tasks - 1 - aiv_id) // NUM_AIV + 1, T.int32(0))
    if n_it > 0:
        h_fl0 = T.alloc_var("int32", init=T.int32(0))
        h_fl1 = T.alloc_var("int32", init=T.int32(0))
        for it in (T.Unroll(5, explicit=True) if stride else T.serial(n_it + 1)):
            if it < n_it:
                sl_w = it % 2
                if it >= 2: _wait_b2("V_MTE2", 0, sl_w)
                tk = aiv_id + it * NUM_AIV
                ih = T.alloc_var("int32", init=T.int32(0))
                if my_holes != 0:
                    gb = rank * (stride if stride else b_local_rt) + tk // (s_c * cpr)
                    ih = T.if_then_else(ub_ssl[gb] < 0, T.int32(1), T.int32(0))
                if sl_w == 0: h_fl0 = ih
                else: h_fl1 = ih
                if ih == 0:
                    src = first + tk * chunk
                    T.copy(pb0[src : src + chunk], rs_recv2[sl_w, 0, :chunk], l2_cache_ctrl="normal_fv")
                    for pi, pb in ((1, pb1), (2, pb2), (3, pb3), (4, pb4), (5, pb5), (6, pb6), (7, pb7)):
                        T.copy(pb[src : src + chunk], rs_recv2[sl_w, pi, :chunk], l2_cache_ctrl="notalloc_clean")
                _set_b2("MTE2_V", 0, sl_w)
            if it >= 1 and it <= n_it:
                c = it - 1; sl = c % 2
                tk_c = aiv_id + c * NUM_AIV
                dst = tk_c * chunk
                _wait_b2("MTE2_V", 0, sl)
                if c >= 2: _wait_b2("MTE3_V", 0, sl)
                ih_c = T.if_then_else(sl == 0, h_fl0, h_fl1)
                if ih_c != 0:
                    T.copy(rs_zero[:chunk], Out[dst : dst + chunk], l2_cache_ctrl="normal_lv")
                else:
                    with T.SimdVF():
                        m32 = S_SIMD.pset(32, "PAT_ALL")
                        for bi in T.serial(chunk // 64):
                            o = bi * 64
                            s0v = S_SIMD.vadd(_m10_unpk_3d(rs_recv2, sl, 0, o, m32), _m10_unpk_3d(rs_recv2, sl, 1, o, m32), m32)
                            s1v = S_SIMD.vadd(_m10_unpk_3d(rs_recv2, sl, 2, o, m32), _m10_unpk_3d(rs_recv2, sl, 3, o, m32), m32)
                            s2v = S_SIMD.vadd(_m10_unpk_3d(rs_recv2, sl, 4, o, m32), _m10_unpk_3d(rs_recv2, sl, 5, o, m32), m32)
                            s3v = S_SIMD.vadd(_m10_unpk_3d(rs_recv2, sl, 6, o, m32), _m10_unpk_3d(rs_recv2, sl, 7, o, m32), m32)
                            tot = S_SIMD.vadd(S_SIMD.vadd(s0v, s1v, m32), S_SIMD.vadd(s2v, s3v, m32), m32)
                            S_SIMD.vsts(rs_out2[sl, o], S_SIMD.vcvt(tot, "bfloat16", m32, round="ROUND_R"), m32, "PK_B32")
                    _set_b2("V_MTE3", 0, sl); _wait_b2("V_MTE3", 0, sl)
                    T.copy(rs_out2[sl, :chunk], Out[dst : dst + chunk], l2_cache_ctrl="normal_lv")
                if c + 2 < n_it: _set_b2("V_MTE2", 0, sl); _set_b2("MTE3_V", 0, sl)
        _m10_ev("MTE3_V"); _m10_ev("V_MTE2"); T.ascend_pipe_barrier("PIPE_MTE3")
@T.macro
def tp_rs_dyn_m10(
    Out, rs_recv2, rs_out2, rs_zero, aiv_id, rank, my_holes, b_local_rt, s_c,
    ub_ssl, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7,
):
    if b_local_rt * s_c <= 4:
        _rs_dyn_pp_m10(Out, rs_recv2, rs_out2, rs_zero, aiv_id, rank, my_holes, b_local_rt, s_c, ub_ssl, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7, 256, 28)
    else:
        _rs_dyn_pp_m10(Out, rs_recv2, rs_out2, rs_zero, aiv_id, rank, my_holes, b_local_rt, s_c, ub_ssl, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7, 1024, 7)
@T.macro
def tp_ag_128x8_k0(X_bf16, X_loc, SC_loc, ub_u8, worker, rank, alg, x_base, sc_base, ub_csl, ub_ssl, pad_slot_id: int, pool_c, pool_s, p0, p1, p2, p3, p4, p5, p6, p7, in_is_bf16: bool):
    if worker < 48:
        gb = rank * 16 + (worker // 8)
        cs, ss = ub_csl[gb], ub_ssl[gb]
        if ((cs >= 0) and (cs > pad_slot_id) and (cs < pool_c)) or ((ss >= 0) and (ss > pad_slot_id) and (ss < pool_s)):
            dr = ((worker // 16) * 8 + rank) * 16 + (worker % 16)
            if not in_is_bf16:
                T.copy(X_loc[worker * H_DIM : worker * H_DIM + 3072], ub_u8[:3072], l2_cache_ctrl="normal_fv")
                _m10_ev("MTE2_MTE3"); _push_8peers_u8(ub_u8, 0, 3072, x_base + dr * H_DIM, p0, p1, p2, p3, p4, p5, p6, p7); _m10_ev("MTE3_MTE2")
            else:
                bf_t = T.make_tensor_from_addr(T.access_ptr(ub_u8[0], "rw", extent=6144), (24, 128), "bfloat16", storage_scope="shared")
                q_t = T.make_tensor_from_addr(T.access_ptr(ub_u8[6144], "rw", extent=3072), (24, 128), "float8_e4m3fn", storage_scope="shared")
                sc_t = T.make_tensor_from_addr(T.access_ptr(ub_u8[9216], "rw", extent=96), (24,), "uint32", storage_scope="shared")
                T.copy(X_bf16[worker * H_DIM : worker * H_DIM + 3072], T.view(bf_t, (3072,), "bfloat16"), l2_cache_ctrl="normal_fv")
                _m10_ev("MTE2_V"); vf_quant_bf16_rows_m10(bf_t, q_t, sc_t, alg, 24, fast=True); _m10_ev("V_MTE3")
                _push_8peers_u8(ub_u8, 6144, 3072, x_base + dr * H_DIM, p0, p1, p2, p3, p4, p5, p6, p7)
                _push_8peers_u8(ub_u8, 9216, 96, sc_base + dr * 224, p0, p1, p2, p3, p4, p5, p6, p7); _m10_ev("MTE3_MTE2")
    elif (not in_is_bf16) and worker < 54:
        sw = worker - 48; gb = rank * 16 + sw
        cs, ss = ub_csl[gb], ub_ssl[gb]
        if ((cs >= 0) and (cs > pad_slot_id) and (cs < pool_c)) or ((ss >= 0) and (ss > pad_slot_id) and (ss < pool_s)):
            T.copy(SC_loc[sw * 1792 : sw * 1792 + 1792], ub_u8[:1792], l2_cache_ctrl="normal_fv")
            _m10_ev("MTE2_MTE3")
            sc_tgt = sc_base + ((sw // 2) * 8 + rank) * (16 * 224) + (sw % 2) * 1792
            _push_8peers_u8(ub_u8, 0, 1792, sc_tgt, p0, p1, p2, p3, p4, p5, p6, p7); _m10_ev("MTE3_MTE2")
@T.macro
def tp_ag_128x8_tail(X_bf16, X_loc, SC_loc, ub_u8, worker, rank, alg, x_base, sc_base, ub_csl, ub_ssl, p0, p1, p2, p3, p4, p5, p6, p7, in_is_bf16: bool, n_w: int, r_start: int, n_rows: int, k_off: int, k_len: int, sc_off: int, sc_len: int, push_sc: bool, tab=None, agbase=0):
    rpw = n_rows // n_w
    if worker < n_w:
        if not in_is_bf16:
            for j in T.serial(rpw):
                r_i = r_start + worker * rpw + j; gb = rank * 16 + (r_i // 8)
                if (ub_csl[gb] >= 0) or (ub_ssl[gb] >= 0):
                    dr = ((r_i // 16) * 8 + rank) * 16 + (r_i % 16)
                    if r_start == 48:
                        packed_row = (agbase + T.Cast("int32",tab[rank*8+T.max(0,(r_i-64)//8)]))*8+r_i%8
                        dr = T.if_then_else(r_i >= 64,packed_row,dr)
                    T.copy(X_loc[r_i * H_DIM + k_off : r_i * H_DIM + k_off + k_len], ub_u8[:k_len], l2_cache_ctrl="normal_fv")
                    if push_sc: T.copy(SC_loc[r_i * 224 + sc_off : r_i * 224 + sc_off + sc_len], ub_u8[k_len : k_len + sc_len], l2_cache_ctrl="normal_fv")
                    _m10_ev("MTE2_MTE3")
                    _push_8peers_u8(ub_u8, 0, k_len, x_base + dr * H_DIM + k_off, p0, p1, p2, p3, p4, p5, p6, p7)
                    if push_sc: _push_8peers_u8(ub_u8, k_len, sc_len, sc_base + dr * 224 + sc_off, p0, p1, p2, p3, p4, p5, p6, p7)
                    _m10_ev("MTE3_MTE2")
        else:
            nb = k_len // 128; bf_b = k_len * 2
            bf_t = T.make_tensor_from_addr(T.access_ptr(ub_u8[0], "rw", extent=bf_b), (nb, 128), "bfloat16", storage_scope="shared")
            q_t = T.make_tensor_from_addr(T.access_ptr(ub_u8[bf_b], "rw", extent=k_len), (nb, 128), "float8_e4m3fn", storage_scope="shared")
            sc_t = T.make_tensor_from_addr(T.access_ptr(ub_u8[bf_b + k_len], "rw", extent=sc_len), (nb,), "uint32", storage_scope="shared")
            for j in T.serial(rpw):
                r_i = r_start + worker * rpw + j; gb = rank * 16 + (r_i // 8)
                if (ub_csl[gb] >= 0) or (ub_ssl[gb] >= 0):
                    dr = ((r_i // 16) * 8 + rank) * 16 + (r_i % 16)
                    if r_start == 48:
                        packed_row = (agbase + T.Cast("int32",tab[rank*8+T.max(0,(r_i-64)//8)]))*8+r_i%8
                        dr = T.if_then_else(r_i >= 64,packed_row,dr)
                    T.copy(X_bf16[r_i * H_DIM + k_off : r_i * H_DIM + k_off + k_len], T.view(bf_t, (k_len,), "bfloat16"), l2_cache_ctrl="normal_fv")
                    _m10_ev("MTE2_V"); vf_quant_bf16_rows_m10(bf_t, q_t, sc_t, alg, nb, fast=True); _m10_ev("V_MTE3")
                    _push_8peers_u8(ub_u8, bf_b, k_len, x_base + dr * H_DIM + k_off, p0, p1, p2, p3, p4, p5, p6, p7)
                    _push_8peers_u8(ub_u8, bf_b + k_len, sc_len, sc_base + dr * 224 + sc_off, p0, p1, p2, p3, p4, p5, p6, p7)
                    _m10_ev("MTE3_MTE2")
@lru_cache(maxsize=64)
def _compile_megakda_m10_turbo(B: int, conv_l: int, ring_l: int, weight_nd: bool, in_is_bf16: bool, norm_is_bf16: bool, ga_nd: bool = True, fb_nd: bool = True, gb_nd: bool = True, T_len: int = 6, st_dt: str = "bfloat16", c_dt: str = "int32", s_dt: str = "int32", r_dt: str = "int32"):
    pool_c, pool_s, pool_r, p_elems = T.symbolic("pool_c"), T.symbolic("pool_s"), T.symbolic("pool_r"), T.symbolic("p_elems")
    IS_128x8 = (B == 128 and T_len == 8); IS_128x6 = (B == 128 and T_len == 6)
    b_local, n_h, n_q = B // 8, B // 64, B // 32
    H_TUP = tuple(range(n_h))
    PERSIST_RAWV = (n_h <= 2)
    local_rows, M_tot = b_local * T_len, B * T_len
    M_alloc, h_sc = ((M_tot + 512 + 127) // 128) * 128, H_DIM // 32
    c_save, norm_dt = min(T_len + 2, conv_l), ("bfloat16" if norm_is_bf16 else "float32")
    warm_c = 2 if n_h == 2 else (4 if in_is_bf16 else 3)
    SYM_MAX_U8, SYM_MAX_BF, SYM_MAX_U32 = 1 << 29, 1 << 28, 1 << 27
    _tw_qkv = lambda: T.Tensor((QKV_N, H_DIM), "float8_e4m3fn") if weight_nd else T.Tensor((H_DIM // 32, QKV_N, 32), "uint8")
    _tw_r = lambda: T.Tensor((R_DIM, H_DIM), "float8_e4m3fn") if weight_nd else T.Tensor((H_DIM // 32, R_DIM, 32), "uint8")
    _tw_ga = lambda: T.Tensor((R_DIM, H_DIM), "float8_e4m3fn") if ga_nd else T.Tensor((H_DIM // 32, R_DIM, 32), "uint8")
    _tw_beta = lambda: T.Tensor((N_HEADS, H_DIM), "float8_e4m3fn") if weight_nd else T.Tensor((H_DIM // 32, N_BETA_PAD, 32), "uint8")
    _tw_fb = lambda: T.Tensor((P_DIM, R_DIM), "bfloat16") if fb_nd else T.Tensor((R_DIM // 16, P_DIM, 16), "bfloat16")
    _tw_gb = lambda: T.Tensor((P_DIM, R_DIM), "bfloat16") if gb_nd else T.Tensor((R_DIM // 16, P_DIM, 16), "bfloat16")
    _tw_o = lambda: T.Tensor((H_DIM, P_DIM), "float8_e4m3fn") if weight_nd else T.Tensor((P_DIM // 32, H_DIM, 32), "uint8")
    @T.prim_func
    def megakda_m10_turbo_kernel(
        X_bf16: T.Tensor((local_rows * H_DIM,), "bfloat16"), X_loc: T.Tensor((local_rows * H_DIM,), "uint8"), SC_loc: T.Tensor((local_rows * h_sc,), "uint8"),
        W_qkv: _tw_qkv(), SW_qkv: T.Tensor((QKV_N, SF_H_PAIRS), "uint16"), W_fa: _tw_r(), SW_fa: T.Tensor((R_DIM, SF_H_PAIRS), "uint16"),
        W_ga: _tw_ga(), SW_ga: T.Tensor((R_DIM, SF_H_PAIRS), "uint16"), W_beta: _tw_beta(), SW_beta: T.Tensor((N_HEADS, SF_H_PAIRS), "uint16"),
        W_fb: _tw_fb(), W_gb: _tw_gb(), W_o: _tw_o(), SW_o: T.Tensor((H_DIM, SF_P_PAIRS), "uint16"),
        ConvW: T.Tensor((3 * P_DIM * 4,), "bfloat16"), NormW: T.Tensor((HEAD_DIM,), norm_dt), ALog: T.Tensor((N_HEADS,), "float32"), DtBias: T.Tensor((P_DIM,), "float32"),
        ConvState: T.Tensor((pool_c, conv_l, 3 * P_DIM), "bfloat16"), RecState: T.Tensor((pool_s, N_HEADS, HEAD_DIM, HEAD_DIM), st_dt),
        RawV: T.Tensor((pool_r, N_HEADS, ring_l, HEAD_DIM), "bfloat16"), RawK: T.Tensor((pool_r, N_HEADS, ring_l, HEAD_DIM), "bfloat16"),
        RingG: T.Tensor((pool_r, N_HEADS, ring_l, HEAD_DIM), "float32"), RingBeta: T.Tensor((pool_r, N_HEADS, ring_l), "float32"),
        ConvSlots: T.Tensor((B,), c_dt), SsmSlots: T.Tensor((B,), s_dt), RingSlots: T.Tensor((B,), r_dt), ConvAcc: T.Tensor((B,), "int32"), NumAcc: T.Tensor((B,), "int32"),
        Out: T.Tensor((local_rows * H_DIM,), "bfloat16"),
        WsQKV: T.Tensor((M_alloc, QKV_N), "bfloat16"), WsFa: T.Tensor((M_alloc, R_DIM), "bfloat16"), WsGa: T.Tensor((M_alloc, R_DIM), "bfloat16"),
        WsBeta: T.Tensor((M_alloc, N_BETA_PAD), "bfloat16"), WsDecay: T.Tensor((M_alloc, P_DIM), "bfloat16"), WsGate: T.Tensor((M_alloc, P_DIM), "bfloat16"),
        WsKQ: T.Tensor((B, 4, 48, HEAD_DIM), st_dt), WsKQ_lo: T.Tensor((B, 4, 48, HEAD_DIM), st_dt), WsKQ_inv: T.Tensor((B, N_HEADS, 16), "float32"), WsUW3h: T.Tensor((B, 4, 16, 384), "float32"),
        WsYgFP8: T.Tensor((M_alloc, P_DIM), "float8_e4m3fn"), WsYgSc: T.Tensor((M_alloc, N_HEADS), "uint32"),
        Epoch: T.Tensor((1,), "int64"),
        scale_val: T.float32, lower_bound_val: T.float32, rms_norm_eps: T.float32, pad_slot_id: T.int32, rank: T.int32, scale_alg: T.int32,
        off_x0: T.int32, x_bytes: T.int32, off_sc0: T.int32, sc_bytes: T.int32, off_p0_bf: T.int32, off_sig0_u32: T.int32,
        MyPP: T.Tensor((2, p_elems), "bfloat16"), PeerPtrs: T.Tensor((8,), "int64"),
    ):
        with T.MixedKernel(CUBE_CORES, sids=2) as (bx, sid):
            with T.Cube():
                ep_c = T.alloc_var("uint64", init=T.Cast("uint64", Epoch[0]) + T.uint64(1))
                slot_c = T.Cast("int32", ep_c & T.uint64(1))
                x_slot_f8 = T.make_tensor_from_addr(PeerPtrs[rank] + T.Cast("int64", off_x0 + slot_c * x_bytes), (M_tot, H_DIM), "float8_e4m3fn")
                sc_slot_u16 = T.make_tensor_from_addr(PeerPtrs[rank] + T.Cast("int64", off_sc0 + slot_c * sc_bytes), (M_tot, SF_H_PAIRS), "uint16")
                part_3d = T.StridedTensor((2, M_alloc, H_DIM), (p_elems, H_DIM, 1), "bfloat16", data=MyPP.data)
                yg_sc_u16 = T.view(WsYgSc, shape=(M_alloc, SF_P_PAIRS), dtype="uint16")
                rec_4d = T.view(RecState, shape=(pool_s, 4, 384, HEAD_DIM), dtype=st_dt)
                banks, sf = T.alloc_l1((29, 64, 256), "float8_e4m3fn"), T.alloc_l1((192, 128), "uint16")
                a0, b0 = T.alloc_l0a((2, 256, 128), "float8_e4m3fn"), T.alloc_l0b((2, 256, 128), "float8_e4m3fn")
                sa0, sb0, acc = T.alloc_l0a_sf(a0), T.alloc_l0b_sf(b0), T.alloc_l0c((192, 336), "float32")
                IS_128 = (n_h == 2)
                T.set_mmad_direction("n")
                cube_m10_warm_wqkv(W_qkv, W_fa, W_ga, W_fb, W_gb, banks, bx, warm_c, SW_qkv=SW_qkv, SW_fa=SW_fa, SW_ga=SW_ga, SW_beta=SW_beta, weight_nd=weight_nd, preload_l1=IS_128, wide=IS_128x8)
                if IS_128x8:
                    # Q0 covers rows 0..383. After AG1, the compact prefix selects 800 or 1024 total input rows.
                    cube_end = T.alloc_var("uint32",init=T.uint32(128))
                    for qi, r0_q, mh_q, w_l2_q, wk_f in ((0, 0, 192, "normal_lv", 2), (1, 384, 192, "normal_lv", 0), (2, 768, 128, "notalloc_clean", 1)):
                        if qi < 2: _aic_wait_aiv0(bx, qi, qi & 1)
                        if qi == 1:
                            _m10_ev("MTE2_S")
                            cube_end = T.make_tensor_from_addr(PeerPtrs[rank],(SYM_MAX_U32,),"uint32")[off_sig0_u32+slot_c*2048+1888]
                        if qi == 1:
                            if cube_end <= 100: cube_m10_qkv_aux(x_slot_f8, sc_slot_u16, W_qkv, SW_qkv, W_fa, SW_fa, W_ga, SW_ga, W_beta, SW_beta, W_fb, W_gb, WsQKV, WsBeta, WsFa, WsGa, WsDecay, WsGate, banks, sf, a0, b0, sa0, sb0, acc, bx, 384, m_half=80, weight_nd=weight_nd, w_l2=w_l2_q, out_l2="normal_lv", wait_k8_fid=(13 if qi == 0 else -1), reload_sw=(qi == 0), preloaded_qkv0=(qi == 0), ga_nd=ga_nd, fb_nd=fb_nd, gb_nd=gb_nd, wide=(qi < 2), onepiece=True)
                            else: cube_m10_qkv_aux(x_slot_f8, sc_slot_u16, W_qkv, SW_qkv, W_fa, SW_fa, W_ga, SW_ga, W_beta, SW_beta, W_fb, W_gb, WsQKV, WsBeta, WsFa, WsGa, WsDecay, WsGate, banks, sf, a0, b0, sa0, sb0, acc, bx, r0_q, m_half=mh_q, weight_nd=weight_nd, w_l2=w_l2_q, out_l2="normal_lv", wait_k8_fid=(13 if qi == 0 else -1), reload_sw=(qi == 0), preloaded_qkv0=(qi == 0), ga_nd=ga_nd, fb_nd=fb_nd, gb_nd=gb_nd, wide=(qi < 2), onepiece=True)
                        else: cube_m10_qkv_aux(x_slot_f8, sc_slot_u16, W_qkv, SW_qkv, W_fa, SW_fa, W_ga, SW_ga, W_beta, SW_beta, W_fb, W_gb, WsQKV, WsBeta, WsFa, WsGa, WsDecay, WsGate, banks, sf, a0, b0, sa0, sb0, acc, bx, (T.if_then_else(cube_end <= 100,T.int32(544),T.int32(768)) if qi == 2 else 0), m_half=mh_q, weight_nd=weight_nd, w_l2=w_l2_q, out_l2="normal_lv", wait_k8_fid=(13 if qi == 0 else -1), reload_sw=(qi == 0), preloaded_qkv0=(qi == 0), ga_nd=ga_nd, fb_nd=fb_nd, gb_nd=gb_nd, wide=(qi < 2), onepiece=True)
                        if wk_f >= 0: T.ascend_cross_core_set_flag(4, "PIPE_FIX", wk_f); T.ascend_cross_core_set_flag(4, "PIPE_FIX", wk_f + 16)
                    _m10_ev("FIX_S"); T.set_mmad_direction("m")
                    cube_m10_cubeh0_paired(rec_4d, WsKQ, WsUW3h, SsmSlots, banks, sf, a0, b0, acc, bx, b_local, pad_slot_id, pool_s, W_o, SW_o, T.uint32(0), weight_nd=weight_nd, wo_l2="notalloc_clean", s8_map=True, WsKQ_lo_3h=(WsKQ_lo if st_dt == "float16" else None))
                    cube_m10_oproj_6x128(WsYgFP8, yg_sc_u16, W_o, SW_o, part_3d, slot_c, banks, sf, a0, b0, sa0, sb0, acc, bx, weight_nd=weight_nd, w_l2="notalloc_clean", out_l2="normal_lv", preloaded_wo=2, tph=4, rs_mode=2)
                else:
                    for h in H_TUP:
                        _aic_wait_aiv0(bx, 0 + h, 0 + (h & 1))
                        w_l2_h = "normal_lv" if (h < n_h - 1) else "notalloc_clean"
                        cube_m10_qkv_aux(x_slot_f8, sc_slot_u16, W_qkv, SW_qkv, W_fa, SW_fa, W_ga, SW_ga, W_beta, SW_beta, W_fb, W_gb, WsQKV, WsBeta, WsFa, WsGa, WsDecay, WsGate, banks, sf, a0, b0, sa0, sb0, acc, bx, h * 384, m_half=M10_M, weight_nd=weight_nd, w_l2=w_l2_h, out_l2="normal_lv", wait_k8_fid=(13 if h == 0 else -1), reload_sw=(h == 0), preloaded_qkv0=(IS_128 and h == 0), ga_nd=ga_nd, fb_nd=fb_nd, gb_nd=gb_nd)
                        if IS_128: T.ascend_cross_core_set_flag(4, "PIPE_FIX", 0 + h); T.ascend_cross_core_set_flag(4, "PIPE_FIX", 0 + h + 16)
                        else: _aic_barrier_and_wake_aiv(0 + h, 2 + (h & 1))
                    if n_h == 1:
                        cube_m10_cubeh0_3head(rec_4d, WsKQ, WsUW3h, SsmSlots, banks, a0, b0, acc, bx, 0, b_local, pad_slot_id, pool_s, n_reqs=8, q_reqs=4, wait_q_base=4, wake_q_base=4, sf=sf, W_o=W_o, SW_o=SW_o, weight_nd=weight_nd, wait_start_fid=4, wait_rec_fid=14, WsKQ_lo_3h=(WsKQ_lo if st_dt == "float16" else None))
                        cube_m10_oproj_quarter(WsYgFP8, yg_sc_u16, W_o, SW_o, part_3d, slot_c, banks, sf, a0, b0, sa0, sb0, acc, bx, groups=2, q_offset=0, wake_every=1, weight_nd=weight_nd, w_l2="notalloc_clean", wait_q_base=8, wake_q_base=8, early_q0_fid=-1, preloaded_wo=4)
                        T.set_mmad_direction("m")
                    elif IS_128:
                        _m10_ev("FIX_S"); T.set_mmad_direction("m")
                        has_pc_c = T.alloc_var("uint32", init=T.make_tensor_from_addr(PeerPtrs[rank], (SYM_MAX_U32,), "uint32")[off_sig0_u32 + slot_c * 2048 + 1888])
                        cube_m10_cubeh0_paired(rec_4d, WsKQ, WsUW3h, SsmSlots, banks, sf, a0, b0, acc, bx, b_local, pad_slot_id, pool_s, W_o, SW_o, has_pc_c, weight_nd=weight_nd, wo_l2="notalloc_clean", WsKQ_lo_3h=(WsKQ_lo if st_dt == "float16" else None))
                        cube_m10_oproj_6x128(WsYgFP8, yg_sc_u16, W_o, SW_o, part_3d, slot_c, banks, sf, a0, b0, sa0, sb0, acc, bx, weight_nd=weight_nd, w_l2="notalloc_clean", out_l2="normal_lv", preloaded_wo=2, rs_mode=3)
                    else:
                        cube_m10_cubeh0_3head(rec_4d, WsKQ, WsUW3h, SsmSlots, banks, a0, b0, acc, bx, 0, b_local, pad_slot_id, pool_s, n_reqs=n_h * 8, q_reqs=8, wait_q_base=4, wake_q_base=4, WsKQ_lo_3h=(WsKQ_lo if st_dt == "float16" else None))
                        cube_m10_oproj_quarter(WsYgFP8, yg_sc_u16, W_o, SW_o, part_3d, slot_c, banks, sf, a0, b0, sa0, sb0, acc, bx, groups=n_q, q_offset=0, wake_every=2, weight_nd=weight_nd, w_l2="notalloc_clean", wait_q_base=8, wake_q_base=8, early_q0_fid=12, preloaded_wo=0)
                        T.set_mmad_direction("m")
            with T.Vector():
                aiv_id = bx * 2 + sid
                ep = T.alloc_var("uint64", init=T.Cast("uint64", Epoch[0]) + T.uint64(1))
                ep_u32, slot = T.Cast("uint32", ep), T.Cast("int32", ep & T.uint64(1))
                rec_1d = T.view(RecState, shape=(pool_s, N_HEADS, HEAD_DIM * HEAD_DIM), dtype=st_dt)
                _r = lambda d: (rank + 1 + (aiv_id + d) % 7) & 7
                _p = lambda r, sz, dt: T.make_tensor_from_addr(PeerPtrs[r], (sz,), dt)
                loc_u32 = _p(rank, SYM_MAX_U32, "uint32")
                p0, p1, p2, p3 = _p(rank, SYM_MAX_U8, "uint8"), _p(_r(0), SYM_MAX_U8, "uint8"), _p(_r(1), SYM_MAX_U8, "uint8"), _p(_r(2), SYM_MAX_U8, "uint8")
                p4, p5, p6, p7 = _p(_r(3), SYM_MAX_U8, "uint8"), _p(_r(4), SYM_MAX_U8, "uint8"), _p(_r(5), SYM_MAX_U8, "uint8"), _p(_r(6), SYM_MAX_U8, "uint8")
                pb0, pb1, pb2, pb3 = _p(rank, SYM_MAX_BF, "bfloat16"), _p(_r(0), SYM_MAX_BF, "bfloat16"), _p(_r(1), SYM_MAX_BF, "bfloat16"), _p(_r(2), SYM_MAX_BF, "bfloat16")
                pb4, pb5, pb6, pb7 = _p(_r(3), SYM_MAX_BF, "bfloat16"), _p(_r(4), SYM_MAX_BF, "bfloat16"), _p(_r(5), SYM_MAX_BF, "bfloat16"), _p(_r(6), SYM_MAX_BF, "bfloat16")
                ub = T.alloc_shared((248 * 1024,), "uint8")
                _u = lambda off, sh, dt, ext: T.make_tensor_from_addr(T.access_ptr(ub[off], "rw", extent=ext), sh, dt, storage_scope="shared")
                ub_csl, ub_ssl, ub_rsl = _u(0, (B,), "int32", 1024), _u(1024, (B,), "int32", 1024), _u(2048, (B,), "int32", 1024)
                ub_cacc, ub_nacc = _u(3072, (B,), "int32", 1024), _u(4096, (B,), "int32", 1024)
                ub_alog, ub_normw, ub_normw_bf = _u(5120, (N_HEADS,), "float32", 64), _u(5376, (HEAD_DIM,), "float32", 512), _u(5888, (HEAD_DIM,), "bfloat16", 256)
                ub_sig, ub_poll, ub_meta_sum = _u(5184, (8,), "uint32", 32), _u(5248, (8,), "uint32", 32), _u(5312, (16,), "int32", 64)
                ub_dtbias = _u(6144, (N_HEADS, HEAD_DIM), "float32", 6144)
                base_x, base_sc = off_x0 + slot * x_bytes, off_sc0 + slot * sc_bytes
                slot_p_bf = off_p0_bf + slot * p_elems
                if IS_128x8:
                    ub_pc_valid, ub_vflag = _u(12288, (1, 128), "int32", 512), _u(12800, (128,), "int32", 512)
                    S0_PC = 13312
                    ub_ag_u8 = _u(S0_PC, (65536,), "uint8", 65536)
                    pc_st, pc_rk, pc_rv = _u(S0_PC, (2 * 16384,), st_dt, 65536), _u(S0_PC + 65536, (2 * 1024,), "bfloat16", 4096), _u(S0_PC + 69632, (2 * 1024,), "bfloat16", 4096)
                    pc_gk, pc_bt, pc_sc, pc_st_f32 = _u(S0_PC + 73728, (2 * 1024,), "float32", 8192), _u(S0_PC + 81920, (2 * 64,), "float32", 512), _u(S0_PC + 82432, (2560,), "float32", 10240), _u(S0_PC + 92672, (16384,), "float32", 65536)
                    pc_st2, pc_rkv, pc_rvv, pc_gkv = T.view(pc_st, (2, 16384), st_dt), T.view(pc_rk, (2, 8, 128), "bfloat16"), T.view(pc_rv, (2, 8, 128), "bfloat16"), T.view(pc_gk, (2, 8, 128), "float32")
                    _load_sanitize_slot_ub(ConvSlots, ub_csl, B, pad_slot_id, pool_c)
                    _load_sanitize_slot_ub(SsmSlots, ub_ssl, B, pad_slot_id, pool_s)
                    T.ascend_set_flag("MTE2_S", 0); T.ascend_wait_flag("MTE2_S", 0)
                    tp_ag_128x8_k0(X_bf16, X_loc, SC_loc, ub_ag_u8, aiv_id, rank, scale_alg, base_x, base_sc, ub_csl, ub_ssl, pad_slot_id, pool_c, pool_s, p0, p1, p2, p3, p4, p5, p6, p7, in_is_bf16)
                    aiv_sync_inter(12); tp_push_barrier_8aiv(rank, 0, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig, ub_poll)
                    if aiv_id == 0: T.ascend_cross_core_set_flag(4, "PIPE_S", 0)
                    # Slots are global on TP8. Build all 64 offsets locally, using space between conv and SSM indices.
                    tab = _u(512, (128,), "int32", 512)
                    _load_sanitize_slot_ub(RingSlots, ub_rsl, B, pad_slot_id, pool_r)
                    T.copy(NumAcc[:], ub_nacc[:], l2_cache_ctrl="normal_fv")
                    _m10_ev("MTE2_V")
                    vf_pc_meta_classify_m10(ub_nacc, ub_ssl, ub_rsl, ub_vflag, ub_meta_sum, 2, 0, ub_csl, pad_slot_id, pool_c, pool_s, pool_r, work8=True)
                    with T.SimdVF():
                        m32 = S_SIMD.pset(32, "PAT_ALL")
                        ids = S_SIMD.vci(0, "int32")
                        ix = T.reinterpret(ids,"uint32x64")
                        # Map lane i to element 16 * (i // 8) + (i % 8) + 8.
                        pos = S_SIMD.vadds(S_SIMD.vadd(ix, S_SIMD.vand(ix,S_SIMD.vdup(T.uint32(56),"uint32"),m32),m32), T.uint32(8),m32)
                        co = S_SIMD.vgather2(ub_csl[0],pos,m32)
                        so = S_SIMD.vgather2(ub_ssl[0],pos,m32)
                        zeros = S_SIMD.vdup(T.int32(0),"int32")
                        active = S_SIMD.vsel(S_SIMD.vdup(T.int32(1),"int32"),zeros,S_SIMD.vcmps(S_SIMD.vmax(co,so,m32), T.int32(0),m32,"ge"))
                        # A six-step inclusive sum gives the live count. Subtract each current flag to get its exclusive offset.
                        scan = T.alloc_var("int32x64", init=active)
                        for d in (1,2,4,8,16,32):
                            prev = S_SIMD.vadds(ids,T.int32(-d),m32)
                            add = S_SIMD.vselr(scan,S_SIMD.vmaxs(prev,T.int32(0),m32))
                            scan = S_SIMD.vadd(scan,S_SIMD.vsel(add,zeros,S_SIMD.vcmps(prev,T.int32(0),m32,"ge")),m32)
                        S_SIMD.vsts(tab[0], S_SIMD.vsub(scan,active,m32), m32, "NORM_B32")
                        S_SIMD.vsts(tab[64], scan, m32, "NORM_B32")
                    T.ascend_set_flag("V_S", 2); T.ascend_wait_flag("V_S", 2)
                    sum_acc = ub_meta_sum[0]
                    z0 = T.min(sum_acc, T.int32(0))
                    if sum_acc == 0:
                        _m10_ev("V_MTE2")
                        tp_ag_128x8_tail(X_bf16, X_loc, SC_loc, ub_ag_u8, aiv_id, rank, scale_alg, base_x, base_sc, ub_csl, ub_ssl, p0, p1, p2, p3, p4, p5, p6, p7, in_is_bf16, 48, 0, 48, 3072, 4096, 96, 128, in_is_bf16)
                        aiv_sync_inter(13); tp_push_barrier_8aiv(rank, 10, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig, ub_poll)
                        if aiv_id == 0: T.ascend_cross_core_set_flag(4, "PIPE_S", 13)
                    else:
                        _m10_ev("V_MTE2")
                        if aiv_id < 16:
                            tp_ag_128x8_tail(X_bf16, X_loc, SC_loc, ub_ag_u8, aiv_id, rank, scale_alg, base_x, base_sc, ub_csl, ub_ssl, p0, p1, p2, p3, p4, p5, p6, p7, in_is_bf16, 16, 0, 48, 3072, 4096, 96, 128, in_is_bf16)
                            tp_ag_barrier_sub_m1010(rank, 16, 0, 10, 13, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig)
                    end_q = T.alloc_var("int32", init=tab[127]+64)
                    if aiv_id == 0:
                        ub_sig[0] = T.Cast("uint32",end_q)
                        _m10_ev("S_MTE3")
                        T.copy(ub_sig[:8],loc_u32[off_sig0_u32+slot*2048+1888:off_sig0_u32+slot*2048+1896],l2_cache_ctrl="normal_lv"); _m10_ev("MTE3_S")
                    if sum_acc == 0:
                        tp_ag_128x8_tail(X_bf16, X_loc, SC_loc, ub_ag_u8, aiv_id, rank, scale_alg, base_x, base_sc, ub_csl, ub_ssl, p0, p1, p2, p3, p4, p5, p6, p7, in_is_bf16, 40, 48, 80, 0, 7168, 0, 224, True, tab=tab, agbase=64)
                        aiv_sync_inter(12); tp_push_barrier_8aiv(rank, 1, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig, ub_poll)
                        if aiv_id == 0: T.ascend_cross_core_set_flag(4, "PIPE_S", 1)
                        _aiv_wait_aic(2)
                    else:
                        if aiv_id < 16:
                            tp_ag_128x8_tail(X_bf16, X_loc, SC_loc, ub_ag_u8, aiv_id, rank, scale_alg, base_x, base_sc, ub_csl, ub_ssl, p0, p1, p2, p3, p4, p5, p6, p7, in_is_bf16, 16, 48, 80, 0, 7168, 0, 224, True, tab=tab, agbase=64)
                            tp_ag_barrier_sub_m1010(rank, 16, 1, 1, 1, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig)
                            _m10_ev("MTE3_MTE2")
                        pc_is_dense = T.alloc_var("int32", init=T.int32(0)); nv_tot = T.alloc_var("int32", init=T.int32(0))
                        if sum_acc == 128: pc_is_dense = T.int32(1); nv_tot = T.int32(128)
                        else:
                            for j in T.serial(128):
                                if ub_vflag[j] != 0: ub_pc_valid[0, nv_tot] = j; nv_tot = nv_tot + 1
                        tot_pc = nv_tot * N_HEADS
                        wid = (((aiv_id + 48) & 63) >> 1) + (((aiv_id + 1) & 1) << 5)
                        light = ub_meta_sum[1] <= nv_tot * 5
                        middle = light and wid >= 24
                        delay = light and wid >= 30
                        if delay: _aiv_wait_aic(2)
                        # Separate replay-only lanes from those that also send AG data, then schedule the remainder after Q0.
                        cut, cut2 = tot_pc * 62 // 128, tot_pc * 73 // 128
                        hi_pc = T.if_then_else(tot_pc >= 384, tot_pc * 24 // 128, T.int32(0))
                        p1_s = T.if_then_else(aiv_id < 16, tot_pc - hi_pc, T.int32(0))
                        p1_e = T.if_then_else(aiv_id < 16, T.if_then_else((hi_pc > 0) and (aiv_id >= 1), tot_pc, T.int32(0)), tot_pc - hi_pc)
                        p1_w = T.if_then_else(aiv_id < 16, T.max(aiv_id - 1, T.int32(0)), aiv_id - 16)
                        p1_nw = T.if_then_else(aiv_id < 16, T.int32(15), T.int32(48))
                        job_s = T.if_then_else(light, T.if_then_else(delay, cut2, T.if_then_else(middle, cut, T.int32(0))), p1_s)
                        job_e = T.if_then_else(light, T.if_then_else(delay, tot_pc, T.if_then_else(middle, cut2, cut)), p1_e)
                        job_w = T.if_then_else(light, T.if_then_else(delay, wid - 30, T.if_then_else(middle, wid - 24, wid)), p1_w)
                        job_nw = T.if_then_else(light, T.if_then_else(delay, T.int32(34), T.if_then_else(middle, T.int32(6), T.int32(24))), p1_nw)
                        aiv_pc_half_pp_m10(rec_1d, RawK, RawV, RingG, RingBeta, ub_ssl, ub_rsl, ub_nacc, ub_pc_valid, pc_st, pc_st2, pc_rk, pc_rv, pc_gk, pc_bt, pc_sc, pc_st_f32, pc_rkv, pc_rvv, pc_gkv, 0, ring_l, 0, pc_is_dense, job_s, job_e, job_w, job_nw, b_half=128, use_f32_cache=True, rec_st_l2="normal_lv", max_k=8)
                        if not delay: _aiv_wait_aic(2)
                    _m10_ev("MTE3_MTE2")
                    ub_lcoef = _u(12288, (24 * 8, 16), "float32", 12288)
                    ub_filters = _u(24576, (144, HEAD_DIM), "bfloat16", 36864)
                    ub_rawv = _u(61440, (24, 8, HEAD_DIM), "bfloat16", 49152)
                    S0_SA = 110592
                    ub_cw_tmp = _u(S0_SA, (18432,), "bfloat16", 36864)
                    T.copy(ConvW[:], ub_cw_tmp[:], l2_cache_ctrl="normal_fv")
                    T.copy(ConvAcc[:], ub_cacc[:], l2_cache_ctrl="normal_fv"); T.copy(ALog[:], ub_alog[:], l2_cache_ctrl="normal_fv")
                    T.copy(T.view(DtBias, shape=(N_HEADS, HEAD_DIM), dtype="float32")[:, :], ub_dtbias[:, :], l2_cache_ctrl="normal_fv")
                    if norm_is_bf16: T.copy(NormW[:], ub_normw_bf[:], l2_cache_ctrl="normal_fv")
                    else: T.copy(NormW[:], ub_normw[:], l2_cache_ctrl="normal_fv")
                    _m10_ev("MTE2_V"); T.ascend_set_flag("MTE2_S", 0); T.ascend_wait_flag("MTE2_S", 0)
                    with T.SimdVF():
                        m32 = S_SIMD.pset(32, "PAT_ALL")
                        n0, n1 = (_unpack_16_64(ub_normw_bf, 0, m32), _unpack_16_64(ub_normw_bf, 64, m32)) if norm_is_bf16 else (S_SIMD.vld(ub_normw[0], "NORM"), S_SIMD.vld(ub_normw[64], "NORM"))
                        S_SIMD.vsts(ub_normw[0], S_SIMD.vmuls(n0, scale_val, m32), m32, "NORM_B32")
                        S_SIMD.vsts(ub_normw[64], S_SIMD.vmuls(n1, scale_val, m32), m32, "NORM_B32")
                    vf_pre_deinterleave_convw_3h(ub_cw_tmp, ub_filters, 0, True)
                    _m10_ev("V_MTE2")
                    sa_qkv_3h, sa_cs_3h, sa_dec_3h = _u(S0_SA, (2, 3, 8, 384), "bfloat16", 36864), _u(S0_SA + 36864, (2, 3, 3, 384), "bfloat16", 13824), _u(S0_SA + 50688, (2, 8, 384), "bfloat16", 12288)
                    sa_beta, sa_acts, sa_g = _u(S0_SA + 62976, (8, 16), "bfloat16", 256), _u(S0_SA + 63232, (2, 2, 8, 128), "bfloat16", 8192), _u(S0_SA + 71424, (2, 8, 128), "float32", 8192)
                    sa_b, sa_kq, sa_qknorm, sa_zrow = _u(S0_SA + 79616, (2, 16), "float32", 128), _u(S0_SA + 79744, (2, 16, 128), st_dt, 8192), _u(S0_SA + 87936, (64,), "float32", 256), _u(S0_SA + 88192, (1, 128), "bfloat16", 256)
                    with T.SimdVF():
                        m16 = S_SIMD.pset(16, "PAT_ALL")
                        S_SIMD.vsts(sa_zrow[0, 0], T.reinterpret(S_SIMD.vdup(T.float32(0.0), "float32"), "bfloat16x128"), m16, "NORM_B16")
                    _m10_ev("V_MTE3")
                    ub_rs_v, ub_rs_h = _u(3584, (16,), "int32", 64), _u(3648, (16,), "int32", 64)
                    nv, nh = T.alloc_var("int32", init=T.int32(0)), T.alloc_var("int32", init=T.int32(0))
                    ready = T.alloc_var("int32", init=T.int32(0))
                    for si in T.serial(8):
                        s_i = 8 + si
                        if ub_ssl[rank * 16 + s_i] < 0: ub_rs_h[nh] = s_i; nh = nh + 1
                        else: ub_rs_v[nv] = s_i; nv = nv + 1
                        if si == 3: ready = nv * 16
                    # Only projection inputs use packed addresses. Sequence IDs for state, O projection and reduction stay unchanged.
                    tail_rank = (aiv_id%16)//2
                    lane = (aiv_id//16)*2 + aiv_id%2
                    entry = tail_rank*8 + lane
                    packed = 64 + tab[entry]
                    tail_seq = T.min(packed,127)
                    sa_kq_lo_8 = _u(217088, (2, 16, 128), "float16", 8192) if st_dt == "float16" else None
                    sa_inv_8 = _u(225280, (2, 16), "float32", 128) if st_dt == "float16" else None
                    cd_inv_8 = _u(225280, (N_HEADS, 16), "float32", 768) if st_dt == "float16" else None
                    for h in T.serial(2 + z0):
                        seq_s = h * 64 + aiv_id; ob = ((seq_s % 16) // 2) * 16 + (seq_s // 16) * 2 + (seq_s % 2)
                        csl, ssl, rsl = ub_csl[ob], ub_ssl[ob], ub_rsl[ob]
                        ca_off = T.min(T.if_then_else(ub_cacc[ob] > 0, ub_cacc[ob] - 1, 0), conv_l - 3)
                        if ssl >= 0 and csl >= 0:
                            for br in T.serial(3): T.copy(ConvState[csl, ca_off : ca_off + 3, br * P_DIM : br * P_DIM + 384], sa_cs_3h[0, br, :, :], l2_cache_ctrl="notalloc_keep")
                        if h == 0:
                            _aiv_wait_aic(0); aiv_sync_inter(0)
                            if sid == 0: T.ascend_cross_core_set_flag(4, "PIPE_S", 14)
                        else: _aiv_wait_aic(1); aiv_sync_inter(1)
                        src_seq = T.if_then_else(h == 1,tail_seq,seq_s)
                        if ssl >= 0: _aiv_stagea_seq_m10(ConvState, WsQKV, WsDecay, WsBeta, RawV, RawK, RingG, RingBeta, WsKQ, sa_cs_3h, sa_qkv_3h, sa_dec_3h, sa_beta, ub_filters, ub_alog, ub_dtbias, sa_acts, ub_rawv, sa_g, sa_b, sa_kq, sa_qknorm, ub_lcoef, seq_s, csl, rsl, ca_off, 0, 0, 0, h * 12, 4, N_HEADS, c_save, lower_bound_val, True, S_tok=8, sa_zrow=sa_zrow, preloaded_cs0=True, input_seq=src_seq, WsKQ_lo=(WsKQ_lo if st_dt == "float16" else None), WsKQ_inv=(WsKQ_inv if st_dt == "float16" else None), sa_kq_lo=sa_kq_lo_8, sa_inv=sa_inv_8)
                        elif csl >= 0: _aiv_stagea_conv_only_m10(ConvState, WsQKV, sa_cs_3h, sa_qkv_3h, src_seq, csl, ca_off, 0, 4, c_save, S_tok=8)
                        T.ascend_pipe_barrier("PIPE_MTE3")
                        if h == 0: T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4)
                        else: T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 5)
                    cd_uw_3h, cd_gate_all = _u(S0_SA, (2, 16, 384), "float32", 49152), _u(S0_SA + 49152, (8, P_DIM), "bfloat16", 24576)
                    cd_q_all, cd_w = _u(S0_SA + 73728, (8, P_DIM), "float8_e4m3fn", 12288), _u(S0_SA + 86016, (8, N_HEADS), "uint32", 384)
                    cd_zq, cd_zw = _u(S0_SA + 86400, (8, P_DIM), "float8_e4m3fn", 12288), _u(S0_SA + 98688, (8, N_HEADS), "uint32", 384)
                    cd_zq_u32, cd_zw_u32 = T.view(cd_zq, shape=(3072,), dtype="uint32"), T.view(cd_zw, shape=(96,), dtype="uint32")
                    _m10_ev("MTE3_V")
                    with T.SimdVF():
                        m32 = S_SIMD.pset(32, "PAT_ALL"); zu = S_SIMD.vdup(T.uint32(0), "uint32")
                        for zi in range(48): S_SIMD.vsts(cd_zq_u32[zi * 64], zu, m32)
                        S_SIMD.vsts(cd_zw_u32[0], zu, m32); S_SIMD.vsts(cd_zw_u32[32], zu, m32)
                    _m10_ev("V_MTE3"); _m10_ev("V_MTE2"); _m10_ev("MTE3_MTE2")
                    for h in T.serial(2 + z0):
                        seq_s = h * 64 + aiv_id; ob = ((seq_s % 16) // 2) * 16 + (seq_s // 16) * 2 + (seq_s % 2)
                        csl, ssl, rsl, row0 = ub_csl[ob], ub_ssl[ob], ub_rsl[ob], seq_s * 8
                        gate_row = T.if_then_else(h == 1,tail_seq*8,row0)
                        if (csl >= 0) and (ssl >= 0): T.copy(WsGate[gate_row : gate_row + 8, :], cd_gate_all[:, :], l2_cache_ctrl="normal_fv")
                        if ssl >= 0:
                            if h == 0: _aiv_wait_aic(10)
                            else: _aiv_wait_aic(11)
                        if (csl < 0) or (ssl < 0):
                            if h == 0: _aiv_wait_aic(4)
                            else: _aiv_wait_aic(5)
                            if h == 1 and aiv_id < 8: _aiv_wait_aic(12); tp_push_sig_only_8aiv(rank, 7, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig)
                            if h == 1 and aiv_id < 8: _aiv_wait_aic(6); tp_push_sig_only_8aiv(rank, 6, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig)
                            T.copy(cd_zq[:, :], WsYgFP8[row0 : row0 + 8, :], l2_cache_ctrl="normal_lv"); T.copy(cd_zw[0:8, :], WsYgSc[row0 : row0 + 8, :], l2_cache_ctrl="normal_lv")
                        else:
                            _aiv_stagecd_core_m10(WsGate, WsUW3h, RawV, cd_gate_all, cd_uw_3h, cd_gate_all, ub_lcoef, ub_rawv, ub_normw, cd_q_all, cd_w, seq_s, rsl, row0, 0, 0, 0, h * 12, z0, 4, N_HEADS, scale_val, rms_norm_eps, scale_alg, True, True, T.if_then_else(h == 1, T.int32(1), T.int32(0)), aiv_id, rank, off_sig0_u32, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig, S_tok=8, split_fid=6, preloaded_gate=True, WsKQ_inv=(WsKQ_inv if st_dt == "float16" else None), cd_inv=cd_inv_8)
                            T.copy(cd_q_all[:, :], WsYgFP8[row0 : row0 + 8, :], l2_cache_ctrl="normal_lv"); T.copy(cd_w[0:8, :], WsYgSc[row0 : row0 + 8, :], l2_cache_ctrl="normal_lv")
                            _m10_ev("MTE3_V"); _m10_ev("V_MTE2")
                        T.ascend_pipe_barrier("PIPE_MTE3")
                        if h == 0: _aiv_barrier_and_wake_aic(8, 2)
                        else: _aiv_barrier_and_wake_aic(9, 3)
                    rs_ring = _u(8192, (4, 3584), "bfloat16", 28672)
                    rs_acc = _u(65536, (3584,), "float32", 14336)
                    rs_out, rs_zero = _u(81920, (2, 3584), "bfloat16", 14336), _u(96256, (3584,), "bfloat16", 7168)
                    rs_early = _u(122880, (8, 2048), "bfloat16", 32768)
                    with T.SimdVF():
                        m16 = S_SIMD.pset(16, "PAT_ALL"); zb = S_SIMD.vdup(T.bfloat16(0.0), "bfloat16")
                        for zi in range(28): S_SIMD.vsts(rs_zero[zi * 128], zb, m16, "NORM_B16")
                    _m10_ev("V_MTE3")
                    hi = T.alloc_var("int32", init=aiv_id)
                    while hi < nh * 16:
                        dh = ub_rs_h[hi >> 4] * 57344 + (hi & 15) * 3584
                        T.copy(rs_zero[:3584], Out[dh : dh + 3584], l2_cache_ctrl="normal_lv"); hi = hi + 64
                    _rs24_poll(rank, 7, off_sig0_u32, aiv_id, slot, ep_u32, loc_u32); aiv_sync_inter(5)
                    if aiv_id >= 8:
                        di = (aiv_id - 8) * 2048
                        if ub_ssl[rank * 16 + di // 57344] < 0: T.copy(rs_zero[:2048], Out[di : di + 2048], l2_cache_ctrl="normal_lv")
                        else:
                            src0 = slot_p_bf + rank * (16 * H_DIM) + (aiv_id - 8) * 2048
                            T.copy(pb0[src0 : src0 + 2048], rs_early[0, :2048], l2_cache_ctrl="normal_fv")
                            for pp, idx in ((pb1, 1), (pb2, 2), (pb3, 3), (pb4, 4), (pb5, 5), (pb6, 6), (pb7, 7)):
                                T.copy(pp[src0 : src0 + 2048], rs_early[idx, :2048], l2_cache_ctrl="notalloc_clean")
                            _m10_ev("MTE2_V"); _reduce_early(rs_early, rs_out)
                            _m10_ev("V_MTE3"); T.copy(rs_out[0, :2048], Out[di : di + 2048], l2_cache_ctrl="normal_lv"); _m10_ev("MTE3_V"); _m10_ev("V_MTE2")
                    _rs24_poll(rank, 6, off_sig0_u32, aiv_id, slot, ep_u32, loc_u32); aiv_sync_inter(7)
                    if aiv_id >= 8:
                        dj = (aiv_id - 8) * 2048 + 16 * H_DIM
                        if ub_ssl[rank * 16 + dj // 57344] < 0: T.copy(rs_zero[:2048], Out[dj : dj + 2048], l2_cache_ctrl="normal_lv")
                        else:
                            src1 = slot_p_bf + (rank + 8) * (16 * H_DIM) + (aiv_id - 8) * 2048
                            T.copy(pb0[src1 : src1 + 2048], rs_early[0, :2048], l2_cache_ctrl="normal_fv")
                            for pp, idx in ((pb1, 1), (pb2, 2), (pb3, 3), (pb4, 4), (pb5, 5), (pb6, 6), (pb7, 7)):
                                T.copy(pp[src1 : src1 + 2048], rs_early[idx, :2048], l2_cache_ctrl="notalloc_clean")
                            _m10_ev("MTE2_V"); _reduce_early(rs_early, rs_out)
                            _m10_ev("V_MTE3"); T.copy(rs_out[0, :2048], Out[dj : dj + 2048], l2_cache_ctrl="normal_lv"); _m10_ev("MTE3_V"); _m10_ev("V_MTE2")
                    if aiv_id < 8: _aiv_wait_aic(8); tp_push_sig_only_8aiv(rank, 8, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig); _rs24_poll(rank, 8, off_sig0_u32, aiv_id, slot, ep_u32, loc_u32)
                    _rs22_arrive(8); _rs22_wait(8)
                    if aiv_id < 8: _aiv_wait_aic(3); tp_push_sig_only_8aiv(rank, 5, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig); _rs24_poll(rank, 5, off_sig0_u32, aiv_id, slot, ep_u32, loc_u32)
                    _rs22_arrive(9)
                    if aiv_id >= 8:
                        tp_rs_ring4_comp_m10(Out, rs_ring, rs_acc, rs_out, rs_zero, ub_rs_v, ub_rs_h, ub_ssl, aiv_id - 8, rank, 4, 4, 56, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7, chunk=2048)
                    _rs22_wait(9)
                    if aiv_id < ready:
                        pre = _rs_ring4_src(ub_rs_v, aiv_id, rank, slot_p_bf, 3584)
                        T.copy(pb0[pre : pre + 3584], rs_ring[0, :3584], l2_cache_ctrl="normal_fv"); T.ascend_set_flag("MTE2_V", 0)
                        T.copy(pb1[pre : pre + 3584], rs_ring[1, :3584], l2_cache_ctrl="notalloc_clean"); T.ascend_set_flag("MTE2_V", 1)
                        T.copy(pb2[pre : pre + 3584], rs_ring[2, :3584], l2_cache_ctrl="notalloc_clean"); T.ascend_set_flag("MTE2_V", 2)
                    if aiv_id < 8: _aiv_wait_aic(9); tp_push_sig_only_8aiv(rank, 4, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig); _rs24_poll(rank, 4, off_sig0_u32, aiv_id, slot, ep_u32, loc_u32)
                    _rs22_arrive(4)
                    tp_rs_ring4_comp_m10(Out, rs_ring, rs_acc, rs_out, rs_zero, ub_rs_v, ub_rs_h, ub_ssl, aiv_id, rank, 8, 8, 64, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7, chunk=3584, nv_full=nv, ready_count=ready)
                    if aiv_id == 0: Epoch[0] = T.Cast("int64", ep)
                else:
                    ub_lcoef = _u(12288, (n_h * 12 * 6, 16), "float32", n_h * 4608)
                    F0 = 12288 + n_h * 4608
                    ub_filters = _u(F0, (144, HEAD_DIM), "bfloat16", 36864)
                    ub_pc_valid, ub_pc_nv = _u(F0 + 36864, ((1, 128) if n_h == 2 else (n_h, 64)), "int32", 1024), _u(F0 + 37888, (8,), "int32", 32)
                    if PERSIST_RAWV:
                        ub_rawv = _u(F0 + 38144, (n_h * N_HEADS, 6, HEAD_DIM), "bfloat16", n_h * 18432)
                        S0 = F0 + 38144 + n_h * 18432
                    else:
                        ub_rawv = _u(F0 + 38144, (1, 6, HEAD_DIM), "bfloat16", 1536)
                        S0 = F0 + 39680
                    ub_ag_u8, ub_ag_bf = _u(S0, (65536,), "uint8", 65536), _u(S0, (32768,), "bfloat16", 65536)
                    pc_st, pc_rk, pc_rv = _u(S0, (2 * 16384,), st_dt, 65536), _u(S0 + 65536, (2 * 768,), "bfloat16", 3072), _u(S0 + 68608, (2 * 768,), "bfloat16", 3072)
                    pc_gk, pc_bt, pc_sc, pc_dum, pc_st_f32 = _u(S0 + 71680, (2 * 768,), "float32", 6144), _u(S0 + 77824, (2 * 64,), "float32", 512), _u(S0 + 78336, (2560,), "float32", 10240), _u(S0 + 88576, (64,), "float32", 256), _u(S0 + 88832, (16384,), "float32", 65536)
                    pc_st2, pc_rkv, pc_rvv, pc_gkv = T.view(pc_st, (2, 16384), st_dt), T.view(pc_rk, (2, 6, 128), "bfloat16"), T.view(pc_rv, (2, 6, 128), "bfloat16"), T.view(pc_gk, (2, 6, 128), "float32")
                    sa_qkv_3h, sa_cs_3h, sa_dec_3h = _u(S0, (2, 3, 6, 384), "bfloat16", 27648), _u(S0 + 27648, (2, 3, 3, 384), "bfloat16", 13824), _u(S0 + 41472, (2, 6, 384), "bfloat16", 9216)
                    sa_beta, sa_acts, sa_g = _u(S0 + 50688, (8, 16), "bfloat16", 256), _u(S0 + 50944, (2, 3, 6, 128), "bfloat16", 9216), _u(S0 + 60160, (2, 6, 128), "float32", 6144)
                    sa_b, sa_kq, sa_qknorm = _u(S0 + 66304, (2, 16), "float32", 128), _u(S0 + 66432, (2, 16, 128), st_dt, 8192), _u(S0 + 74624, (64,), "float32", 256)
                    sa_kq_lo_6 = _u(188416, (2, 16, 128), "float16", 8192) if st_dt == "float16" else None
                    sa_inv_6 = _u(196608, (2, 16), "float32", 128) if st_dt == "float16" else None
                    cd_inv_6 = _u(186368, (N_HEADS, 16), "float32", 768) if st_dt == "float16" else None
                    IS_128 = (n_h == 2)
                    _load_sanitize_slot_ub(ConvSlots, ub_csl, B, pad_slot_id, pool_c)
                    _load_sanitize_slot_ub(SsmSlots, ub_ssl, B, pad_slot_id, pool_s)
                    T.ascend_set_flag("MTE2_S", 0); T.ascend_wait_flag("MTE2_S", 0)
                    if in_is_bf16: tp_ag_push_bf16_48aiv(X_bf16, ub_ag_u8, aiv_id, rank, scale_alg, base_x, base_sc, b_local, ub_csl, ub_ssl, pad_slot_id, p0, p1, p2, p3, p4, p5, p6, p7, phase_k=0, pool_c=pool_c, pool_s=pool_s)
                    else: tp_ag_push_fp8_kslice_m10(X_loc, SC_loc, ub_ag_u8, aiv_id, rank, 0, base_x, base_sc, b_local, ub_csl, ub_ssl, pad_slot_id, p0, p1, p2, p3, p4, p5, p6, p7, pool_c=pool_c, pool_s=pool_s)
                    aiv_sync_inter(12)
                    tp_push_barrier_8aiv(rank, 0, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig, ub_poll)
                    if aiv_id == 0: T.ascend_cross_core_set_flag(4, "PIPE_S", 0)
                    _load_sanitize_slot_ub(RingSlots, ub_rsl, B, pad_slot_id, pool_r)
                    T.copy(NumAcc[:], ub_nacc[:], l2_cache_ctrl="normal_fv")
                    _m10_ev("MTE2_V")
                    ub_vflag = _u(S0 + 65536, (B,), "int32", 1024)
                    vf_pc_meta_classify_m10(ub_nacc, ub_ssl, ub_rsl, ub_vflag, ub_meta_sum, n_h, 0, ub_csl, pad_slot_id, pool_c, pool_s, pool_r)
                    T.ascend_set_flag("V_S", 2); T.ascend_wait_flag("V_S", 2)
                    if not IS_128:
                        aiv_sync_inter(13)
                        if in_is_bf16:
                            tp_quant_local_bf16_64aiv_pp(X_bf16, X_loc, SC_loc, ub_ag_u8, aiv_id, rank, b_local, scale_alg, ub_csl, ub_ssl, pad_slot_id)
                            aiv_sync_inter(7)
                    sum_acc, max_acc_v = ub_meta_sum[0], ub_meta_sum[1]
                    if IS_128 and aiv_id == 0:
                        ub_sig[0] = T.if_then_else(sum_acc > 0, T.uint32(1), T.uint32(0))
                        T.ascend_set_flag("S_MTE3", 5); T.ascend_wait_flag("S_MTE3", 5)
                        T.copy(ub_sig[:8], loc_u32[off_sig0_u32 + slot * 2048 + 1888 : off_sig0_u32 + slot * 2048 + 1896], l2_cache_ctrl="normal_lv")
                        T.ascend_set_flag("MTE3_S", 5); T.ascend_wait_flag("MTE3_S", 5)
                    z0 = T.min(sum_acc, T.int32(0))
                    pc_is_dense = T.alloc_var("int32", init=T.int32(0))
                    h0_lo, h0_hi, steal1 = T.alloc_var("int32", init=T.int32(0)), T.alloc_var("int32", init=T.int32(0)), T.alloc_var("int32", init=T.int32(0))
                    rec_l2_0 = "normal_lv" if n_h <= 2 else "normal_fv"
                    rec_l2_1 = rec_l2_0
                    if sum_acc == 0:
                        _m10_ev("V_MTE2")
                        if IS_128:
                            if in_is_bf16: tp_ag_push_bf16_48aiv(X_bf16, ub_ag_u8, aiv_id, rank, scale_alg, base_x, base_sc, b_local, ub_csl, ub_ssl, pad_slot_id, p0, p1, p2, p3, p4, p5, p6, p7, phase_k=1)
                            else: tp_ag_push_fp8_kslice_m10(X_loc, SC_loc, ub_ag_u8, aiv_id, rank, 1, base_x, base_sc, b_local, ub_csl, ub_ssl, pad_slot_id, p0, p1, p2, p3, p4, p5, p6, p7)
                            aiv_sync_inter(13); tp_push_barrier_8aiv(rank, 10, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig, ub_poll)
                            if aiv_id == 0: T.ascend_cross_core_set_flag(4, "PIPE_S", 13)
                            if in_is_bf16: tp_ag_push_bf16_48aiv(X_bf16, ub_ag_u8, aiv_id, rank, scale_alg, base_x, base_sc, b_local, ub_csl, ub_ssl, pad_slot_id, p0, p1, p2, p3, p4, p5, p6, p7, phase_k=2)
                            else: tp_ag_push_fp8_half_m10(X_loc, SC_loc, ub_ag_u8, aiv_id, rank, 1, base_x, base_sc, b_local, ub_csl, ub_ssl, pad_slot_id, p0, p1, p2, p3, p4, p5, p6, p7)
                            aiv_sync_inter(12); tp_push_barrier_8aiv(rank, 1, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig, ub_poll)
                            if aiv_id == 0: T.ascend_cross_core_set_flag(4, "PIPE_S", 1)
                        else:
                            tp_ag_push_fp8_kslice_m10(X_loc, SC_loc, ub_ag_u8, aiv_id, rank, 1, base_x, base_sc, b_local, ub_csl, ub_ssl, pad_slot_id, p0, p1, p2, p3, p4, p5, p6, p7, push_sc_k1=in_is_bf16)
                            aiv_sync_inter(12); tp_push_barrier_8aiv(rank, 10, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig, ub_poll)
                            aiv_sync_inter(13)
                            if aiv_id == 0: T.ascend_cross_core_set_flag(4, "PIPE_S", 13)
                            if n_h == 1:
                                if aiv_id == 0: T.ascend_cross_core_set_flag(4, "PIPE_S", 14)
                            else:
                                for ha in tuple(range(1, n_h)):
                                    tp_ag_push_fp8_half_m10(X_loc, SC_loc, ub_ag_u8, aiv_id, rank, ha, base_x, base_sc, b_local, ub_csl, ub_ssl, pad_slot_id, p0, p1, p2, p3, p4, p5, p6, p7)
                                    aiv_sync_inter(12); tp_push_barrier_8aiv(rank, ha, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig, ub_poll)
                                    aiv_sync_inter(13)
                                    if aiv_id == 0: T.ascend_cross_core_set_flag(4, "PIPE_S", ha)
                    else:
                        if IS_128 and aiv_id < 16:
                            _m10_ev("V_MTE2")
                            tp_ag_push_wide16_k1_m10(X_bf16, X_loc, SC_loc, ub_ag_u8, aiv_id, rank, scale_alg, base_x, base_sc, b_local, ub_csl, ub_ssl, pad_slot_id, p0, p1, p2, p3, p4, p5, p6, p7, in_is_bf16=in_is_bf16)
                            tp_ag_barrier_sub_m1010(rank, 16, 0, 10, 13, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig)
                            tp_ag_push_wide16_half1_m10(X_bf16, X_loc, SC_loc, ub_ag_u8, aiv_id, rank, scale_alg, base_x, base_sc, b_local, ub_csl, ub_ssl, pad_slot_id, p0, p1, p2, p3, p4, p5, p6, p7, in_is_bf16=in_is_bf16)
                            tp_ag_barrier_sub_m1010(rank, 16, 1, 1, 1, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig)
                        if sum_acc == n_h * 64:
                            pc_is_dense = T.int32(1)
                            for hh in H_TUP: ub_pc_nv[hh] = T.int32(64)
                        else:
                            for hh in H_TUP:
                                nv_h = T.alloc_var("int32", init=T.int32(0))
                                vbase = ub_pc_nv[0] if IS_128 and hh == 1 else T.int32(0)
                                for jj in T.serial(64):
                                    ob_i = (((jj >> 2) & 7) * b_local) + hh * 8 + ((jj >> 5) * 4) + (jj & 3)
                                    if IS_128 or ub_vflag[ob_i] != 0:
                                        ub_pc_valid[0 if IS_128 else hh, vbase + nv_h] = ob_i; nv_h = nv_h + ub_vflag[ob_i]
                                ub_pc_nv[hh] = nv_h
                        _m10_ev("V_MTE2")
                        tot0 = ub_pc_nv[0] * N_HEADS
                        tot1 = (ub_pc_nv[1] * N_HEADS) if n_h >= 2 else T.int32(0)
                        if IS_128:
                            if aiv_id < 16:
                                _m10_ev("MTE3_MTE2")
                            steal1 = tot0 + T.max(tot1 - 768, T.int32(0))
                            cut6 = steal1 - steal1 * 1 // 6
                            p6_s = T.if_then_else(aiv_id < 16, cut6, T.int32(0))
                            p6_e = T.if_then_else(aiv_id < 16, T.if_then_else(aiv_id == 0, T.int32(0), steal1), cut6)
                            p6_w = T.if_then_else(aiv_id < 16, T.max(aiv_id - 1, T.int32(0)), aiv_id - 16)
                            p6_n = T.if_then_else(aiv_id < 16, T.int32(15), T.int32(48))
                            aiv_pc_half_pp_m10(rec_1d, RawK, RawV, RingG, RingBeta, ub_ssl, ub_rsl, ub_nacc, ub_pc_valid, pc_st, pc_st2, pc_rk, pc_rv, pc_gk, pc_bt, pc_sc, pc_st_f32, pc_rkv, pc_rvv, pc_gkv, 0, ring_l, b_local, pc_is_dense, p6_s, p6_e, p6_w, p6_n, use_f32_cache=True, rec_st_l2=rec_l2_0)
                        else:
                            if n_h == 1 and max_acc_v > 3 and tot0 >= 384: h0_lo, h0_hi = T.int32(32), T.int32(160)
                            if aiv_id < 24:
                                tp_ag_push_fp8_kslice24_m1010(X_loc, SC_loc, ub_ag_u8, aiv_id, rank, base_x, base_sc, b_local, ub_csl, ub_ssl, pad_slot_id, p0, p1, p2, p3, p4, p5, p6, p7, push_sc_k1=in_is_bf16)
                                tp_ag_barrier_sub_m1010(rank, 24, 0, 10, 13, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig)
                                for ha in tuple(range(1, min(n_h, 3))):
                                    tp_ag_push_fp8_wide24_m1010(X_loc, SC_loc, ub_ag_u8, aiv_id, rank, ha, base_x, base_sc, b_local, ub_csl, ub_ssl, pad_slot_id, p0, p1, p2, p3, p4, p5, p6, p7)
                                    tp_ag_barrier_sub_m1010(rank, 24, ha, ha, ha, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig)
                                if n_h == 1 and (h0_lo + h0_hi) > 0:
                                    _m10_ev("MTE3_MTE2")
                                    if aiv_id < 8: aiv_pc_half_pp_m10(rec_1d, RawK, RawV, RingG, RingBeta, ub_ssl, ub_rsl, ub_nacc, ub_pc_valid, pc_st, pc_st2, pc_rk, pc_rv, pc_gk, pc_bt, pc_sc, pc_st_f32, pc_rkv, pc_rvv, pc_gkv, 0, ring_l, b_local, pc_is_dense, tot0 - h0_lo, tot0, aiv_id, 8, use_f32_cache=True, rec_st_l2=rec_l2_0)
                                    else: aiv_pc_half_pp_m10(rec_1d, RawK, RawV, RingG, RingBeta, ub_ssl, ub_rsl, ub_nacc, ub_pc_valid, pc_st, pc_st2, pc_rk, pc_rv, pc_gk, pc_bt, pc_sc, pc_st_f32, pc_rkv, pc_rvv, pc_gkv, 0, ring_l, b_local, pc_is_dense, tot0 - h0_lo - h0_hi, tot0 - h0_lo, aiv_id - 8, 16, use_f32_cache=True, rec_st_l2=rec_l2_0)
                            else:
                                aiv_pc_half_pp_m10(rec_1d, RawK, RawV, RingG, RingBeta, ub_ssl, ub_rsl, ub_nacc, ub_pc_valid, pc_st, pc_st2, pc_rk, pc_rv, pc_gk, pc_bt, pc_sc, pc_st_f32, pc_rkv, pc_rvv, pc_gkv, 0, ring_l, b_local, pc_is_dense, T.int32(0), tot0 - h0_lo - h0_hi, aiv_id - 24, 40, use_f32_cache=True, rec_st_l2=rec_l2_0)
                        if not IS_128: aiv_sync_inter(14)
                        if n_h == 1:
                            if aiv_id == 0: T.ascend_cross_core_set_flag(4, "PIPE_S", 14)
                    if IS_128:
                        ub_cw_all = _u(S0, (18432,), "bfloat16", 36864)
                        T.copy(ConvW[:], ub_cw_all[:], l2_cache_ctrl="normal_fv")
                    T.copy(ConvAcc[:], ub_cacc[:], l2_cache_ctrl="normal_fv"); T.copy(ALog[:], ub_alog[:], l2_cache_ctrl="normal_fv")
                    T.copy(T.view(DtBias, shape=(N_HEADS, HEAD_DIM), dtype="float32")[:, :], ub_dtbias[:, :], l2_cache_ctrl="normal_fv")
                    if norm_is_bf16: T.copy(NormW[:], ub_normw_bf[:], l2_cache_ctrl="normal_fv")
                    else: T.copy(NormW[:], ub_normw[:], l2_cache_ctrl="normal_fv")
                    _m10_ev("MTE2_V"); T.ascend_set_flag("MTE2_S", 0); T.ascend_wait_flag("MTE2_S", 0)
                    if norm_is_bf16:
                        with T.SimdVF():
                            m32 = S_SIMD.pset(32, "PAT_ALL")
                            S_SIMD.vsts(ub_normw[0], _unpack_16_64(ub_normw_bf, 0, m32), m32, "NORM_B32")
                            S_SIMD.vsts(ub_normw[64], _unpack_16_64(ub_normw_bf, 64, m32), m32, "NORM_B32")
                    if IS_128:
                        vf_pre_deinterleave_convw_3h(ub_cw_all, ub_filters, 0, True)
                        _m10_ev("V_MTE2")
                    else:
                        ub_cw_tmp = _u(S0, (4608,), "bfloat16", 9216)
                        _aiv_load_convw_m10(ConvW, ub_cw_tmp, ub_filters)
                    cd_uw_3h = _u(S0, (2, 16, 384), "float32", 49152)
                    rs_recv, rs_out, rs_zero = _u(S0, (8, 3072), "bfloat16", 49152), _u(S0 + 49152, (3072,), "bfloat16", 6144), _u(S0 + 77184, (3072,), "bfloat16", 6144)
                    my_holes = T.alloc_var("int32", init=T.int32(0))
                    for u_h in T.serial(b_local):
                        if ub_ssl[rank * b_local + u_h] < 0: my_holes = T.int32(1)
                    if n_h == 1:
                        cd_gate_b, cd_q_b, cd_w = _u(S0 + 49152, (6, 6 * HEAD_DIM), "bfloat16", 9216), _u(S0 + 58368, (6, 6 * HEAD_DIM), "float8_e4m3fn", 4608), _u(S0 + 62976, (8, 6), "uint32", 256)
                        cd_zq, cd_zw = _u(S0 + 77184, (6, 6 * HEAD_DIM), "float8_e4m3fn", 4608), _u(S0 + 83328, (8, 6), "uint32", 256)
                        rs_zero_u32, cd_zw_u32 = _u(S0 + 77184, (1536,), "uint32", 6144), _u(S0 + 83328, (64,), "uint32", 256)
                        seq_in_q, b_start = aiv_id >> 1, (aiv_id & 1) * 2
                        h0_col, h0_sc = b_start * 384, b_start * 3
                        _aiv_wait_aic(0)
                        for q in (0, 1):
                            seq_s = q * 32 + seq_in_q
                            ob = ((seq_s % 32) // 4) * b_local + (seq_s // 32) * 4 + (seq_s % 4)
                            csl, ssl, rsl = ub_csl[ob], ub_ssl[ob], ub_rsl[ob]
                            if ssl >= 0:
                                ca_off = T.if_then_else(ub_cacc[ob] > 0, ub_cacc[ob] - 1, 0)
                                ca_off = T.if_then_else(ca_off <= conv_l - 3, ca_off, conv_l - 3)
                                _aiv_stagea_seq_m10(ConvState, WsQKV, WsDecay, WsBeta, RawV, RawK, RingG, RingBeta, WsKQ, sa_cs_3h, sa_qkv_3h, sa_dec_3h, sa_beta, ub_filters, ub_alog, ub_dtbias, sa_acts, ub_rawv, sa_g, sa_b, sa_kq, sa_qknorm, ub_lcoef, seq_s, csl, rsl, ca_off, b_start, h0_col, h0_sc, q * 6, 2, 6, c_save, lower_bound_val, True, WsKQ_lo=(WsKQ_lo if st_dt == "float16" else None), WsKQ_inv=(WsKQ_inv if st_dt == "float16" else None), sa_kq_lo=sa_kq_lo_6, sa_inv=sa_inv_6)
                            elif csl >= 0:
                                ca_off = T.if_then_else(ub_cacc[ob] > 0, ub_cacc[ob] - 1, 0)
                                ca_off = T.if_then_else(ca_off <= conv_l - 3, ca_off, conv_l - 3)
                                _aiv_stagea_conv_only_m10(ConvState, WsQKV, sa_cs_3h, sa_qkv_3h, seq_s, csl, ca_off, b_start, 2, c_save)
                            _aiv_barrier_and_wake_aic(4 + q, 0 + q)
                        with T.SimdVF():
                            m32 = S_SIMD.pset(32, "PAT_ALL"); zu = S_SIMD.vdup(T.uint32(0), "uint32")
                            for zi in range(24): S_SIMD.vsts(rs_zero_u32[zi * 64], zu, m32)
                            S_SIMD.vsts(cd_zw_u32[0], zu, m32)
                        _m10_ev("V_MTE3")
                        for q in T.serial(2 + z0):
                            if q == 0: _aiv_wait_aic(4)
                            else: _aiv_wait_aic(5)
                            seq_s = q * 32 + seq_in_q
                            ob = ((seq_s % 32) // 4) * b_local + (seq_s // 32) * 4 + (seq_s % 4)
                            csl, ssl, rsl = ub_csl[ob], ub_ssl[ob], ub_rsl[ob]
                            row0 = seq_s * 6
                            if (csl < 0) or (ssl < 0):
                                T.copy(cd_zq[:, :], WsYgFP8[row0 : row0 + 6, h0_col : h0_col + 6 * HEAD_DIM], l2_cache_ctrl="normal_lv")
                                T.copy(cd_zw[0:6, :], WsYgSc[row0 : row0 + 6, h0_sc : h0_sc + 6], l2_cache_ctrl="normal_lv")
                            else:
                                _aiv_stagecd_core_m10(WsGate, WsUW3h, RawV, cd_gate_b, cd_uw_3h, cd_gate_b, ub_lcoef, ub_rawv, ub_normw, cd_q_b, cd_w, seq_s, rsl, row0, b_start, h0_col, h0_sc, q * 6, z0, 2, 6, scale_val, rms_norm_eps, scale_alg, True, WsKQ_inv=(WsKQ_inv if st_dt == "float16" else None), cd_inv=cd_inv_6)
                                T.copy(cd_q_b[:, :], WsYgFP8[row0 : row0 + 6, h0_col : h0_col + 6 * HEAD_DIM], l2_cache_ctrl="normal_lv")
                                T.copy(cd_w[0:6, :], WsYgSc[row0 : row0 + 6, h0_sc : h0_sc + 6], l2_cache_ctrl="normal_lv")
                                _m10_ev("MTE3_V"); _m10_ev("V_MTE2")
                            T.ascend_pipe_barrier("PIPE_MTE3")
                            if q == 0: _aiv_barrier_and_wake_aic(8, 2)
                            else: _aiv_barrier_and_wake_aic(9, 3)
                        if aiv_id < 8:
                            _aiv_wait_aic(8)
                            tp_push_barrier_8aiv(rank, 8, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig, ub_poll)
                        aiv_sync_inter(5)
                        rs_recv_f, rs_out_f, rs_zero_f = _u(16384, (8, 3072), "bfloat16", 49152), _u(114688, (3072,), "bfloat16", 6144), _u(122880, (3072,), "bfloat16", 6144)
                        with T.SimdVF():
                            m16 = S_SIMD.pset(16, "PAT_ALL"); zb = S_SIMD.vdup(T.bfloat16(0.0), "bfloat16")
                            for zi in range(24): S_SIMD.vsts(rs_zero_f[zi * 128], zb, m16, "NORM_B16")
                        _m10_ev("V_MTE3")
                        if aiv_id < 8:
                            _aiv_wait_aic(9)
                            tp_push_barrier_8aiv(rank, 4, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig, ub_poll)
                        else:
                            tp_rs_quarter_56_m10(Out, rs_recv_f, rs_out_f, rs_zero_f, aiv_id - 8, rank, 0, my_holes, b_local, pad_slot_id, ub_csl, ub_ssl, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7)
                        aiv_sync_inter(4)
                        if aiv_id >= 8:
                            tp_rs_quarter_56_m10(Out, rs_recv_f, rs_out_f, rs_zero_f, aiv_id - 8, rank, 1, my_holes, b_local, pad_slot_id, ub_csl, ub_ssl, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7)
                    else:
                        cd_gate_all, cd_q_all, cd_w = _u(S0 + 49152, (6, P_DIM), "bfloat16", 18432), _u(S0 + 67584, (6, P_DIM), "float8_e4m3fn", 9216), _u(S0 + 76800, (8, N_HEADS), "uint32", 384)
                        cd_zq, cd_zw, cd_v = _u(S0 + 77184, (6, P_DIM), "float8_e4m3fn", 9216), _u(S0 + 86400, (8, N_HEADS), "uint32", 384), _u(S0 + 86784, (2, 6, 128), "bfloat16", 3072)
                        cd_zq_u32, cd_zw_u32 = T.view(cd_zq, shape=(2304,), dtype="uint32"), T.view(cd_zw, shape=(96,), dtype="uint32")
                        for h in T.serial(n_h + z0):
                            seq_s = h * 64 + aiv_id
                            ob = ((seq_s % 32) // 4) * b_local + (seq_s // 32) * 4 + (seq_s % 4)
                            csl, ssl, rsl = ub_csl[ob], ub_ssl[ob], ub_rsl[ob]
                            ca_off = T.min(T.if_then_else(ub_cacc[ob] > 0, ub_cacc[ob] - 1, 0), conv_l - 3)
                            if IS_128 and ssl >= 0 and csl >= 0:
                                for br in T.serial(3): T.copy(ConvState[csl, ca_off : ca_off + 3, br * P_DIM : br * P_DIM + 384], sa_cs_3h[0, br, :, :], l2_cache_ctrl="notalloc_keep")
                            if h == 0: _aiv_wait_aic(0)
                            elif h == 1: _aiv_wait_aic(1)
                            elif n_h == 4 and h == 2: _aiv_wait_aic(2)
                            elif n_h == 4: _aiv_wait_aic(3)
                            if IS_128:
                                if h == 0: aiv_sync_inter(0)
                                else: aiv_sync_inter(1)
                            if ssl >= 0:
                                _aiv_stagea_seq_m10(ConvState, WsQKV, WsDecay, WsBeta, RawV, RawK, RingG, RingBeta, WsKQ, sa_cs_3h, sa_qkv_3h, sa_dec_3h, sa_beta, ub_filters, ub_alog, ub_dtbias, sa_acts, ub_rawv, sa_g, sa_b, sa_kq, sa_qknorm, ub_lcoef, seq_s, csl, rsl, ca_off, 0, 0, 0, h * 12, 4, N_HEADS, c_save, lower_bound_val, PERSIST_RAWV, preloaded_cs0=IS_128, WsKQ_lo=(WsKQ_lo if st_dt == "float16" else None), WsKQ_inv=(WsKQ_inv if st_dt == "float16" else None), sa_kq_lo=sa_kq_lo_6, sa_inv=sa_inv_6)
                            elif csl >= 0:
                                _aiv_stagea_conv_only_m10(ConvState, WsQKV, sa_cs_3h, sa_qkv_3h, seq_s, csl, ca_off, 0, 4, c_save)
                            if IS_128:
                                T.ascend_pipe_barrier("PIPE_MTE3")
                                if h == 0: T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4)
                                else: T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 5)
                            else:
                                if h == 0: _aiv_barrier_and_wake_aic(4, 0)
                                elif h == 1: _aiv_barrier_and_wake_aic(5, 1)
                                elif n_h == 4 and h == 2: _aiv_barrier_and_wake_aic(6, 0)
                                elif n_h == 4: _aiv_barrier_and_wake_aic(7, 1)
                            if n_h == 4 and h == 0 and sum_acc > 0:
                                tp_ag_push_fp8_half_m10(X_loc, SC_loc, ub_ag_u8, aiv_id, rank, 3, base_x, base_sc, b_local, ub_csl, ub_ssl, pad_slot_id, p0, p1, p2, p3, p4, p5, p6, p7)
                                aiv_sync_inter(12); tp_push_barrier_8aiv(rank, 3, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig, ub_poll); aiv_sync_inter(13)
                                if aiv_id == 0: T.ascend_cross_core_set_flag(4, "PIPE_S", 3)
                            if h + 1 < n_h and sum_acc > 0:
                                st_pc = T.if_then_else(h == 0, steal1, T.int32(0)) if IS_128 else T.int32(0)
                                aiv_pc_half_pp_m10(rec_1d, RawK, RawV, RingG, RingBeta, ub_ssl, ub_rsl, ub_nacc, ub_pc_valid, pc_st, pc_st2, pc_rk, pc_rv, pc_gk, pc_bt, pc_sc, pc_st_f32, pc_rkv, pc_rvv, pc_gkv, (0 if IS_128 else h + 1), ring_l, b_local, pc_is_dense, st_pc, ((ub_pc_nv[0] + ub_pc_nv[1]) * N_HEADS if IS_128 else ub_pc_nv[h + 1] * N_HEADS), aiv_id, 64, use_f32_cache=True, rec_st_l2=rec_l2_1)
                                aiv_sync_inter(14)
                            if IS_128 and h == 0 and sid == 0: T.ascend_cross_core_set_flag(4, "PIPE_S", 14)
                        with T.SimdVF():
                            m32 = S_SIMD.pset(32, "PAT_ALL"); zu = S_SIMD.vdup(T.uint32(0), "uint32")
                            for zi in range(36): S_SIMD.vsts(cd_zq_u32[zi * 64], zu, m32)
                            S_SIMD.vsts(cd_zw_u32[0], zu, m32); S_SIMD.vsts(cd_zw_u32[32], zu, m32)
                        _m10_ev("V_MTE3")
                        recv6 = _u(188416, (8, 2048), "bfloat16", 32768)
                        for h in T.serial(n_h + z0):
                            seq_s = h * 64 + aiv_id
                            ob = ((seq_s % 32) // 4) * b_local + (seq_s // 32) * 4 + (seq_s % 4)
                            csl, ssl, rsl = ub_csl[ob], ub_ssl[ob], ub_rsl[ob]
                            row0 = seq_s * 6
                            if IS_128:
                                if (csl >= 0) and (ssl >= 0): T.copy(WsGate[row0 : row0 + 6, :], cd_gate_all[:, :], l2_cache_ctrl="normal_fv")
                                if ssl >= 0:
                                    if h == 0: _aiv_wait_aic(10)
                                    else: _aiv_wait_aic(11)
                            if not IS_128 or (csl < 0) or (ssl < 0):
                                if h == 0: _aiv_wait_aic(4)
                                elif h == 1: _aiv_wait_aic(5)
                                elif n_h == 4 and h == 2: _aiv_wait_aic(6)
                                elif n_h == 4: _aiv_wait_aic(7)
                            if (csl < 0) or (ssl < 0):
                                if h == n_h - 1 and aiv_id < 8:
                                    _aiv_wait_aic(12); tp_push_sig_only_8aiv(rank, 8, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig)
                                if IS_128x6 and h == n_h - 1: _early_m14(rank, off_sig0_u32, aiv_id, slot, ep_u32, loc_u32, recv6, recv6, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7, first_phase=8)
                                if IS_128: _aiv_store_yg_rc4_m10(cd_zq, cd_zw, WsYgFP8, WsYgSc, ob, b_local)
                                else:
                                    T.copy(cd_zq[:, :], WsYgFP8[row0 : row0 + 6, :], l2_cache_ctrl="normal_lv")
                                    T.copy(cd_zw[0:6, :], WsYgSc[row0 : row0 + 6, :], l2_cache_ctrl="normal_lv")
                            else:
                                _aiv_stagecd_core_m10(WsGate, WsUW3h, RawV, cd_gate_all, cd_uw_3h, cd_v, ub_lcoef, ub_rawv, ub_normw, cd_q_all, cd_w, seq_s, rsl, row0, 0, 0, 0, h * 12, z0, 4, N_HEADS, scale_val, rms_norm_eps, scale_alg, PERSIST_RAWV, True, T.if_then_else(h == n_h - 1, T.int32(1), T.int32(0)), aiv_id, rank, off_sig0_u32, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig, WsDecay=WsDecay, preloaded_gate=IS_128, pre6=IS_128x6, early=recv6, slot_p_bf=slot_p_bf, pb0=pb0, pb1=pb1, pb2=pb2, pb3=pb3, pb4=pb4, pb5=pb5, pb6=pb6, pb7=pb7, WsKQ_inv=(WsKQ_inv if st_dt == "float16" else None), cd_inv=cd_inv_6)
                                if IS_128: _aiv_store_yg_rc4_m10(cd_q_all, cd_w, WsYgFP8, WsYgSc, ob, b_local)
                                else:
                                    T.copy(cd_q_all[:, :], WsYgFP8[row0 : row0 + 6, :], l2_cache_ctrl="normal_lv")
                                    T.copy(cd_w[0:6, :], WsYgSc[row0 : row0 + 6, :], l2_cache_ctrl="normal_lv")
                                _m10_ev("MTE3_V"); _m10_ev("V_MTE2")
                            T.ascend_pipe_barrier("PIPE_MTE3")
                            if h == 0: _aiv_barrier_and_wake_aic(8, 2)
                            elif h == 1: _aiv_barrier_and_wake_aic(9, 3)
                            elif n_h == 4 and h == 2: _aiv_barrier_and_wake_aic(10, 2)
                            elif n_h == 4: _aiv_barrier_and_wake_aic(11, 3)
                        if IS_128:
                            rs_out2 = _u(8192, (2, 2048), "bfloat16", 8192)
                            rs_zero_f = _u(16384, (2048,), "bfloat16", 4096)
                            with T.SimdVF():
                                m16 = S_SIMD.pset(16, "PAT_ALL"); zb = S_SIMD.vdup(T.bfloat16(0.0), "bfloat16")
                                for zi in range(16): S_SIMD.vsts(rs_zero_f[zi * 128], zb, m16, "NORM_B16")
                            _m10_ev("V_MTE3")
                            rs_recv2_pre = _u(188416, (1, 8, 2048), "bfloat16", 32768)
                            if aiv_id < 8: _aiv_wait_aic(8); tp_push_barrier_8aiv(rank, 4, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig, ub_poll)
                            _rs22_arrive(4)
                            if aiv_id >= 8: tp_rs_tile_pp_m10(Out, rs_recv2_pre, rs_out2, rs_zero_f, aiv_id - 8, rank, 0, 1, 56, my_holes, b_local, pad_slot_id, ub_csl, ub_ssl, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7)
                            _rs22_wait(4)
                            rs_recv2 = _u(122880, (2, 8, 2048), "bfloat16", 65536)
                            if aiv_id < 8: _aiv_wait_aic(3); tp_push_barrier_8aiv(rank, 6, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig, ub_poll)
                            _rs22_arrive(5)
                            if aiv_id >= 8: tp_rs_tile_pp_m10(Out, rs_recv2, rs_out2, rs_zero_f, aiv_id - 8, rank, 1, 2, 56, my_holes, b_local, pad_slot_id, ub_csl, ub_ssl, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7)
                            _rs22_wait(5)
                            tp_rs_tile_pp_m10(Out, rs_recv2, rs_out2, rs_zero_f, aiv_id, rank, 3, 3, 64, my_holes, b_local, pad_slot_id, ub_csl, ub_ssl, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7, off_sig0_u32=off_sig0_u32, slot=slot, ep_u32=ep_u32, sym_u32=SYM_MAX_U32, loc_u32=loc_u32, PeerPtrs=PeerPtrs, ub_sig=ub_sig, ub_poll=ub_poll)
                        else:
                            rs_recv_f, rs_out_f, rs_zero_f = _u(16384, (8, 3072), "bfloat16", 49152), _u(114688, (3072,), "bfloat16", 6144), _u(122880, (3072,), "bfloat16", 6144)
                            with T.SimdVF():
                                m16 = S_SIMD.pset(16, "PAT_ALL"); zb = S_SIMD.vdup(T.bfloat16(0.0), "bfloat16")
                                for zi in range(24): S_SIMD.vsts(rs_zero_f[zi * 128], zb, m16, "NORM_B16")
                            _m10_ev("V_MTE3")
                            tp_poll_only_8aiv(8, off_sig0_u32, aiv_id, slot, ep_u32, loc_u32)
                            aiv_sync_inter(5)
                            for wf, ph, qs, nq, ib in ((8, 4, 0, 1, 4), (9, 5, 1, 1, 5), (10, 6, 2, 2, 4), (11, 7, 4, 2, 5)):
                                if aiv_id < 8: _aiv_wait_aic(wf); tp_push_barrier_8aiv(rank, ph, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig, ub_poll)
                                else:
                                    for sub_q in T.serial(nq): tp_rs_quarter_56_m10(Out, rs_recv_f, rs_out_f, rs_zero_f, aiv_id - 8, rank, qs + sub_q, my_holes, b_local, pad_slot_id, ub_csl, ub_ssl, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7)
                                aiv_sync_inter(ib)
                            if aiv_id >= 8:
                                for sub_q in T.serial(2): tp_rs_quarter_56_m10(Out, rs_recv_f, rs_out_f, rs_zero_f, aiv_id - 8, rank, 6 + sub_q, my_holes, b_local, pad_slot_id, ub_csl, ub_ssl, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7)
                    aiv_sync_inter(6)
                    if aiv_id == 0: Epoch[0] = T.Cast("int64", ep)
    return tilelang.compile(
        megakda_m10_turbo_kernel, target="ascend", out_idx=None, pass_configs=_PASS_CONFIGS_NOREUSE, compile_flags=_COMPILE_FLAGS
    )
# Two 256-row stripes let the first reduce-scatter overlap the remaining output projection.
_SPECIAL = ((64, 8), (128, 4))
@lru_cache(maxsize=96)
def _compile_megakda_m10_dynamic(ws: int, weight_nd: bool, in_is_bf16: bool, norm_is_bf16: bool, ga_nd: bool = True, fb_nd: bool = True, gb_nd: bool = True, fixed_b: int = 0, fixed_s: int = 0, st_dt: str = "bfloat16", c_dt: str = "int32", s_dt: str = "int32", r_dt: str = "int32"):
    B_sym, loc_rows_sym = T.symbolic("B_sym"), T.symbolic("loc_rows_sym")
    conv_l, ring_l = T.symbolic("conv_l"), T.symbolic("ring_l")
    pool_c, pool_s, pool_r, p_elems = T.symbolic("pool_c"), T.symbolic("pool_s"), T.symbolic("pool_r"), T.symbolic("p_elems")
    stripes = 2 if fixed_b * fixed_s == 512 else 1
    M_CAP = _DYN_M_CAP
    is_tp = (ws > 1)
    h_sc, norm_dt = H_DIM // 32, ("bfloat16" if norm_is_bf16 else "float32")
    warm_c = (2 if in_is_bf16 else 1) if is_tp else (2 if in_is_bf16 else 0)
    SYM_MAX_U8, SYM_MAX_BF, SYM_MAX_U32 = 1 << 29, 1 << 28, 1 << 27
    _tw_qkv = lambda: T.Tensor((QKV_N, H_DIM), "float8_e4m3fn") if weight_nd else T.Tensor((H_DIM // 32, QKV_N, 32), "uint8")
    _tw_r = lambda: T.Tensor((R_DIM, H_DIM), "float8_e4m3fn") if weight_nd else T.Tensor((H_DIM // 32, R_DIM, 32), "uint8")
    _tw_ga = lambda: T.Tensor((R_DIM, H_DIM), "float8_e4m3fn") if ga_nd else T.Tensor((H_DIM // 32, R_DIM, 32), "uint8")
    _tw_beta = lambda: T.Tensor((N_HEADS, H_DIM), "float8_e4m3fn") if weight_nd else T.Tensor((H_DIM // 32, N_BETA_PAD, 32), "uint8")
    _tw_fb = lambda: T.Tensor((P_DIM, R_DIM), "bfloat16") if fb_nd else T.Tensor((R_DIM // 16, P_DIM, 16), "bfloat16")
    _tw_gb = lambda: T.Tensor((P_DIM, R_DIM), "bfloat16") if gb_nd else T.Tensor((R_DIM // 16, P_DIM, 16), "bfloat16")
    _tw_o = lambda: T.Tensor((H_DIM, P_DIM), "float8_e4m3fn") if weight_nd else T.Tensor((P_DIM // 32, H_DIM, 32), "uint8")
    @T.prim_func
    def megakda_m10_dynamic_kernel(
        X_bf16: T.Tensor((loc_rows_sym * H_DIM,), "bfloat16"), X_loc: T.Tensor((loc_rows_sym * H_DIM,), "uint8"), SC_loc: T.Tensor((loc_rows_sym * h_sc,), "uint8"),
        W_qkv: _tw_qkv(), SW_qkv: T.Tensor((QKV_N, SF_H_PAIRS), "uint16"), W_fa: _tw_r(), SW_fa: T.Tensor((R_DIM, SF_H_PAIRS), "uint16"),
        W_ga: _tw_ga(), SW_ga: T.Tensor((R_DIM, SF_H_PAIRS), "uint16"), W_beta: _tw_beta(), SW_beta: T.Tensor((N_HEADS, SF_H_PAIRS), "uint16"),
        W_fb: _tw_fb(), W_gb: _tw_gb(), W_o: _tw_o(), SW_o: T.Tensor((H_DIM, SF_P_PAIRS), "uint16"),
        ConvW: T.Tensor((3 * P_DIM * 4,), "bfloat16"), NormW: T.Tensor((HEAD_DIM,), norm_dt), ALog: T.Tensor((N_HEADS,), "float32"), DtBias: T.Tensor((P_DIM,), "float32"),
        ConvState: T.Tensor((pool_c, conv_l, 3 * P_DIM), "bfloat16"), RecState: T.Tensor((pool_s, N_HEADS, HEAD_DIM, HEAD_DIM), st_dt),
        RawV: T.Tensor((pool_r, N_HEADS, ring_l, HEAD_DIM), "bfloat16"), RawK: T.Tensor((pool_r, N_HEADS, ring_l, HEAD_DIM), "bfloat16"),
        RingG: T.Tensor((pool_r, N_HEADS, ring_l, HEAD_DIM), "float32"), RingBeta: T.Tensor((pool_r, N_HEADS, ring_l), "float32"),
        ConvSlots: T.Tensor((B_sym,), c_dt), SsmSlots: T.Tensor((B_sym,), s_dt), RingSlots: T.Tensor((B_sym,), r_dt), ConvAcc: T.Tensor((B_sym,), "int32"), NumAcc: T.Tensor((B_sym,), "int32"),
        Out: T.Tensor((loc_rows_sym * H_DIM,), "bfloat16"),
        WsX: T.Tensor((M_CAP, H_DIM), "float8_e4m3fn"), WsSc: T.Tensor((M_CAP, SF_H_PAIRS), "uint16"),
        WsQKV: T.Tensor((M_CAP, QKV_N), "bfloat16"), WsFa: T.Tensor((M_CAP, R_DIM), "bfloat16"), WsGa: T.Tensor((M_CAP, R_DIM), "bfloat16"),
        WsBeta: T.Tensor((M_CAP, N_BETA_PAD), "bfloat16"), WsDecay: T.Tensor((M_CAP, P_DIM), "bfloat16"), WsGate: T.Tensor((M_CAP, P_DIM), "bfloat16"),
        WsKQ: T.Tensor((256, 4, 48, HEAD_DIM), st_dt), WsKQ_lo: T.Tensor((256, 4, 48, HEAD_DIM), st_dt), WsKQ_inv: T.Tensor((256, N_HEADS, 16), "float32"), WsUW3h: T.Tensor((256, 4, 16, 384), "float32"),
        WsAM: T.Tensor((256, N_HEADS, 8, 16), "float32"),
        WsYgFP8: T.Tensor((M_CAP, P_DIM), "float8_e4m3fn"), WsYgSc: T.Tensor((M_CAP, N_HEADS), "uint32"),
        Epoch: T.Tensor((1,), "int64"),
        scale_val: T.float32, lower_bound_val: T.float32, rms_norm_eps: T.float32, pad_slot_id: T.int32, rank: T.int32, scale_alg: T.int32,
        off_x0: T.int32, x_bytes: T.int32, off_sc0: T.int32, sc_bytes: T.int32, off_p0_bf: T.int32, off_sig0_u32: T.int32,
        MyPP: T.Tensor((2, p_elems), "bfloat16"), PeerPtrs: T.Tensor((8,), "int64"),
        B_rt: T.int32, b_local_rt: T.int32, S_rt: T.int32,
    ):
        with T.MixedKernel(CUBE_CORES, sids=2) as (bx, sid):
            with T.Cube():
                b_c = T.int32(fixed_b) if fixed_b else T.max(T.int32(1), T.min(B_sym, T.int32(256)))
                s_c = T.int32(fixed_s) if fixed_b == 128 else T.max(T.int32(1), T.min(S_rt, T.int32(8)))
                M_rt = T.int32(fixed_b * fixed_s) if fixed_b else b_c * s_c
                ep_c = T.alloc_var("uint64", init=T.Cast("uint64", Epoch[0]) + T.uint64(1))
                slot_c = T.Cast("int32", ep_c & T.uint64(1))
                yg_sc_u16 = T.view(WsYgSc, shape=(M_CAP, SF_P_PAIRS), dtype="uint16")
                rec_4d = T.view(RecState, shape=(pool_s, 4, 384, HEAD_DIM), dtype=st_dt)
                tail_pp = T.make_tensor_from_addr(T.access_ptr(WsQKV[0, 0], "rw", extent=128 * H_DIM * 2), (128, H_DIM), "bfloat16")
                banks, sf = T.alloc_l1((29, 64, 256), "float8_e4m3fn"), T.alloc_l1((192, 128), "uint16")
                a0, b0 = T.alloc_l0a((2, 256, 128), "float8_e4m3fn"), T.alloc_l0b((2, 256, 128), "float8_e4m3fn")
                sa0, sb0, acc = T.alloc_l0a_sf(a0), T.alloc_l0b_sf(b0), T.alloc_l0c((192, 336), "float32")
                T.set_mmad_direction("n")
                if fixed_b * fixed_s == 512:
                    cube_m10_warm_wqkv(W_qkv, W_fa, W_ga, W_fb, W_gb, banks, bx, 0, SW_qkv, SW_fa, SW_ga, SW_beta, weight_nd, True, 128, False)
                elif warm_c > 0: cube_m10_warm_wqkv(W_qkv, W_fa, W_ga, W_fb, W_gb, banks, bx, warm_c)
                if is_tp:
                    _aic_wait_aiv0(bx, 0, 0)
                    x_in_f8 = T.make_tensor_from_addr(PeerPtrs[rank] + T.Cast("int64", off_x0 + slot_c * x_bytes), (M_CAP, H_DIM), "float8_e4m3fn")
                    sc_in_u16 = T.make_tensor_from_addr(PeerPtrs[rank] + T.Cast("int64", off_sc0 + slot_c * sc_bytes), (M_CAP, SF_H_PAIRS), "uint16")
                    out_dst = T.StridedTensor((2, M_CAP, H_DIM), (p_elems, H_DIM, 1), "bfloat16", data=MyPP.data)
                    out_sl = slot_c
                else:
                    _aic_wait_aiv(0)
                    x_in_f8, sc_in_u16 = WsX, WsSc
                    out_dst = T.make_tensor_from_addr(T.access_ptr(Out[0], "rw", extent=loc_rows_sym * H_DIM * 2), (1, M_CAP, H_DIM), "bfloat16")
                    out_sl = T.int32(0)
                if fixed_b * fixed_s == 512:
                    for ti in (0, 1):
                        row0 = ti * 256
                        cube_m10_qkv_aux(x_in_f8, sc_in_u16, W_qkv, SW_qkv, W_fa, SW_fa, W_ga, SW_ga, W_beta, SW_beta, W_fb, W_gb, WsQKV, WsBeta, WsFa, WsGa, WsDecay, WsGate, banks, sf, a0, b0, sa0, sb0, acc, bx, row0, m_half=128, weight_nd=weight_nd, w_l2=("normal_lv" if ti == 0 else "notalloc_clean"), out_l2="normal_lv", wait_k8_fid=(13 if ti == 0 else -1), reload_sw=(ti == 0), preloaded_qkv0=(ti == 0), ga_nd=ga_nd, fb_nd=fb_nd, gb_nd=gb_nd)
                        if ti == 0: _aic_barrier_and_wake_aiv(1, 3)
                elif M_rt <= 64:
                    cube_m10_qkv_aux(x_in_f8, sc_in_u16, W_qkv, SW_qkv, W_fa, SW_fa, W_ga, SW_ga, W_beta, SW_beta, W_fb, W_gb, WsQKV, WsBeta, WsFa, WsGa, WsDecay, WsGate, banks, sf, a0, b0, sa0, sb0, acc, bx, T.int32(0), m_half=32, weight_nd=weight_nd, w_l2="normal_lv", out_l2="normal_lv", wait_k8_fid=(13 if is_tp else -1), do_wait_k8=T.int32(1), ga_nd=ga_nd, fb_nd=fb_nd, gb_nd=gb_nd)
                elif M_rt <= 128:
                    cube_m10_qkv_aux(x_in_f8, sc_in_u16, W_qkv, SW_qkv, W_fa, SW_fa, W_ga, SW_ga, W_beta, SW_beta, W_fb, W_gb, WsQKV, WsBeta, WsFa, WsGa, WsDecay, WsGate, banks, sf, a0, b0, sa0, sb0, acc, bx, T.int32(0), m_half=64, weight_nd=weight_nd, w_l2="normal_lv", out_l2="normal_lv", wait_k8_fid=(13 if is_tp else -1), do_wait_k8=T.int32(1), ga_nd=ga_nd, fb_nd=fb_nd, gb_nd=gb_nd)
                elif M_rt <= 512:
                    n_qkv = (M_rt + 255) // 256
                    for ti in T.serial(n_qkv):
                        row0 = T.min(ti * 256, M_CAP - 256)
                        cube_m10_qkv_aux(x_in_f8, sc_in_u16, W_qkv, SW_qkv, W_fa, SW_fa, W_ga, SW_ga, W_beta, SW_beta, W_fb, W_gb, WsQKV, WsBeta, WsFa, WsGa, WsDecay, WsGate, banks, sf, a0, b0, sa0, sb0, acc, bx, row0, m_half=128, weight_nd=weight_nd, w_l2="normal_lv", out_l2="normal_lv", wait_k8_fid=(13 if is_tp else -1), do_wait_k8=T.if_then_else(ti == 0, T.int32(1), T.int32(0)), ga_nd=ga_nd, fb_nd=fb_nd, gb_nd=gb_nd)
                        if M_rt == 512 and ti == 0: _aic_barrier_and_wake_aiv(1, 3)
                else:
                    n_qkv = (M_rt + 383) // 384
                    for ti in T.serial(n_qkv):
                        row0 = T.min(ti * 384, M_CAP - 384)
                        cube_m10_qkv_aux(x_in_f8, sc_in_u16, W_qkv, SW_qkv, W_fa, SW_fa, W_ga, SW_ga, W_beta, SW_beta, W_fb, W_gb, WsQKV, WsBeta, WsFa, WsGa, WsDecay, WsGate, banks, sf, a0, b0, sa0, sb0, acc, bx, row0, m_half=192, weight_nd=weight_nd, w_l2="normal_lv", out_l2="normal_lv", wait_k8_fid=(13 if is_tp else -1), do_wait_k8=T.if_then_else(ti == 0, T.int32(1), T.int32(0)), ga_nd=ga_nd, fb_nd=fb_nd, gb_nd=gb_nd)
                _aic_barrier_and_wake_aiv(0, 2)
                cube_m10_cubeh0_dyn(rec_4d, WsKQ, WsUW3h, SsmSlots, banks, sf, a0, b0, acc, bx, b_c, pad_slot_id, pool_s, W_o, SW_o, (M_rt == 256 or M_rt == 512), stripes, (is_tp and b_c == 8), weight_nd=weight_nd, wo_l2="notalloc_clean", wait_start_fid=4, WsKQ_lo_3h=(WsKQ_lo if st_dt == "float16" else None))
                if (is_tp and (b_c == 8) or stripes > 1): T.ascend_cross_core_set_flag(4, "PIPE_FIX", 4); T.ascend_cross_core_set_flag(4, "PIPE_FIX", 20)
                else: _aic_barrier_and_wake_aiv(4, 4)
                m_pad = ((M_rt + 127) // 128) * 128
                m_store = T.if_then_else(p_elems >= m_pad * H_DIM, m_pad, M_rt) if is_tp else M_rt
                cube_m10_oproj_dyn(WsYgFP8, yg_sc_u16, W_o, SW_o, out_dst, tail_pp, out_sl, banks, sf, a0, b0, sa0, sb0, acc, bx, m_store, M_CAP, (M_rt == 256 or M_rt == 512), stripes, weight_nd=weight_nd, w_l2="notalloc_clean", out_l2=("normal_lv" if is_tp else "notalloc_clean"), wait_fid=8)
                _aic_barrier_and_wake_aiv(8, 6)
                _m10_ev("FIX_S")
                T.set_mmad_direction("m")
            with T.Vector():
                aiv_id = bx * 2 + sid
                b_c = T.int32(fixed_b) if fixed_b else T.max(T.int32(1), T.min(B_sym, T.int32(256)))
                bl_c = T.int32(fixed_b // 8) if fixed_b else T.max(T.int32(1), T.min(b_local_rt, T.int32(256)))
                s_c = T.int32(fixed_s) if fixed_b == 128 else T.max(T.int32(1), T.min(S_rt, T.int32(8)))
                M_rt = T.int32(fixed_b * fixed_s) if fixed_b else b_c * s_c
                ep = T.alloc_var("uint64", init=T.Cast("uint64", Epoch[0]) + T.uint64(1))
                ep_u32, slot = T.Cast("uint32", ep), T.Cast("int32", ep & T.uint64(1))
                rec_1d = T.view(RecState, shape=(pool_s, N_HEADS, HEAD_DIM * HEAD_DIM), dtype=st_dt)
                tail_pp = T.make_tensor_from_addr(T.access_ptr(WsQKV[0, 0], "rw", extent=128 * H_DIM * 2), (128, H_DIM), "bfloat16")
                _r = lambda d: (rank + 1 + (aiv_id + d) % 7) & 7
                _p = lambda r, sz, dt: T.make_tensor_from_addr(PeerPtrs[r], (sz,), dt)
                loc_u32 = _p(rank, SYM_MAX_U32, "uint32")
                p0, p1, p2, p3 = _p(rank, SYM_MAX_U8, "uint8"), _p(_r(0), SYM_MAX_U8, "uint8"), _p(_r(1), SYM_MAX_U8, "uint8"), _p(_r(2), SYM_MAX_U8, "uint8")
                p4, p5, p6, p7 = _p(_r(3), SYM_MAX_U8, "uint8"), _p(_r(4), SYM_MAX_U8, "uint8"), _p(_r(5), SYM_MAX_U8, "uint8"), _p(_r(6), SYM_MAX_U8, "uint8")
                pb0, pb1, pb2, pb3 = _p(rank, SYM_MAX_BF, "bfloat16"), _p(_r(0), SYM_MAX_BF, "bfloat16"), _p(_r(1), SYM_MAX_BF, "bfloat16"), _p(_r(2), SYM_MAX_BF, "bfloat16")
                pb4, pb5, pb6, pb7 = _p(_r(3), SYM_MAX_BF, "bfloat16"), _p(_r(4), SYM_MAX_BF, "bfloat16"), _p(_r(5), SYM_MAX_BF, "bfloat16"), _p(_r(6), SYM_MAX_BF, "bfloat16")
                base_x, base_sc = off_x0 + slot * x_bytes, off_sc0 + slot * sc_bytes
                slot_p_bf = off_p0_bf + slot * p_elems
                ub = T.alloc_shared((232 * 1024,), "uint8")
                _u = lambda off, sh, dt, ext: T.make_tensor_from_addr(T.access_ptr(ub[off], "rw", extent=ext), sh, dt, storage_scope="shared")
                ub_csl, ub_ssl, ub_rsl = _u(0, (256,), "int32", 1024), _u(1024, (256,), "int32", 1024), _u(2048, (256,), "int32", 1024)
                ub_cacc, ub_nacc = _u(3072, (256,), "int32", 1024), _u(4096, (256,), "int32", 1024)
                ub_alog, ub_sig, ub_poll, ub_meta_sum = _u(5120, (N_HEADS,), "float32", 64), _u(5184, (8,), "uint32", 32), _u(5248, (8,), "uint32", 32), _u(5312, (16,), "int32", 64)
                ub_normw, ub_normw_bf = _u(5376, (HEAD_DIM,), "float32", 512), _u(5888, (HEAD_DIM,), "bfloat16", 256)
                ub_dtbias = _u(6144, (N_HEADS, HEAD_DIM), "float32", 6144)
                ub_filters = _u(12288, (36, HEAD_DIM), "bfloat16", 9216)
                ub_pc_valid = _u(49152, (1, 256), "int32", 1024)
                sa_zrow = _u(50176, (1, HEAD_DIM), "bfloat16", 256)
                S0 = 50688
                ub_ag_u8, ub_ag_bf = _u(S0, (32768,), "uint8", 32768), _u(S0, (16384,), "bfloat16", 32768)
                if is_tp:
                    _load_sanitize_slot_ub(ConvSlots, ub_csl, b_c, pad_slot_id, pool_c)
                    _load_sanitize_slot_ub(SsmSlots, ub_ssl, b_c, pad_slot_id, pool_s)
                    _load_sanitize_slot_ub(RingSlots, ub_rsl, b_c, pad_slot_id, pool_r)
                    _m10_ev("MTE2_V")
                else:
                    p_id64 = T.Cast("int64", pad_slot_id)
                    pc64, ps64, pr64 = T.Cast("int64", pool_c), T.Cast("int64", pool_s), T.Cast("int64", pool_r)
                    for bi in T.serial(b_c):
                        vc_v, vs_v, vr_v = T.Cast("int64", ConvSlots[bi]), T.Cast("int64", SsmSlots[bi]), T.Cast("int64", RingSlots[bi])
                        ub_csl[bi] = T.if_then_else((vc_v >= T.int64(0)) and (vc_v > p_id64) and (vc_v < pc64), T.Cast("int32", vc_v), T.int32(-1))
                        ub_ssl[bi] = T.if_then_else((vs_v >= T.int64(0)) and (vs_v > p_id64) and (vs_v < ps64), T.Cast("int32", vs_v), T.int32(-1))
                        ub_rsl[bi] = T.if_then_else((vr_v >= T.int64(0)) and (vr_v > p_id64) and (vr_v < pr64), T.Cast("int32", vr_v), T.int32(-1))
                    T.ascend_set_flag("S_V", 0); T.ascend_wait_flag("S_V", 0)
                vf_sanitize_slots_m10(ub_csl, ub_ssl, ub_rsl, pad_slot_id, pool_c, pool_s, pool_r, 4)
                T.ascend_set_flag("V_S", 0); T.ascend_wait_flag("V_S", 0)
                if is_tp:
                    tp_ag_dyn_m10(X_bf16, X_loc, SC_loc, ub_ag_bf, ub_ag_u8, aiv_id, rank, 0, scale_alg, base_x, base_sc, bl_c, s_c, in_is_bf16, ub_csl, ub_ssl, p0, p1, p2, p3, p4, p5, p6, p7, stripes)
                    aiv_sync_inter(12); tp_push_sig_only_8aiv(rank, 0, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig)
                    if aiv_id < 8 and aiv_id != rank:
                        while loc_u32[off_sig0_u32 + slot * 2048 + 0 * 128 + aiv_id * 16] < ep_u32: pass
                    aiv_sync_inter(13)
                    if aiv_id == 0: T.ascend_cross_core_set_flag(4, "PIPE_S", 0)
                    tp_ag_dyn_m10(X_bf16, X_loc, SC_loc, ub_ag_bf, ub_ag_u8, aiv_id, rank, 1, scale_alg, base_x, base_sc, bl_c, s_c, in_is_bf16, ub_csl, ub_ssl, p0, p1, p2, p3, p4, p5, p6, p7, stripes)
                    T.copy(NumAcc[:b_c], ub_nacc[:b_c], l2_cache_ctrl="normal_fv")
                    T.copy(ConvAcc[:b_c], ub_cacc[:b_c], l2_cache_ctrl="normal_fv")
                    T.copy(ALog[:], ub_alog[:], l2_cache_ctrl="normal_fv")
                    T.copy(T.view(DtBias, shape=(N_HEADS, HEAD_DIM), dtype="float32")[:, :], ub_dtbias[:, :], l2_cache_ctrl="normal_fv")
                    if norm_is_bf16: T.copy(NormW[:], ub_normw_bf[:], l2_cache_ctrl="normal_fv")
                    else: T.copy(NormW[:], ub_normw[:], l2_cache_ctrl="normal_fv")
                    aiv_sync_inter(12); tp_push_sig_only_8aiv(rank, 10, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig)
                    if aiv_id < 8 and aiv_id != rank:
                        while loc_u32[off_sig0_u32 + slot * 2048 + 10 * 128 + aiv_id * 16] < ep_u32: pass
                    _rs22_arrive(13)
                    if aiv_id == 0: _rs22_wait(13); T.ascend_cross_core_set_flag(4, "PIPE_S", 13)
                else:
                    if in_is_bf16: aiv_quant_bf16_local_m10(X_bf16, WsX, WsSc, ub_ag_bf, ub_ag_u8, aiv_id, M_rt, scale_alg)
                    else: aiv_copy_fp8_local_m10(X_loc, SC_loc, WsX, WsSc, ub_ag_u8, aiv_id, M_rt, M_CAP)
                    _aiv_barrier_and_wake_aic(0, 12)
                if not is_tp:
                    for bi in T.serial(b_c):
                        ub_nacc[bi] = NumAcc[bi]; ub_cacc[bi] = ConvAcc[bi]
                    T.ascend_set_flag("S_V", 0); T.ascend_wait_flag("S_V", 0)
                    T.copy(ALog[:], ub_alog[:], l2_cache_ctrl="normal_fv")
                    T.copy(T.view(DtBias, shape=(N_HEADS, HEAD_DIM), dtype="float32")[:, :], ub_dtbias[:, :], l2_cache_ctrl="normal_fv")
                    if norm_is_bf16: T.copy(NormW[:], ub_normw_bf[:], l2_cache_ctrl="normal_fv")
                    else: T.copy(NormW[:], ub_normw[:], l2_cache_ctrl="normal_fv")
                _m10_ev("MTE2_V"); T.ascend_set_flag("MTE2_S", 0); T.ascend_wait_flag("MTE2_S", 0)
                if norm_is_bf16:
                    with T.SimdVF():
                        m32 = S_SIMD.pset(32, "PAT_ALL")
                        S_SIMD.vsts(ub_normw[0], _unpack_16_64(ub_normw_bf, 0, m32), m32, "NORM_B32")
                        S_SIMD.vsts(ub_normw[64], _unpack_16_64(ub_normw_bf, 64, m32), m32, "NORM_B32")
                ub_vflag = _u(S0, (256,), "int32", 1024)
                vf_pc_meta_classify_m10(ub_nacc, ub_ssl, ub_rsl, ub_vflag, ub_meta_sum, 4, b_dyn=b_c)
                T.ascend_set_flag("V_S", 2); T.ascend_wait_flag("V_S", 2)
                if is_tp and aiv_id != 0: _rs22_wait(13)
                sum_acc = ub_meta_sum[0]
                pc_is_dense = T.alloc_var("int32", init=T.int32(0))
                nv_tot = T.alloc_var("int32", init=T.int32(0))
                if sum_acc > 0:
                    if sum_acc == b_c:
                        pc_is_dense = T.int32(1); nv_tot = b_c
                    else:
                        for j in T.serial(b_c):
                            if ub_vflag[j] != 0:
                                ub_pc_valid[0, nv_tot] = j; nv_tot = nv_tot + 1
                    _m10_ev("V_MTE2")
                    pc_st, pc_rk, pc_rv = _u(S0, (2 * 16384,), st_dt, 65536), _u(S0 + 65536, (2 * 768,), "bfloat16", 3072), _u(S0 + 68608, (2 * 768,), "bfloat16", 3072)
                    pc_gk, pc_bt, pc_sc, pc_dum = _u(S0 + 71680, (2 * 768,), "float32", 6144), _u(S0 + 77824, (2 * 64,), "float32", 512), _u(S0 + 78336, (2560,), "float32", 10240), _u(S0 + 88576, (16384,), "float32", 65536)
                    pc_st2, pc_rkv, pc_rvv, pc_gkv = T.view(pc_st, (2, 16384), st_dt), T.view(pc_rk, (2, 6, 128), "bfloat16"), T.view(pc_rv, (2, 6, 128), "bfloat16"), T.view(pc_gk, (2, 6, 128), "float32")
                    aiv_pc_half_pp_m10(rec_1d, RawK, RawV, RingG, RingBeta, ub_ssl, ub_rsl, ub_nacc, ub_pc_valid, pc_st, pc_st2, pc_rk, pc_rv, pc_gk, pc_bt, pc_sc, pc_dum, pc_rkv, pc_rvv, pc_gkv, 0, ring_l, 0, pc_is_dense, T.int32(0), nv_tot * N_HEADS, aiv_id, 64, b_half=256, use_f32_cache=(fixed_b != 64))
                    aiv_sync_inter(14)
                else:
                    _m10_ev("V_MTE2")
                if is_tp and b_c == 8 and sid == 0: T.ascend_cross_core_set_flag(4, "PIPE_S", 14)
                sa_b, sa_kq, sa_qknorm = _u(S0 + 52224, (2, 16), "float32", 128), _u(S0 + 52352, (2, 16, 128), st_dt, 8192), _u(S0 + 60544, (64,), "float32", 256)
                sa_kq_lo_d = _u(216064, (2, 16, 128), "float16", 8192) if st_dt == "float16" else None
                sa_inv_d = _u(224256, (2, 16), "float32", 128) if st_dt == "float16" else None
                cd_inv_d = _u(S0 + 47104, (3, 16), "float32", 192) if st_dt == "float16" else None
                with T.SimdVF():
                    m16, m32 = S_SIMD.pset(16, "PAT_ALL"), S_SIMD.pset(32, "PAT_ALL")
                    z32 = S_SIMD.vdup(T.float32(0.0), "float32"); z16 = T.reinterpret(z32, "bfloat16x128")
                    S_SIMD.vsts(sa_zrow[0, 0], z16, m16, "NORM_B16"); S_SIMD.vsts(sa_qknorm[0], z32, m32, "NORM_B32")
                    if st_dt == "float16":
                        m16_32 = S_SIMD.pset(32, "PAT_VL16"); o32 = S_SIMD.vdup(T.float32(1.0), "float32")
                        S_SIMD.vsts(sa_inv_d[0, 0], o32, m16_32, "NORM_B32"); S_SIMD.vsts(sa_inv_d[1, 0], o32, m16_32, "NORM_B32")
                    for tz in T.serial(s_c, 8):
                        for ts in T.Unroll(4, explicit=True):
                            S_SIMD.vsts(sa_kq[ts // 2, tz + (ts % 2) * 8, 0], T.reinterpret(z32, "float16x128") if st_dt == "float16" else z16, m16, "NORM_B16")
                            if st_dt == "float16":
                                S_SIMD.vsts(sa_kq_lo_d[ts // 2, tz + (ts % 2) * 8, 0], T.reinterpret(z32, "float16x128"), m16, "NORM_B16")
                T.ascend_pipe_barrier("PIPE_V")
                _m10_ev("V_MTE3")
                ub_cw_tmp = _u(S0, (4608,), "bfloat16", 9216)
                # Each AIC consumes two groups of 32 triples. Keep the producer and consumer on the same core pair.
                owner = T.if_then_else((is_tp and (b_c == 8) or stripes > 1), bx + sid * 32, aiv_id)
                _aiv_load_convw_m10(ConvW, ub_cw_tmp, ub_filters, owner % 4, 1)
                sa_cs_3h, sa_qkv_3h, sa_dec_3h = _u(S0, (3, 3, 384), "bfloat16", 6912), _u(S0 + 6912, (3, 8, 384), "bfloat16", 18432), _u(S0 + 25344, (8, 384), "bfloat16", 6144)
                sa_beta, sa_acts, sa_g = _u(S0 + 31488, (8, 16), "bfloat16", 256), _u(S0 + 31744, (2, 3, 8, 128), "bfloat16", 12288), _u(S0 + 44032, (2, 8, 128), "float32", 8192)
                # Stage A and CD use the same 64-AIV traversal, retaining up to 16 triples per AIV.
                sa_ki, sa_am, cache_v = _u(S0 + 60800, (8, HEAD_DIM), "float32", 4096), _u(21504, (48, 8, 16), "float32", 24576), _u(117760, (48, 8, 128), "bfloat16", 98304)
                if M_rt == 512: _aiv_wait_aic(1)
                else: _aiv_wait_aic(0)
                for item in T.serial(owner, b_c * 4, NUM_AIV):
                    if stripes > 1 and item == b_c * 2 + owner: T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 5)
                    elif (M_rt == 256 or M_rt == 512) and item == b_c * 2 + owner: _aiv_barrier_and_wake_aic(5, 1)
                    if M_rt == 512 and item == b_c * 2 + owner: _aiv_wait_aic(0)
                    seq_s, b_id = item // 4, item % 4
                    orig = ((seq_s // (fixed_b // 8 // 2)) % 8 * (fixed_b // 8) + (seq_s // (fixed_b // 2)) * (fixed_b // 8 // 2) + seq_s % (fixed_b // 8 // 2)) if stripes > 1 else seq_s
                    csl, ssl, rsl = ub_csl[orig], ub_ssl[orig], ub_rsl[orig]
                    if ssl >= 0:
                        ca_off = T.max(T.int32(0), T.min(ub_cacc[orig] - 1, conv_l - 3))
                        _aiv_stagea_dyn_bundle(ConvState, WsQKV, WsDecay, WsBeta, RawV, RawK, RingG, RingBeta, WsKQ, WsAM, sa_cs_3h, sa_qkv_3h, sa_dec_3h, sa_beta, ub_filters, ub_alog, ub_dtbias, sa_acts, sa_g, sa_b, sa_kq, sa_qknorm, sa_ki, sa_am, cache_v, sa_zrow, seq_s, b_id, csl, rsl, ca_off, s_c, lower_bound_val, fixed_s if fixed_b == 128 else 0, WsKQ_lo=(WsKQ_lo if st_dt == "float16" else None), WsKQ_inv=(WsKQ_inv if st_dt == "float16" else None), sa_kq_lo=sa_kq_lo_d, sa_inv=sa_inv_d)
                    elif csl >= 0:
                        ca_off = T.max(T.int32(0), T.min(ub_cacc[orig] - 1, conv_l - 3))
                        _aiv_stagea_conv_only_dyn(ConvState, WsQKV, sa_cs_3h, sa_qkv_3h, seq_s, b_id, csl, ca_off, s_c)
                T.ascend_pipe_barrier("PIPE_MTE3")
                if (is_tp and (b_c == 8) or stripes > 1): T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4)
                else: _aiv_barrier_and_wake_aic(4, 0)
                cd_uw_3h, cd_gate_b = _u(S0, (16, 384), "float32", 24576), _u(S0 + 24576, (8, 384), "bfloat16", 6144)
                cd_q_b, cd_v, cd_am = _u(S0 + 30720, (8, 384), "float8_e4m3fn", 3072), cache_v, sa_am
                cd_del, cd_w_pad = _u(S0 + 38912, (8, HEAD_DIM), "float32", 4096), _u(S0 + 43008, (8, 8), "uint32", 256)
                cd_zq, cd_zw_pad = _u(S0 + 43264, (8, 384), "float8_e4m3fn", 3072), _u(S0 + 46336, (8, 8), "uint32", 256)
                cd_zq_u32, cd_zw_u32 = T.view(cd_zq, shape=(768,), dtype="uint32"), _u(S0 + 46336, (64,), "uint32", 256)
                with T.SimdVF():
                    m32 = S_SIMD.pset(32, "PAT_ALL"); zu = S_SIMD.vdup(T.uint32(0), "uint32")
                    for zi in range(12): S_SIMD.vsts(cd_zq_u32[zi * 64], zu, m32)
                    S_SIMD.vsts(cd_zw_u32[0], zu, m32)
                _m10_ev("V_MTE3")
                if stripes > 1: _aiv_wait_aic(2)
                elif (M_rt == 256 or M_rt == 512): _aiv_wait_aic(6)
                else: _aiv_wait_aic(4)
                for item in T.serial(owner, b_c * 4, NUM_AIV):
                    if stripes > 1 and item == b_c + owner: _aiv_wait_aic(6)
                    if stripes > 1 and item == b_c * 3 + owner: _aiv_wait_aic(4)
                    if (M_rt == 256 or M_rt == 512) and item == b_c * 2 + owner:
                        _aiv_barrier_and_wake_aic(9, 3)
                        if stripes > 1: _aiv_wait_aic(3)
                        else: _aiv_wait_aic(4)
                    seq_s, b_id = item // 4, item % 4
                    orig = ((seq_s // (fixed_b // 8 // 2)) % 8 * (fixed_b // 8) + (seq_s // (fixed_b // 2)) * (fixed_b // 8 // 2) + seq_s % (fixed_b // 8 // 2)) if stripes > 1 else seq_s
                    csl, ssl, rsl = ub_csl[orig], ub_ssl[orig], ub_rsl[orig]
                    row0, h0_col = seq_s * s_c, b_id * 384
                    if (csl < 0) or (ssl < 0):
                        T.copy(cd_zq[0:s_c, :], WsYgFP8[row0 : row0 + s_c, h0_col : h0_col + 384], l2_cache_ctrl="normal_lv")
                        T.copy(cd_zw_pad[0:s_c, :3], WsYgSc[row0 : row0 + s_c, b_id * 3 : b_id * 3 + 3], l2_cache_ctrl="normal_lv")
                    else:
                        _aiv_stagecd_dyn_bundle(WsGate, WsUW3h, RawV, WsDecay, WsAM, WsYgFP8, WsYgSc, cd_gate_b, cd_uw_3h, cd_v, cd_am, cd_del, ub_normw, cd_q_b, cd_w_pad, seq_s, b_id, rsl, s_c, scale_val, rms_norm_eps, scale_alg, fixed_s if fixed_b == 128 else 0, WsKQ_inv=(WsKQ_inv if st_dt == "float16" else None), cd_inv=cd_inv_d)
                T.ascend_pipe_barrier("PIPE_MTE3")
                _aiv_barrier_and_wake_aic(8, 2)
                if is_tp:
                    my_holes = T.alloc_var("int32", init=T.int32(0))
                    for u_h in T.serial(bl_c):
                        if ub_ssl[rank * bl_c + u_h] < 0: my_holes = T.int32(1)
                    rs_recv2 = _u(8192, (2, 8, 1024), "bfloat16", 32768)
                    rs_out2 = _u(73728, (2, 1024), "bfloat16", 4096)
                    rs_zero = _u(77824, (1024,), "bfloat16", 2048)
                    if my_holes != 0:
                        with T.SimdVF():
                            m16 = S_SIMD.pset(16, "PAT_ALL"); zb = S_SIMD.vdup(T.bfloat16(0.0), "bfloat16")
                            for zi in range(8): S_SIMD.vsts(rs_zero[zi * 128], zb, m16, "NORM_B16")
                        _m10_ev("V_MTE3")
                if stripes == 1: _aiv_wait_aic(8)
                tail_n = M_rt % 128
                if tail_n > 0 and (not is_tp or p_elems < ((M_rt + 127) // 128) * 128 * H_DIM):
                    tail_r0 = (M_rt // 128) * 128
                    tail_buf = _u(81920, (H_DIM,), "bfloat16", H_DIM * 2)
                    for tr in T.serial(aiv_id, tail_n, NUM_AIV):
                        T.copy(tail_pp[tr, :], tail_buf[:H_DIM], l2_cache_ctrl="normal_fv")
                        _m10_ev("MTE2_MTE3")
                        if is_tp: T.copy(tail_buf[:H_DIM], pb0[slot_p_bf + (tail_r0 + tr) * H_DIM : slot_p_bf + (tail_r0 + tr + 1) * H_DIM], l2_cache_ctrl="normal_lv")
                        else: T.copy(tail_buf[:H_DIM], Out[(tail_r0 + tr) * H_DIM : (tail_r0 + tr + 1) * H_DIM], l2_cache_ctrl="notalloc_clean")
                        _m10_ev("MTE3_MTE2")
                    T.ascend_pipe_barrier("PIPE_MTE3")
                    if is_tp: aiv_sync_inter(4)
                if is_tp:
                    # Rotate the second stripe by 224 chunks mod 64 to retain the original FP32 reduction tree.
                    for part in T.Unroll(stripes, explicit=True):
                        if stripes > 1: _aiv_wait_aic(8 if part + 1 == stripes else 7)
                        tp_push_sig_only_8aiv(rank, 4 + part, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig)
                        if aiv_id < 8 and aiv_id != rank:
                            while loc_u32[off_sig0_u32 + slot * 2048 + (4 + part) * 128 + aiv_id * 16] < ep_u32: pass
                        aiv_sync_inter(5)
                        if stripes > 1:
                            block = T.make_tensor_from_addr(T.access_ptr(Out[part * 229376], "w", extent=229376), (229376,), "bfloat16")
                            mask = T.make_tensor_from_addr(T.access_ptr(ub_ssl[part * (fixed_b // 16)], "r", extent=fixed_b), (fixed_b,), "int32", storage_scope="shared")
                            _rs_dyn_pp_m10(block, rs_recv2, rs_out2, rs_zero, (aiv_id + part * 32) % 64, rank, my_holes, 32 // fixed_s, s_c, mask, slot_p_bf + part * 1835008, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7, 1024, 7, fixed_b // 8)
                        else: tp_rs_dyn_m10(Out, rs_recv2, rs_out2, rs_zero, aiv_id, rank, my_holes, bl_c, s_c, ub_ssl, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7)
                    aiv_sync_inter(6)
                    if aiv_id == 0: Epoch[0] = T.Cast("int64", ep)
    return tilelang.compile(megakda_m10_dynamic_kernel, target="ascend", out_idx=None, pass_configs=_PASS_CONFIGS_NOREUSE, compile_flags=_COMPILE_FLAGS)
@T.macro
def vf_nr_conv_prep_m10(nr_cs, nr_qkv, nr_dec, nr_beta, filters, log_a, dt_bias, nr_q, nr_k, nr_v, nr_g, nr_b, nr_qknorm, head, s_c, lower_bound):
    fbase = head * 12
    for p in T.serial(2):
        with T.SimdVF():
            m32, m1 = S_SIMD.pset(32, "PAT_ALL"), S_SIMD.pset(32, "PAT_VL1")
            one = S_SIMD.vdup(T.float32(1.0), "float32")
            w0_l, w1_l = _m10_unpk_2d(filters, fbase + p * 4 + 0, 0, m32), _m10_unpk_2d(filters, fbase + p * 4 + 1, 0, m32)
            w2_l, w3_l = _m10_unpk_2d(filters, fbase + p * 4 + 2, 0, m32), _m10_unpk_2d(filters, fbase + p * 4 + 3, 0, m32)
            w0_h, w1_h = _m10_unpk_2d(filters, fbase + p * 4 + 0, 64, m32), _m10_unpk_2d(filters, fbase + p * 4 + 1, 64, m32)
            w2_h, w3_h = _m10_unpk_2d(filters, fbase + p * 4 + 2, 64, m32), _m10_unpk_2d(filters, fbase + p * 4 + 3, 64, m32)
            xl, xh = S_SIMD.alloc_local(3, "float32"), S_SIMD.alloc_local(3, "float32")
            for i in T.Unroll(3, explicit=True):
                xl[i] = _m10_unpk_3d(nr_cs, p, i, 0, m32); xh[i] = _m10_unpk_3d(nr_cs, p, i, 64, m32)
            nb = p * 8
            for t in T.serial(s_c):
                nwl, nwh = _m10_unpk_3d(nr_qkv, p, t, 0, m32), _m10_unpk_3d(nr_qkv, p, t, 64, m32)
                fl = S_SIMD.vadd(_m10_fma(xl[1], w1_l, S_SIMD.vmul(xl[0], w0_l, m32), m32), _m10_fma(nwl, w3_l, S_SIMD.vmul(xl[2], w2_l, m32), m32), m32)
                fh = S_SIMD.vadd(_m10_fma(xh[1], w1_h, S_SIMD.vmul(xh[0], w0_h, m32), m32), _m10_fma(nwh, w3_h, S_SIMD.vmul(xh[2], w2_h, m32), m32), m32)
                xl[0] = xl[1]; xl[1] = xl[2]; xl[2] = nwl; xh[0] = xh[1]; xh[1] = xh[2]; xh[2] = nwh
                sl_f = S_SIMD.vdiv(fl, S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vneg(fl, m32), m32), m32), m32, precision="ftz_true")
                sh_f = S_SIMD.vdiv(fh, S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vneg(fh, m32), m32), m32), m32, precision="ftz_true")
                bfl, bfh = S_SIMD.vcvt(sl_f, "bfloat16", m32, round="ROUND_R"), S_SIMD.vcvt(sh_f, "bfloat16", m32, round="ROUND_R")
                rl = T.reinterpret(S_SIMD.vshls(T.reinterpret(bfl, "uint32x64"), 16, m32), "float32x64")
                rh = T.reinterpret(S_SIMD.vshls(T.reinterpret(bfh, "uint32x64"), 16, m32), "float32x64")
                if p == 0: S_SIMD.vsts(nr_q[t, 0], rl, m32, "NORM_B32"); S_SIMD.vsts(nr_q[t, 64], rh, m32, "NORM_B32")
                else: S_SIMD.vsts(nr_k[t, 0], rl, m32, "NORM_B32"); S_SIMD.vsts(nr_k[t, 64], rh, m32, "NORM_B32")
                S_SIMD.vsts(nr_qknorm[nb + t], S_SIMD.vcadd(_m10_fma(rh, rh, S_SIMD.vmul(rl, rl, m32), m32), m32), m1, "ONEPT_B32")
    with T.SimdVF():
        m32 = S_SIMD.pset(32, "PAT_ALL"); one = S_SIMD.vdup(T.float32(1.0), "float32")
        for half in range(2):
            w0, w1 = _m10_unpk_2d(filters, fbase + 8, half * 64, m32), _m10_unpk_2d(filters, fbase + 9, half * 64, m32)
            w2, w3 = _m10_unpk_2d(filters, fbase + 10, half * 64, m32), _m10_unpk_2d(filters, fbase + 11, half * 64, m32)
            x = S_SIMD.alloc_local(3, "float32")
            for i in T.Unroll(3, explicit=True): x[i] = _m10_unpk_3d(nr_cs, 2, i, half * 64, m32)
            for t in T.serial(s_c):
                nw = _m10_unpk_3d(nr_qkv, 2, t, half * 64, m32)
                f = S_SIMD.vadd(_m10_fma(x[1], w1, S_SIMD.vmul(x[0], w0, m32), m32), _m10_fma(nw, w3, S_SIMD.vmul(x[2], w2, m32), m32), m32)
                x[0] = x[1]; x[1] = x[2]; x[2] = nw
                silu = S_SIMD.vdiv(f, S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vneg(f, m32), m32), m32), m32, precision="ftz_true")
                bf = S_SIMD.vcvt(silu, "bfloat16", m32, round="ROUND_R")
                rv = T.reinterpret(S_SIMD.vshls(T.reinterpret(bf, "uint32x64"), 16, m32), "float32x64")
                S_SIMD.vsts(nr_v[t, half * 64], rv, m32, "NORM_B32")
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        m32, m16, m8, m16_32 = S_SIMD.pset(32, "PAT_ALL"), S_SIMD.pset(16, "PAT_ALL"), S_SIMD.pset(32, "PAT_VL8"), S_SIMD.pset(32, "PAT_VL16")
        one, lb = S_SIMD.vdup(T.float32(1.0), "float32"), S_SIMD.vdup(lower_bound, "float32")
        rate = S_SIMD.vneg(S_SIMD.vexp(S_SIMD.vld(log_a[head], "BRC_B32"), m32), m32)
        b_lo, b_hi = S_SIMD.vld(dt_bias[head, 0], "NORM"), S_SIMD.vld(dt_bias[head, 64], "NORM")
        for t in T.serial(s_c):
            x0, x1 = _m10_unpk_2d(nr_dec, t, 0, m32), _m10_unpk_2d(nr_dec, t, 64, m32)
            d0 = S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vmul(rate, S_SIMD.vadd(x0, b_lo, m32), m32), m32), m32)
            d1 = S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vmul(rate, S_SIMD.vadd(x1, b_hi, m32), m32), m32), m32)
            S_SIMD.vsts(nr_g[t, 0], S_SIMD.vdiv(lb, d0, m32, precision="ftz_true"), m32, "NORM_B32")
            S_SIMD.vsts(nr_g[t, 64], S_SIMD.vdiv(lb, d1, m32, precision="ftz_true"), m32, "NORM_B32")
        row = S_SIMD.vshrs(T.reinterpret(S_SIMD.vci(0, "int16"), "uint16x128"), 1, m16)
        safe = S_SIMD.vsel(row, S_SIMD.vdup(T.uint16(0), "uint16"), S_SIMD.vcmps(row, T.Cast("uint16", s_c), m16, "lt"))
        offs = S_SIMD.vadds(S_SIMD.vshls(safe, 4, m16), T.Cast("uint16", head), m16)
        bx = S_SIMD.vcvt(S_SIMD.vgather2(nr_beta[0, 0], offs, m16), "float32", m32)
        S_SIMD.vsts(nr_b[0], S_SIMD.vdiv(one, S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vneg(bx, m32), m32), m32), m32, precision="ftz_true"), m8, "NORM_B32", extent=8)
        n16 = S_SIMD.vsqrt(S_SIMD.vadds(S_SIMD.vld(nr_qknorm[0], "NORM"), T.float32(QK_L2NORM_EPS), m16_32), m16_32)
        S_SIMD.vsts(nr_qknorm[0], S_SIMD.vdiv(one, n16, m16_32, precision="ftz_true"), m16_32, "NORM_B32")
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        m32 = S_SIMD.pset(32, "PAT_ALL")
        for t in T.serial(s_c):
            iq = S_SIMD.vld(nr_qknorm[t], "BRC_B32"); ik = S_SIMD.vld(nr_qknorm[8 + t], "BRC_B32")
            S_SIMD.vsts(nr_q[t, 0], S_SIMD.vmul(S_SIMD.vld(nr_q[t, 0], "NORM"), iq, m32), m32, "NORM_B32")
            S_SIMD.vsts(nr_q[t, 64], S_SIMD.vmul(S_SIMD.vld(nr_q[t, 64], "NORM"), iq, m32), m32, "NORM_B32")
            S_SIMD.vsts(nr_k[t, 0], S_SIMD.vmul(S_SIMD.vld(nr_k[t, 0], "NORM"), ik, m32), m32, "NORM_B32")
            S_SIMD.vsts(nr_k[t, 64], S_SIMD.vmul(S_SIMD.vld(nr_k[t, 64], "NORM"), ik, m32), m32, "NORM_B32")
    T.ascend_pipe_barrier("PIPE_V")
@T.macro
def vf_nr_step_m10(nr_h_f32, nr_h_io_rec, nr_q, nr_k, nr_v, nr_g, nr_b, nr_u, nr_y, nr_gate, ub_normw, nr_yg_q, nr_yg_sc, t, head, scale_val, rms_norm_eps, scale_alg, rec_is_16: bool):
    with T.SimdVF():
        m32, m1 = S_SIMD.pset(32, "PAT_ALL"), S_SIMD.pset(32, "PAT_VL1")
        eg0, eg1 = S_SIMD.vexp(S_SIMD.vld(nr_g[t, 0], "NORM"), m32), S_SIMD.vexp(S_SIMD.vld(nr_g[t, 64], "NORM"), m32)
        k0, k1 = S_SIMD.vld(nr_k[t, 0], "NORM"), S_SIMD.vld(nr_k[t, 64], "NORM")
        for v in T.serial(128):
            h0 = S_SIMD.vmul(S_SIMD.vld(nr_h_f32[v, 0], "NORM"), eg0, m32)
            h1 = S_SIMD.vmul(S_SIMD.vld(nr_h_f32[v, 64], "NORM"), eg1, m32)
            S_SIMD.vsts(nr_h_f32[v, 0], h0, m32, "NORM_B32"); S_SIMD.vsts(nr_h_f32[v, 64], h1, m32, "NORM_B32")
            S_SIMD.vsts(nr_u[v], S_SIMD.vcadd(_m10_fma(h1, k1, S_SIMD.vmul(h0, k0, m32), m32), m32), m1, "ONEPT_B32")
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        m32 = S_SIMD.pset(32, "PAT_ALL")
        bt = S_SIMD.vld(nr_b[t], "BRC_B32")
        u0 = S_SIMD.vmul(S_SIMD.vsub(S_SIMD.vld(nr_v[t, 0], "NORM"), S_SIMD.vld(nr_u[0], "NORM"), m32), bt, m32)
        u1 = S_SIMD.vmul(S_SIMD.vsub(S_SIMD.vld(nr_v[t, 64], "NORM"), S_SIMD.vld(nr_u[64], "NORM"), m32), bt, m32)
        S_SIMD.vsts(nr_u[0], u0, m32, "NORM_B32"); S_SIMD.vsts(nr_u[64], u1, m32, "NORM_B32")
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        m32, m1 = S_SIMD.pset(32, "PAT_ALL"), S_SIMD.pset(32, "PAT_VL1")
        k0, k1 = S_SIMD.vld(nr_k[t, 0], "NORM"), S_SIMD.vld(nr_k[t, 64], "NORM")
        q0, q1 = S_SIMD.vld(nr_q[t, 0], "NORM"), S_SIMD.vld(nr_q[t, 64], "NORM")
        for v in T.serial(128):
            dv = S_SIMD.vld(nr_u[v], "BRC_B32")
            h0 = _m10_fma(dv, k0, S_SIMD.vld(nr_h_f32[v, 0], "NORM"), m32)
            h1 = _m10_fma(dv, k1, S_SIMD.vld(nr_h_f32[v, 64], "NORM"), m32)
            S_SIMD.vsts(nr_h_f32[v, 0], h0, m32, "NORM_B32"); S_SIMD.vsts(nr_h_f32[v, 64], h1, m32, "NORM_B32")
            if rec_is_16: _store_16_128(nr_h_io_rec, v * 128, h0, h1, m32)
            S_SIMD.vsts(nr_y[v], S_SIMD.vcadd(_m10_fma(h1, q1, S_SIMD.vmul(h0, q0, m32), m32), m32), m1, "ONEPT_B32")
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        m32, m16, m1 = S_SIMD.pset(32, "PAT_ALL"), S_SIMD.pset(16, "PAT_ALL"), S_SIMD.pset(32, "PAT_VL1")
        one = S_SIMD.vdup(T.float32(1.0), "float32")
        y0, y1 = S_SIMD.vmuls(S_SIMD.vld(nr_y[0], "NORM"), scale_val, m32), S_SIMD.vmuls(S_SIMD.vld(nr_y[64], "NORM"), scale_val, m32)
        g0, g1 = _m10_unpk_2d(nr_gate, t, 0, m32), _m10_unpk_2d(nr_gate, t, 64, m32)
        ssum = S_SIMD.vcadd(_m10_fma(y1, y1, S_SIMD.vmul(y0, y0, m32), m32), m32)
        inv_rms = S_SIMD.vdupv(S_SIMD.vdiv(one, S_SIMD.vsqrt(S_SIMD.vadds(S_SIMD.vmuls(ssum, T.float32(INV_HEAD_DIM), m1), rms_norm_eps, m1), m1), m1, precision="ftz_true"), m32, "POS_LOWEST")
        sig0 = S_SIMD.vdiv(one, S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vneg(g0, m32), m32), m32), m32, precision="ftz_true")
        sig1 = S_SIMD.vdiv(one, S_SIMD.vadd(one, S_SIMD.vexp(S_SIMD.vneg(g1, m32), m32), m32), m32, precision="ftz_true")
        out0 = S_SIMD.vmul(S_SIMD.vmul(y0, S_SIMD.vld(ub_normw[0], "NORM"), m32), S_SIMD.vmul(sig0, inv_rms, m32), m32)
        out1 = S_SIMD.vmul(S_SIMD.vmul(y1, S_SIMD.vld(ub_normw[64], "NORM"), m32), S_SIMD.vmul(sig1, inv_rms, m32), m32)
        bits, unused_odd = S_SIMD.vdintlv(T.reinterpret("uint16x128", S_SIMD.vcvt(out0, "bfloat16", m32, round="ROUND_R", part=0)), T.reinterpret("uint16x128", S_SIMD.vcvt(out1, "bfloat16", m32, round="ROUND_R", part=0)))
        z16, v8, v255 = S_SIMD.vdup(T.uint16(0), "uint16"), S_SIMD.vdup(T.uint16(8), "uint16"), S_SIMD.vdup(T.uint16(255), "uint16")
        per16 = S_SIMD.vcgmax(S_SIMD.vand(bits, S_SIMD.vdup(T.uint16(0x7FFF), "uint16"), m16), m16)
        p_ev, p_od = S_SIMD.vdintlv(per16, per16); peak = S_SIMD.vmax(p_ev, p_od, m16)
        inv_m = S_SIMD.vcmps(peak, T.uint16(32640), m16, "ge")
        rounded = S_SIMD.vshrs(S_SIMD.vadds(peak, T.Cast("uint16", scale_alg * 31), m16), 7, m16)
        e16 = S_SIMD.vmax(S_SIMD.vmins(rounded, T.uint16(254), m16), v8, m16)
        ue = S_SIMD.vsel(v255, S_SIMD.vsub(e16, v8, m16), inv_m)
        S_SIMD.vsts(nr_yg_sc[t, head], T.reinterpret(S_SIMD.vpack(ue), "uint32x64"), m1, "ONEPT_B32")
        rec = S_SIMD.vsel(z16, S_SIMD.vshls(S_SIMD.vsub(S_SIMD.vdup(T.uint16(262), "uint16"), e16, m16), 7, m16), S_SIMD.por(S_SIMD.vcmps(e16, T.uint16(8), m16, "eq"), inv_m, m16))
        b_idx = S_SIMD.vshrs(T.reinterpret(S_SIMD.vci(0, "int16"), "uint16x128"), 5, m16)
        sc_bf = S_SIMD.vmul(T.reinterpret("bfloat16x128", bits), T.reinterpret("bfloat16x128", S_SIMD.vselr(rec, b_idx)), m16)
        lo16, hi16 = S_SIMD.vintlv(z16, T.reinterpret("uint16x128", sc_bf))
        sc0 = S_SIMD.vmins(S_SIMD.vmaxs(T.reinterpret("float32x64", lo16), T.float32(-448.0), m32), T.float32(448.0), m32)
        sc1 = S_SIMD.vmins(S_SIMD.vmaxs(T.reinterpret("float32x64", hi16), T.float32(-448.0), m32), T.float32(448.0), m32)
        hcol = head * HEAD_DIM
        S_SIMD.vsts(nr_yg_q[t, hcol], S_SIMD.vcvt(sc0, "float8_e4m3fn", m32, round="ROUND_R", sat=True), m32, "PK4_B32")
        S_SIMD.vsts(nr_yg_q[t, hcol + 64], S_SIMD.vcvt(sc1, "float8_e4m3fn", m32, round="ROUND_R", sat=True), m32, "PK4_B32")
@lru_cache(maxsize=96)
def _compile_megakda_m10_nonreplay(ws: int, weight_nd: bool, in_is_bf16: bool, norm_is_bf16: bool, ga_nd: bool = True, fb_nd: bool = True, gb_nd: bool = True, rec_is_5d: bool = False, has_init_src: bool = False, init_dt: str = "bfloat16", rec_dt: str = "bfloat16", c_dt: str = "int32", s_dt: str = "int32", i_dt: str = "int32"):
    B_sym, loc_rows_sym, conv_l = T.symbolic("B_sym"), T.symbolic("loc_rows_sym"), T.symbolic("conv_l")
    pool_c, pool_s, pool_init, rec_l, p_elems = T.symbolic("pool_c"), T.symbolic("pool_s"), T.symbolic("pool_init"), T.symbolic("rec_l"), T.symbolic("p_elems")
    ssm_n = T.symbolic("ssm_n")
    M_CAP, is_tp = _DYN_M_CAP, (ws > 1)
    h_sc, norm_dt = H_DIM // 32, ("bfloat16" if norm_is_bf16 else "float32")
    init_is_16, rec_is_16 = (init_dt != "float32"), (rec_dt != "float32")
    warm_c = (2 if in_is_bf16 else 1) if is_tp else (2 if in_is_bf16 else 0)
    SYM_MAX_U8, SYM_MAX_BF, SYM_MAX_U32 = 1 << 29, 1 << 28, 1 << 27
    _tw_qkv = lambda: T.Tensor((QKV_N, H_DIM), "float8_e4m3fn") if weight_nd else T.Tensor((H_DIM // 32, QKV_N, 32), "uint8")
    _tw_r = lambda: T.Tensor((R_DIM, H_DIM), "float8_e4m3fn") if weight_nd else T.Tensor((H_DIM // 32, R_DIM, 32), "uint8")
    _tw_ga = lambda: T.Tensor((R_DIM, H_DIM), "float8_e4m3fn") if ga_nd else T.Tensor((H_DIM // 32, R_DIM, 32), "uint8")
    _tw_beta = lambda: T.Tensor((N_HEADS, H_DIM), "float8_e4m3fn") if weight_nd else T.Tensor((H_DIM // 32, N_BETA_PAD, 32), "uint8")
    _tw_fb = lambda: T.Tensor((P_DIM, R_DIM), "bfloat16") if fb_nd else T.Tensor((R_DIM // 16, P_DIM, 16), "bfloat16")
    _tw_gb = lambda: T.Tensor((P_DIM, R_DIM), "bfloat16") if gb_nd else T.Tensor((R_DIM // 16, P_DIM, 16), "bfloat16")
    _tw_o = lambda: T.Tensor((H_DIM, P_DIM), "float8_e4m3fn") if weight_nd else T.Tensor((P_DIM // 32, H_DIM, 32), "uint8")
    _t_rec = lambda: T.Tensor((pool_s, rec_l, N_HEADS, HEAD_DIM, HEAD_DIM), rec_dt) if rec_is_5d else T.Tensor((pool_s, N_HEADS, HEAD_DIM, HEAD_DIM), rec_dt)
    @T.prim_func
    def megakda_m10_nonreplay_kernel(
        X_bf16: T.Tensor((loc_rows_sym * H_DIM,), "bfloat16"), X_loc: T.Tensor((loc_rows_sym * H_DIM,), "uint8"), SC_loc: T.Tensor((loc_rows_sym * h_sc,), "uint8"),
        W_qkv: _tw_qkv(), SW_qkv: T.Tensor((QKV_N, SF_H_PAIRS), "uint16"), W_fa: _tw_r(), SW_fa: T.Tensor((R_DIM, SF_H_PAIRS), "uint16"),
        W_ga: _tw_ga(), SW_ga: T.Tensor((R_DIM, SF_H_PAIRS), "uint16"), W_beta: _tw_beta(), SW_beta: T.Tensor((N_HEADS, SF_H_PAIRS), "uint16"),
        W_fb: _tw_fb(), W_gb: _tw_gb(), W_o: _tw_o(), SW_o: T.Tensor((H_DIM, SF_P_PAIRS), "uint16"),
        ConvW: T.Tensor((3 * P_DIM * 4,), "bfloat16"), NormW: T.Tensor((HEAD_DIM,), norm_dt), ALog: T.Tensor((N_HEADS,), "float32"), DtBias: T.Tensor((P_DIM,), "float32"),
        ConvState: T.Tensor((pool_c, conv_l, 3 * P_DIM), "bfloat16"), RecState: _t_rec(),
        InitSrc: T.Tensor((pool_init, N_HEADS, HEAD_DIM, HEAD_DIM), init_dt),
        ConvSlots: T.Tensor((B_sym,), c_dt), SsmSlots: T.Tensor((ssm_n,), s_dt), InitSlots: T.Tensor((B_sym,), i_dt),
        ConvAcc: T.Tensor((B_sym,), "int32"), NumAcc: T.Tensor((B_sym,), "int32"), Out: T.Tensor((loc_rows_sym * H_DIM,), "bfloat16"),
        WsX: T.Tensor((M_CAP, H_DIM), "float8_e4m3fn"), WsSc: T.Tensor((M_CAP, SF_H_PAIRS), "uint16"),
        WsQKV: T.Tensor((M_CAP, QKV_N), "bfloat16"), WsFa: T.Tensor((M_CAP, R_DIM), "bfloat16"), WsGa: T.Tensor((M_CAP, R_DIM), "bfloat16"),
        WsBeta: T.Tensor((M_CAP, N_BETA_PAD), "bfloat16"), WsDecay: T.Tensor((M_CAP, P_DIM), "bfloat16"), WsGate: T.Tensor((M_CAP, P_DIM), "bfloat16"),
        WsYgFP8: T.Tensor((M_CAP, P_DIM), "float8_e4m3fn"), WsYgSc: T.Tensor((M_CAP, N_HEADS), "uint32"),
        Epoch: T.Tensor((1,), "int64"),
        scale_val: T.float32, lower_bound_val: T.float32, rms_norm_eps: T.float32, pad_slot_id: T.int32, rank: T.int32, scale_alg: T.int32,
        off_x0: T.int32, x_bytes: T.int32, off_sc0: T.int32, sc_bytes: T.int32, off_p0_bf: T.int32, off_sig0_u32: T.int32,
        MyPP: T.Tensor((2, p_elems), "bfloat16"), PeerPtrs: T.Tensor((8,), "int64"),
        B_rt: T.int32, b_local_rt: T.int32, S_rt: T.int32,
    ):
        with T.MixedKernel(CUBE_CORES, sids=2) as (bx, sid):
            with T.Cube():
                b_c, s_c = T.max(T.int32(1), T.min(B_sym, T.int32(256))), T.max(T.int32(1), T.min(S_rt, T.int32(8)))
                M_rt = b_c * s_c
                ep_c = T.alloc_var("uint64", init=T.Cast("uint64", Epoch[0]) + T.uint64(1))
                slot_c = T.Cast("int32", ep_c & T.uint64(1))
                yg_sc_u16 = T.view(WsYgSc, shape=(M_CAP, SF_P_PAIRS), dtype="uint16")
                tail_pp = T.make_tensor_from_addr(T.access_ptr(WsQKV[0, 0], "rw", extent=128 * H_DIM * 2), (128, H_DIM), "bfloat16")
                banks, sf = T.alloc_l1((29, 64, 256), "float8_e4m3fn"), T.alloc_l1((192, 128), "uint16")
                a0, b0 = T.alloc_l0a((2, 256, 128), "float8_e4m3fn"), T.alloc_l0b((2, 256, 128), "float8_e4m3fn")
                sa0, sb0, acc = T.alloc_l0a_sf(a0), T.alloc_l0b_sf(b0), T.alloc_l0c((192, 336), "float32")
                T.set_mmad_direction("n")
                if warm_c > 0: cube_m10_warm_wqkv(W_qkv, W_fa, W_ga, W_fb, W_gb, banks, bx, warm_c)
                if is_tp:
                    _aic_wait_aiv0(bx, 0, 0)
                    x_in_f8 = T.make_tensor_from_addr(PeerPtrs[rank] + T.Cast("int64", off_x0 + slot_c * x_bytes), (M_CAP, H_DIM), "float8_e4m3fn")
                    sc_in_u16 = T.make_tensor_from_addr(PeerPtrs[rank] + T.Cast("int64", off_sc0 + slot_c * sc_bytes), (M_CAP, SF_H_PAIRS), "uint16")
                    out_dst = T.StridedTensor((2, M_CAP, H_DIM), (p_elems, H_DIM, 1), "bfloat16", data=MyPP.data)
                    out_sl = slot_c
                else:
                    _aic_wait_aiv(0)
                    x_in_f8, sc_in_u16 = WsX, WsSc
                    out_dst = T.make_tensor_from_addr(T.access_ptr(Out[0], "rw", extent=loc_rows_sym * H_DIM * 2), (1, M_CAP, H_DIM), "bfloat16")
                    out_sl = T.int32(0)
                if M_rt <= 64:
                    cube_m10_qkv_aux(x_in_f8, sc_in_u16, W_qkv, SW_qkv, W_fa, SW_fa, W_ga, SW_ga, W_beta, SW_beta, W_fb, W_gb, WsQKV, WsBeta, WsFa, WsGa, WsDecay, WsGate, banks, sf, a0, b0, sa0, sb0, acc, bx, T.int32(0), m_half=32, weight_nd=weight_nd, w_l2="normal_lv", out_l2="normal_lv", wait_k8_fid=(13 if is_tp else -1), do_wait_k8=T.int32(1), ga_nd=ga_nd, fb_nd=fb_nd, gb_nd=gb_nd)
                elif M_rt <= 128:
                    cube_m10_qkv_aux(x_in_f8, sc_in_u16, W_qkv, SW_qkv, W_fa, SW_fa, W_ga, SW_ga, W_beta, SW_beta, W_fb, W_gb, WsQKV, WsBeta, WsFa, WsGa, WsDecay, WsGate, banks, sf, a0, b0, sa0, sb0, acc, bx, T.int32(0), m_half=64, weight_nd=weight_nd, w_l2="normal_lv", out_l2="normal_lv", wait_k8_fid=(13 if is_tp else -1), do_wait_k8=T.int32(1), ga_nd=ga_nd, fb_nd=fb_nd, gb_nd=gb_nd)
                elif M_rt <= 512:
                    for ti in T.serial((M_rt + 255) // 256):
                        cube_m10_qkv_aux(x_in_f8, sc_in_u16, W_qkv, SW_qkv, W_fa, SW_fa, W_ga, SW_ga, W_beta, SW_beta, W_fb, W_gb, WsQKV, WsBeta, WsFa, WsGa, WsDecay, WsGate, banks, sf, a0, b0, sa0, sb0, acc, bx, T.min(ti * 256, M_CAP - 256), m_half=128, weight_nd=weight_nd, w_l2="normal_lv", out_l2="normal_lv", wait_k8_fid=(13 if is_tp else -1), do_wait_k8=T.if_then_else(ti == 0, T.int32(1), T.int32(0)), ga_nd=ga_nd, fb_nd=fb_nd, gb_nd=gb_nd)
                else:
                    for ti in T.serial((M_rt + 383) // 384):
                        cube_m10_qkv_aux(x_in_f8, sc_in_u16, W_qkv, SW_qkv, W_fa, SW_fa, W_ga, SW_ga, W_beta, SW_beta, W_fb, W_gb, WsQKV, WsBeta, WsFa, WsGa, WsDecay, WsGate, banks, sf, a0, b0, sa0, sb0, acc, bx, T.min(ti * 384, M_CAP - 384), m_half=192, weight_nd=weight_nd, w_l2="normal_lv", out_l2="normal_lv", wait_k8_fid=(13 if is_tp else -1), do_wait_k8=T.if_then_else(ti == 0, T.int32(1), T.int32(0)), ga_nd=ga_nd, fb_nd=fb_nd, gb_nd=gb_nd)
                _aic_barrier_and_wake_aiv(0, 2)
                wo_pre = T.make_tensor_from_addr(T.access_ptr(banks[0, 0, 0], "rw", extent=O_BN * 1024), (O_BN, 1024), "float8_e4m3fn", storage_scope="shared.l1")
                wo_pre_nz = T.view(wo_pre, (32, O_BN, 32), dtype="uint8")
                swo_pre = T.make_tensor_from_addr(T.access_ptr(banks[28, 0, 0], "rw", extent=O_BN * 32 * 2), (O_BN, 32), "uint16", storage_scope="shared.l1")
                _wl = {swo_pre: make_ascend_sf_layout(swo_pre), (wo_pre if weight_nd else wo_pre_nz): make_ascend_major_k_layout(wo_pre if weight_nd else wo_pre_nz)}
                T.annotate_layout(_wl)
                T.copy(SW_o[bx * O_BN : (bx + 1) * O_BN, :], swo_pre[:, :24], l2_cache_ctrl="notalloc_clean")
                for ki in T.Unroll(4, explicit=True):
                    if weight_nd: T.copy(W_o[bx * O_BN : (bx + 1) * O_BN, ki * 256 : (ki + 1) * 256], wo_pre[:, ki * 256 : (ki + 1) * 256], l2_cache_ctrl="notalloc_clean")
                    else: T.copy(W_o[ki * 8 : (ki + 1) * 8, bx * O_BN : (bx + 1) * O_BN, :], wo_pre_nz[ki * 8 : (ki + 1) * 8, :, :], l2_cache_ctrl="notalloc_clean")
                _m10_ev("MTE2_MTE1")
                m_pad = ((M_rt + 127) // 128) * 128
                m_store = T.if_then_else(p_elems >= m_pad * H_DIM, m_pad, M_rt) if is_tp else M_rt
                cube_m10_oproj_dyn(WsYgFP8, yg_sc_u16, W_o, SW_o, out_dst, tail_pp, out_sl, banks, sf, a0, b0, sa0, sb0, acc, bx, m_store, M_CAP, False, 1, weight_nd=weight_nd, w_l2="notalloc_clean", out_l2=("normal_lv" if is_tp else "notalloc_clean"), wait_fid=8)
                _aic_barrier_and_wake_aiv(8, 6); _m10_ev("FIX_S"); T.set_mmad_direction("m")
            with T.Vector():
                aiv_id = bx * 2 + sid
                b_c, bl_c = T.max(T.int32(1), T.min(B_sym, T.int32(256))), T.max(T.int32(1), T.min(b_local_rt, T.int32(256)))
                s_c = T.max(T.int32(1), T.min(S_rt, T.int32(8)))
                M_rt = b_c * s_c
                ep = T.alloc_var("uint64", init=T.Cast("uint64", Epoch[0]) + T.uint64(1))
                ep_u32, slot = T.Cast("uint32", ep), T.Cast("int32", ep & T.uint64(1))
                tail_pp = T.make_tensor_from_addr(T.access_ptr(WsQKV[0, 0], "rw", extent=128 * H_DIM * 2), (128, H_DIM), "bfloat16")
                _r = lambda d: (rank + 1 + (aiv_id + d) % 7) & 7
                _p = lambda r, sz, dt: T.make_tensor_from_addr(PeerPtrs[r], (sz,), dt)
                loc_u32 = _p(rank, SYM_MAX_U32, "uint32")
                p0, p1, p2, p3 = _p(rank, SYM_MAX_U8, "uint8"), _p(_r(0), SYM_MAX_U8, "uint8"), _p(_r(1), SYM_MAX_U8, "uint8"), _p(_r(2), SYM_MAX_U8, "uint8")
                p4, p5, p6, p7 = _p(_r(3), SYM_MAX_U8, "uint8"), _p(_r(4), SYM_MAX_U8, "uint8"), _p(_r(5), SYM_MAX_U8, "uint8"), _p(_r(6), SYM_MAX_U8, "uint8")
                pb0, pb1, pb2, pb3 = _p(rank, SYM_MAX_BF, "bfloat16"), _p(_r(0), SYM_MAX_BF, "bfloat16"), _p(_r(1), SYM_MAX_BF, "bfloat16"), _p(_r(2), SYM_MAX_BF, "bfloat16")
                pb4, pb5, pb6, pb7 = _p(_r(3), SYM_MAX_BF, "bfloat16"), _p(_r(4), SYM_MAX_BF, "bfloat16"), _p(_r(5), SYM_MAX_BF, "bfloat16"), _p(_r(6), SYM_MAX_BF, "bfloat16")
                base_x, base_sc, slot_p_bf = off_x0 + slot * x_bytes, off_sc0 + slot * sc_bytes, off_p0_bf + slot * p_elems
                ub = T.alloc_shared((232 * 1024,), "uint8")
                _u = lambda off, sh, dt, ext: T.make_tensor_from_addr(T.access_ptr(ub[off], "rw", extent=ext), sh, dt, storage_scope="shared")
                ub_csl, ub_isl = _u(0, (256,), "int32", 1024), _u(1024, (256,), "int32", 1024)
                ub_cacc, ub_nacc = _u(2048, (256,), "int32", 1024), _u(3072, (256,), "int32", 1024)
                ub_alog, ub_sig, ub_poll = _u(4096, (N_HEADS,), "float32", 64), _u(4160, (8,), "uint32", 32), _u(4224, (8,), "uint32", 32)
                ub_normw, ub_normw_bf = _u(4352, (HEAD_DIM,), "float32", 512), _u(4864, (HEAD_DIM,), "bfloat16", 256)
                ub_dtbias, ub_filters = _u(5120, (N_HEADS, HEAD_DIM), "float32", 6144), _u(11264, (144, HEAD_DIM), "bfloat16", 36864)
                S0 = 49152
                ub_ag_u8, ub_ag_bf = _u(S0, (32768,), "uint8", 32768), _u(S0, (16384,), "bfloat16", 32768)
                pad64, pc64, ps64, pi64 = T.Cast("int64", pad_slot_id), T.Cast("int64", pool_c), T.Cast("int64", pool_s), T.Cast("int64", pool_init)
                for bi in T.serial(b_c):
                    ub_cacc[bi] = ConvAcc[bi]; ub_nacc[bi] = NumAcc[bi]
                    vc = T.Cast("int64", ConvSlots[bi])
                    ub_csl[bi] = T.if_then_else((vc >= T.int64(0)) and (vc > pad64) and (vc < pc64), T.Cast("int32", vc), T.int32(-1))
                    if has_init_src:
                        vi = T.Cast("int64", InitSlots[bi])
                        ub_isl[bi] = T.if_then_else((vi >= T.int64(0)) and (vi > pad64) and (vi < pi64), T.Cast("int32", vi), T.int32(-1))
                    else:
                        it0 = T.max(T.int32(0), T.min(ub_nacc[bi] - 1, s_c - 1))
                        vi = T.Cast("int64", SsmSlots[bi]) if rec_is_5d else T.Cast("int64", SsmSlots[bi * s_c + it0])
                        ub_isl[bi] = T.if_then_else((vi >= T.int64(0)) and (vi > pad64) and (vi < ps64), T.Cast("int32", vi), T.int32(-1))
                T.ascend_set_flag("S_MTE2", 0); T.ascend_wait_flag("S_MTE2", 0)
                if is_tp:
                    tp_ag_dyn_m10(X_bf16, X_loc, SC_loc, ub_ag_bf, ub_ag_u8, aiv_id, rank, 0, scale_alg, base_x, base_sc, bl_c, s_c, in_is_bf16, ub_csl, ub_isl, p0, p1, p2, p3, p4, p5, p6, p7, 1)
                    aiv_sync_inter(12); tp_push_sig_only_8aiv(rank, 0, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig)
                    if aiv_id < 8 and aiv_id != rank:
                        while loc_u32[off_sig0_u32 + slot * 2048 + 0 * 128 + aiv_id * 16] < ep_u32: pass
                    aiv_sync_inter(13)
                    if aiv_id == 0: T.ascend_cross_core_set_flag(4, "PIPE_S", 0)
                    tp_ag_dyn_m10(X_bf16, X_loc, SC_loc, ub_ag_bf, ub_ag_u8, aiv_id, rank, 1, scale_alg, base_x, base_sc, bl_c, s_c, in_is_bf16, ub_csl, ub_isl, p0, p1, p2, p3, p4, p5, p6, p7, 1)
                    aiv_sync_inter(12); tp_push_sig_only_8aiv(rank, 10, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig)
                    if aiv_id < 8 and aiv_id != rank:
                        while loc_u32[off_sig0_u32 + slot * 2048 + 10 * 128 + aiv_id * 16] < ep_u32: pass
                    _rs22_arrive(13)
                    if aiv_id == 0: _rs22_wait(13); T.ascend_cross_core_set_flag(4, "PIPE_S", 13)
                else:
                    if in_is_bf16: aiv_quant_bf16_local_m10(X_bf16, WsX, WsSc, ub_ag_bf, ub_ag_u8, aiv_id, M_rt, scale_alg)
                    else: aiv_copy_fp8_local_m10(X_loc, SC_loc, WsX, WsSc, ub_ag_u8, aiv_id, M_rt, M_CAP)
                    _aiv_barrier_and_wake_aic(0, 12)
                raw_cw = _u(S0, (3 * P_DIM * 4,), "bfloat16", 3 * P_DIM * 4 * 2)
                T.copy(ALog[:], ub_alog[:], l2_cache_ctrl="normal_fv")
                T.copy(T.view(DtBias, shape=(N_HEADS, HEAD_DIM), dtype="float32")[:, :], ub_dtbias[:, :], l2_cache_ctrl="normal_fv")
                if norm_is_bf16: T.copy(NormW[:], ub_normw_bf[:], l2_cache_ctrl="normal_fv")
                else: T.copy(NormW[:], ub_normw[:], l2_cache_ctrl="normal_fv")
                T.copy(ConvW[:], raw_cw[:], l2_cache_ctrl="normal_fv")
                _m10_ev("MTE2_V")
                if norm_is_bf16:
                    with T.SimdVF():
                        m32 = S_SIMD.pset(32, "PAT_ALL")
                        S_SIMD.vsts(ub_normw[0], _unpack_16_64(ub_normw_bf, 0, m32), m32, "NORM_B32")
                        S_SIMD.vsts(ub_normw[64], _unpack_16_64(ub_normw_bf, 64, m32), m32, "NORM_B32")
                vf_pre_deinterleave_convw_3h(raw_cw, ub_filters, 0, full=True)
                T.ascend_pipe_barrier("PIPE_V")
                if is_tp and aiv_id != 0: _rs22_wait(13)
                _aiv_wait_aic(0)
                nr_h_f32 = _u(S0, (HEAD_DIM, HEAD_DIM), "float32", 65536)
                nr_h_io_init_1d = _u(S0 + 65536, (HEAD_DIM * HEAD_DIM,), init_dt, 32768) if init_is_16 else T.view(nr_h_f32, (HEAD_DIM * HEAD_DIM,), "float32")
                nr_h_io_init_2d = T.view(nr_h_io_init_1d, (HEAD_DIM, HEAD_DIM), init_dt) if init_is_16 else nr_h_f32
                nr_h_io_rec_1d = _u(S0 + 65536, (HEAD_DIM * HEAD_DIM,), rec_dt, 32768) if rec_is_16 else T.view(nr_h_f32, (HEAD_DIM * HEAD_DIM,), "float32")
                nr_h_io_rec_2d = T.view(nr_h_io_rec_1d, (HEAD_DIM, HEAD_DIM), rec_dt) if rec_is_16 else nr_h_f32
                nr_cs, nr_qkv = _u(S0 + 98304, (3, 3, HEAD_DIM), "bfloat16", 2560), _u(S0 + 100864, (3, 8, HEAD_DIM), "bfloat16", 6144)
                nr_dec, nr_gate = _u(S0 + 107008, (8, HEAD_DIM), "bfloat16", 2048), _u(S0 + 109056, (8, HEAD_DIM), "bfloat16", 2048)
                nr_beta, nr_q = _u(S0 + 111104, (8, 16), "bfloat16", 256), _u(S0 + 111360, (8, HEAD_DIM), "float32", 4096)
                nr_k, nr_v = _u(S0 + 115456, (8, HEAD_DIM), "float32", 4096), _u(S0 + 119552, (8, HEAD_DIM), "float32", 4096)
                nr_g, nr_b = _u(S0 + 123648, (8, HEAD_DIM), "float32", 4096), _u(S0 + 127744, (8,), "float32", 256)
                nr_qknorm, nr_u, nr_y = _u(S0 + 128000, (16,), "float32", 256), _u(S0 + 128256, (HEAD_DIM,), "float32", 512), _u(S0 + 128768, (HEAD_DIM,), "float32", 512)
                nr_yg_q, nr_yg_sc = _u(S0 + 129280, (8, P_DIM), "float8_e4m3fn", 12288), _u(S0 + 141568, (8, N_HEADS), "uint32", 512)
                nr_zq, nr_zw = _u(S0 + 142080, (8, P_DIM), "float8_e4m3fn", 12288), _u(S0 + 154368, (8, N_HEADS), "uint32", 512)
                nr_zq_u32, nr_zw_u32 = T.view(nr_zq, (3072,), "uint32"), _u(S0 + 154368, (128,), "uint32", 512)
                with T.SimdVF():
                    m32 = S_SIMD.pset(32, "PAT_ALL"); zu = S_SIMD.vdup(T.uint32(0), "uint32")
                    for zi in range(48): S_SIMD.vsts(nr_zq_u32[zi * 64], zu, m32)
                    S_SIMD.vsts(nr_zw_u32[0], zu, m32); S_SIMD.vsts(nr_zw_u32[64], zu, m32)
                _m10_ev("V_MTE3")
                for b in T.serial(aiv_id, b_c, NUM_AIV):
                    csl, isl, row0 = ub_csl[b], ub_isl[b], b * s_c
                    ca_off = T.max(T.int32(0), T.min(ub_cacc[b] - 1, conv_l - 3))
                    if isl < 0:
                        if csl >= 0:
                            for h in T.serial(N_HEADS):
                                for br in T.serial(3):
                                    cc = br * P_DIM + h * HEAD_DIM
                                    T.copy(ConvState[csl, ca_off : ca_off + 3, cc : cc + HEAD_DIM], nr_cs[br, :, :], l2_cache_ctrl="notalloc_keep")
                                    T.copy(WsQKV[row0 : row0 + s_c, cc : cc + HEAD_DIM], nr_qkv[br, 0:s_c, :], l2_cache_ctrl="normal_fv")
                                _m10_ev("MTE2_MTE3")
                                for br in T.serial(3):
                                    cc = br * P_DIM + h * HEAD_DIM
                                    T.copy(nr_cs[br, 1:3, :], ConvState[csl, 0:2, cc : cc + HEAD_DIM], l2_cache_ctrl="notalloc_clean")
                                    T.copy(nr_qkv[br, 0:s_c, :], ConvState[csl, 2 : 2 + s_c, cc : cc + HEAD_DIM], l2_cache_ctrl="notalloc_clean")
                                _m10_ev("MTE3_MTE2")
                        T.copy(nr_zq[0:s_c, :], WsYgFP8[row0 : row0 + s_c, :], l2_cache_ctrl="normal_lv")
                        T.copy(nr_zw[0:s_c, :], WsYgSc[row0 : row0 + s_c, :], l2_cache_ctrl="normal_lv")
                    else:
                        T.copy(WsBeta[row0 : row0 + s_c, :], nr_beta[0:s_c, :], l2_cache_ctrl="normal_fv")
                        init_t = T.max(T.int32(0), T.min(ub_nacc[b] - 1, s_c - 1))
                        ssm_b5d = T.Cast("int64", SsmSlots[b]) if rec_is_5d else T.int64(-1)
                        for h in T.serial(N_HEADS):
                            if has_init_src:
                                T.copy(InitSrc[isl, h, :, :], nr_h_io_init_2d[:, :] if init_is_16 else nr_h_f32[:, :], l2_cache_ctrl="notalloc_clean")
                            elif rec_is_5d:
                                T.copy(RecState[isl, init_t, h, :, :], nr_h_io_init_2d[:, :] if init_is_16 else nr_h_f32[:, :], l2_cache_ctrl="notalloc_clean")
                            else:
                                T.copy(RecState[isl, h, :, :], nr_h_io_init_2d[:, :] if init_is_16 else nr_h_f32[:, :], l2_cache_ctrl="notalloc_clean")
                            for br in T.serial(3):
                                cc = br * P_DIM + h * HEAD_DIM
                                if csl >= 0: T.copy(ConvState[csl, ca_off : ca_off + 3, cc : cc + HEAD_DIM], nr_cs[br, :, :], l2_cache_ctrl="notalloc_keep")
                                T.copy(WsQKV[row0 : row0 + s_c, cc : cc + HEAD_DIM], nr_qkv[br, 0:s_c, :], l2_cache_ctrl="normal_fv")
                            T.copy(WsDecay[row0 : row0 + s_c, h * HEAD_DIM : (h + 1) * HEAD_DIM], nr_dec[0:s_c, :], l2_cache_ctrl="normal_fv")
                            T.copy(WsGate[row0 : row0 + s_c, h * HEAD_DIM : (h + 1) * HEAD_DIM], nr_gate[0:s_c, :], l2_cache_ctrl="normal_fv")
                            _m10_ev("MTE2_V")
                            if csl >= 0:
                                _m10_ev("MTE2_MTE3")
                                for br in T.serial(3):
                                    cc = br * P_DIM + h * HEAD_DIM
                                    T.copy(nr_cs[br, 1:3, :], ConvState[csl, 0:2, cc : cc + HEAD_DIM], l2_cache_ctrl="notalloc_clean")
                                    T.copy(nr_qkv[br, 0:s_c, :], ConvState[csl, 2 : 2 + s_c, cc : cc + HEAD_DIM], l2_cache_ctrl="notalloc_clean")
                                _m10_ev("MTE3_MTE2")
                            else:
                                with T.SimdVF():
                                    m16 = S_SIMD.pset(16, "PAT_ALL"); zb = S_SIMD.vdup(T.bfloat16(0.0), "bfloat16")
                                    for br in range(3):
                                        for ci in range(3): S_SIMD.vsts(nr_cs[br, ci, 0], zb, m16, "NORM_B16")
                                T.ascend_pipe_barrier("PIPE_V")
                            if init_is_16:
                                with T.SimdVF():
                                    m32 = S_SIMD.pset(32, "PAT_ALL")
                                    for v in T.serial(HEAD_DIM):
                                        S_SIMD.vsts(nr_h_f32[v, 0], _unpack_16_64(nr_h_io_init_1d, v * HEAD_DIM, m32), m32, "NORM_B32")
                                        S_SIMD.vsts(nr_h_f32[v, 64], _unpack_16_64(nr_h_io_init_1d, v * HEAD_DIM + 64, m32), m32, "NORM_B32")
                                T.ascend_pipe_barrier("PIPE_V")
                            vf_nr_conv_prep_m10(nr_cs, nr_qkv, nr_dec, nr_beta, ub_filters, ub_alog, ub_dtbias, nr_q, nr_k, nr_v, nr_g, nr_b, nr_qknorm, h, s_c, lower_bound_val)
                            for t in T.serial(s_c):
                                vf_nr_step_m10(nr_h_f32, nr_h_io_rec_1d, nr_q, nr_k, nr_v, nr_g, nr_b, nr_u, nr_y, nr_gate, ub_normw, nr_yg_q, nr_yg_sc, t, h, scale_val, rms_norm_eps, scale_alg, rec_is_16)
                                _m10_ev("V_MTE3")
                                if rec_is_5d:
                                    if (ssm_b5d >= T.int64(0)) and (ssm_b5d > pad64) and (ssm_b5d < ps64):
                                        T.copy(nr_h_io_rec_2d[:, :] if rec_is_16 else nr_h_f32[:, :], RecState[ssm_b5d, t, h, :, :], l2_cache_ctrl="notalloc_clean")
                                else:
                                    osl = T.Cast("int64", SsmSlots[b * s_c + t])
                                    if (osl >= T.int64(0)) and (osl > pad64) and (osl < ps64):
                                        T.copy(nr_h_io_rec_2d[:, :] if rec_is_16 else nr_h_f32[:, :], RecState[osl, h, :, :], l2_cache_ctrl="notalloc_clean")
                                _m10_ev("MTE3_V")
                            _m10_ev("V_MTE2")
                        _m10_ev("V_MTE3")
                        T.copy(nr_yg_q[0:s_c, :], WsYgFP8[row0 : row0 + s_c, :], l2_cache_ctrl="normal_lv")
                        T.copy(nr_yg_sc[0:s_c, :], WsYgSc[row0 : row0 + s_c, :], l2_cache_ctrl="normal_lv")
                        _m10_ev("MTE3_V")
                T.ascend_pipe_barrier("PIPE_MTE3")
                _aiv_barrier_and_wake_aic(8, 2)
                if is_tp:
                    my_holes = T.alloc_var("int32", init=T.int32(0))
                    for u_h in T.serial(bl_c):
                        if ub_isl[rank * bl_c + u_h] < 0: my_holes = T.int32(1)
                    rs_recv2 = _u(8192, (2, 8, 1024), "bfloat16", 32768)
                    rs_out2 = _u(73728, (2, 1024), "bfloat16", 4096)
                    rs_zero = _u(77824, (1024,), "bfloat16", 2048)
                    if my_holes != 0:
                        with T.SimdVF():
                            m16 = S_SIMD.pset(16, "PAT_ALL"); zb = S_SIMD.vdup(T.bfloat16(0.0), "bfloat16")
                            for zi in range(8): S_SIMD.vsts(rs_zero[zi * 128], zb, m16, "NORM_B16")
                        _m10_ev("V_MTE3")
                _aiv_wait_aic(8)
                tail_n = M_rt % 128
                if tail_n > 0 and (not is_tp or p_elems < ((M_rt + 127) // 128) * 128 * H_DIM):
                    tail_r0 = (M_rt // 128) * 128
                    tail_buf = _u(81920, (H_DIM,), "bfloat16", H_DIM * 2)
                    for tr in T.serial(aiv_id, tail_n, NUM_AIV):
                        T.copy(tail_pp[tr, :], tail_buf[:H_DIM], l2_cache_ctrl="normal_fv")
                        _m10_ev("MTE2_MTE3")
                        if is_tp: T.copy(tail_buf[:H_DIM], pb0[slot_p_bf + (tail_r0 + tr) * H_DIM : slot_p_bf + (tail_r0 + tr + 1) * H_DIM], l2_cache_ctrl="normal_lv")
                        else: T.copy(tail_buf[:H_DIM], Out[(tail_r0 + tr) * H_DIM : (tail_r0 + tr + 1) * H_DIM], l2_cache_ctrl="notalloc_clean")
                        _m10_ev("MTE3_MTE2")
                    T.ascend_pipe_barrier("PIPE_MTE3")
                    if is_tp: aiv_sync_inter(4)
                if is_tp:
                    tp_push_sig_only_8aiv(rank, 4, off_sig0_u32, aiv_id, slot, ep_u32, SYM_MAX_U32, loc_u32, PeerPtrs, ub_sig)
                    if aiv_id < 8 and aiv_id != rank:
                        while loc_u32[off_sig0_u32 + slot * 2048 + 4 * 128 + aiv_id * 16] < ep_u32: pass
                    aiv_sync_inter(5)
                    tp_rs_dyn_m10(Out, rs_recv2, rs_out2, rs_zero, aiv_id, rank, my_holes, bl_c, s_c, ub_isl, slot_p_bf, pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7)
                    aiv_sync_inter(6)
                    if aiv_id == 0: Epoch[0] = T.Cast("int64", ep)
    return tilelang.compile(megakda_m10_nonreplay_kernel, target="ascend", out_idx=None, pass_configs=_PASS_CONFIGS_NOREUSE, compile_flags=_COMPILE_FLAGS)
@lru_cache(maxsize=128)
def _compile_commit_replayssm(N: int, L: int, st_dt: str, has_track: bool, s_dt: str = "int32", r_dt: str = "int32", t_dt: str = "int32"):
    nl, pool_s, pool_r, B = T.symbolic("nl"), T.symbolic("pool_s"), T.symbolic("pool_r"), T.symbolic("B")
    state_is_16 = st_dt != "float32"
    @T.macro
    def _run_range(RawK, RawV, RingG, RingBeta, rk_ub, rv_ub, gk_ub, bt_ub, sc_ub, layer, rslot, h, r_start, r_count, st16_ub, st_f32_ub):
        for ch in T.serial((r_count + 5) // 6):
            r0 = r_start + ch * 6
            cl = T.if_then_else(r_start + r_count - r0 <= 6, r_start + r_count - r0, 6)
            T.copy(RawK[layer, rslot, h, r0 : r0 + cl, :], T.view(rk_ub, shape=(6, HEAD_DIM), dtype="bfloat16")[:cl, :], l2_cache_ctrl="notalloc_keep")
            T.copy(RawV[layer, rslot, h, r0 : r0 + cl, :], T.view(rv_ub, shape=(6, HEAD_DIM), dtype="bfloat16")[:cl, :], l2_cache_ctrl="notalloc_keep")
            T.copy(RingG[layer, rslot, h, r0 : r0 + cl, :], T.view(gk_ub, shape=(6, HEAD_DIM), dtype="float32")[:cl, :], l2_cache_ctrl="notalloc_keep")
            T.copy(RingBeta[layer, rslot, h, r0 : r0 + cl], bt_ub[:cl], l2_cache_ctrl="notalloc_keep")
            T.ascend_set_flag("MTE2_V", 0); T.ascend_wait_flag("MTE2_V", 0)
            vf_replay_chunk(st16_ub, st_f32_ub, 0, sc_ub, 0, rk_ub, 0, rv_ub, 0, gk_ub, 0, bt_ub, 0, cl, state_is_16)
            T.ascend_set_flag("V_MTE2", 0); T.ascend_wait_flag("V_MTE2", 0)
    @T.prim_func
    def commit_replay_kernel(
        State: T.Tensor((nl, pool_s, N, HEAD_DIM, HEAD_DIM), st_dt),
        RawK: T.Tensor((nl, pool_r, N, L, HEAD_DIM), "bfloat16"),
        RawV: T.Tensor((nl, pool_r, N, L, HEAD_DIM), "bfloat16"),
        RingG: T.Tensor((nl, pool_r, N, L, HEAD_DIM), "float32"),
        RingBeta: T.Tensor((nl, pool_r, N, L), "float32"),
        SsmSlots: T.Tensor((B,), s_dt), RingSlots: T.Tensor((B,), r_dt),
        AcceptLens: T.Tensor((B,), "int32"), TrackIdx: T.Tensor((B,), t_dt), StepsTrack: T.Tensor((B,), "int32"),
        null_block_id: T.int32,
    ):
        with T.MixedKernel(CUBE_CORES, sids=2) as (bx, sid):
            with T.Cube(): pass
            with T.Vector():
                aiv_id = bx * 2 + sid
                st16_ub = T.alloc_shared((16384 if state_is_16 else 128,), st_dt if state_is_16 else "bfloat16")
                st_f32_ub = T.alloc_shared((64 if state_is_16 else 16384,), "float32")
                rk_ub, rv_ub = T.alloc_shared((6 * HEAD_DIM,), "bfloat16"), T.alloc_shared((6 * HEAD_DIM,), "bfloat16")
                gk_ub, bt_ub, sc_ub = T.alloc_shared((6 * HEAD_DIM,), "float32"), T.alloc_shared((64,), "float32"), T.alloc_shared((3840,), "float32")
                for item in T.serial(aiv_id, nl * B * N, NUM_AIV):
                    layer, rem = item // (B * N), item % (B * N)
                    b, h = rem // N, rem % N
                    sslot, rslot, acc_raw = T.Cast("int64", SsmSlots[b]), T.Cast("int64", RingSlots[b]), AcceptLens[b]
                    nb64, ps64, pr64 = T.Cast("int64", null_block_id), T.Cast("int64", pool_s), T.Cast("int64", pool_r)
                    if sslot >= T.int64(0) and sslot > nb64 and sslot < ps64 and rslot >= T.int64(0) and rslot > nb64 and rslot < pr64 and acc_raw > 0:
                        acc = T.if_then_else(acc_raw <= L, acc_raw, L)
                        if state_is_16: T.copy(State[layer, sslot, h, :, :], T.view(st16_ub, shape=(HEAD_DIM, HEAD_DIM), dtype=st_dt), l2_cache_ctrl="notalloc_clean")
                        else: T.copy(State[layer, sslot, h, :, :], T.view(st_f32_ub, shape=(HEAD_DIM, HEAD_DIM), dtype="float32"), l2_cache_ctrl="notalloc_clean")
                        tslot = T.alloc_var("int64", init=T.int64(-1))
                        do_trk = T.alloc_var("int32", init=T.int32(0))
                        n_pre = T.alloc_var("int32", init=acc)
                        n_segs = T.alloc_var("int32", init=T.int32(1))
                        if has_track:
                            tslot = T.Cast("int64", TrackIdx[b])
                            tstep = StepsTrack[b]
                            if tslot >= T.int64(0) and tslot > nb64 and tslot < ps64 and tstep >= 0 and tstep < acc:
                                do_trk = T.int32(1)
                                n_pre = tstep + 1
                                if n_pre < acc: n_segs = T.int32(2)
                        for seg in T.serial(n_segs):
                            r_s = T.if_then_else(seg == 0, T.int32(0), n_pre)
                            r_c = T.if_then_else(seg == 0, n_pre, acc - n_pre)
                            _run_range(RawK, RawV, RingG, RingBeta, rk_ub, rv_ub, gk_ub, bt_ub, sc_ub, layer, rslot, h, r_s, r_c, st16_ub, st_f32_ub)
                            if has_track and seg == 0 and do_trk != 0:
                                T.ascend_set_flag("V_MTE3", 0); T.ascend_wait_flag("V_MTE3", 0)
                                if state_is_16: T.copy(T.view(st16_ub, shape=(HEAD_DIM, HEAD_DIM), dtype=st_dt), State[layer, tslot, h, :, :], l2_cache_ctrl="notalloc_clean")
                                else: T.copy(T.view(st_f32_ub, shape=(HEAD_DIM, HEAD_DIM), dtype="float32"), State[layer, tslot, h, :, :], l2_cache_ctrl="notalloc_clean")
                                T.ascend_set_flag("MTE3_V", 0); T.ascend_wait_flag("MTE3_V", 0)
                        T.ascend_set_flag("V_MTE3", 0); T.ascend_wait_flag("V_MTE3", 0)
                        if state_is_16: T.copy(T.view(st16_ub, shape=(HEAD_DIM, HEAD_DIM), dtype=st_dt), State[layer, sslot, h, :, :], l2_cache_ctrl="notalloc_clean")
                        else: T.copy(T.view(st_f32_ub, shape=(HEAD_DIM, HEAD_DIM), dtype="float32"), State[layer, sslot, h, :, :], l2_cache_ctrl="notalloc_clean")
                        T.ascend_set_flag("MTE3_MTE2", 0); T.ascend_wait_flag("MTE3_MTE2", 0)
    return tilelang.compile(commit_replay_kernel, target="ascend", out_idx=None, pass_configs=_PASS_CONFIGS_NOREUSE, compile_flags=_COMPILE_FLAGS)
_DYN_B_CAP, _DYN_M_CAP, _DYN_LOC_CAP = 256, ((256 * 8 + 512 + 127) // 128) * 128, 256 * 8
def _norm_slot_idx(t: Optional[torch.Tensor], B: int, dev: torch.device, default_val: int = -1) -> torch.Tensor:
    if t is None: return torch.full((B,), default_val, dtype=torch.int32, device=dev)
    if t.dtype not in (torch.int32, torch.int64): raise ValueError(f"Slot index tensor must be int32 or int64, got {t.dtype}")
    t1 = t.reshape(-1)
    n = int(t1.numel())
    if n == B and t1.is_contiguous(): return t1
    if n > B: raise ValueError(f"Slot index tensor length {n} exceeds batch size B={B}")
    tc = t1.contiguous()
    if n == B: return tc
    out = torch.full((B,), default_val, dtype=t1.dtype, device=dev)
    if n > 0: out[:n].copy_(tc)
    return out
def _norm_idx_i32(t: Optional[torch.Tensor], B: int, dev: torch.device, default_val: int = 0) -> torch.Tensor:
    if t is None: return torch.full((B,), default_val, dtype=torch.int32, device=dev)
    if t.dtype not in (torch.int32, torch.int64): raise ValueError(f"Index tensor must be int32 or int64, got {t.dtype}")
    t1 = t.reshape(-1)
    n = int(t1.numel())
    if n == B and t1.dtype == torch.int32 and t1.is_contiguous(): return t1
    if n > B: raise ValueError(f"Index tensor length {n} exceeds batch size B={B}")
    t32 = t1.to(torch.int32).contiguous() if t1.dtype != torch.int32 else t1.contiguous()
    if n == B: return t32
    out = torch.full((B,), default_val, dtype=torch.int32, device=dev)
    if n > 0: out[:n].copy_(t32)
    return out
def _norm_conv_w_ch_major(w_conv: torch.Tensor, P3: int, N: int = N_HEADS) -> torch.Tensor:
    if w_conv.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"conv1d_weight must be bfloat16 or float32, got {w_conv.dtype}")
    w = w_conv.to(torch.bfloat16) if w_conv.dtype != torch.bfloat16 else w_conv
    if w.ndim == 3 and tuple(w.shape) == (3, 4, HEAD_DIM):
        return w.permute(0, 2, 1).unsqueeze(1).expand(3, N, HEAD_DIM, 4).contiguous().reshape(P3 * 4)
    if w.ndim == 2 and tuple(w.shape) == (4, P3):
        return w.transpose(0, 1).contiguous().reshape(P3 * 4)
    if w.ndim == 4 and tuple(w.shape) == (3, N, 4, HEAD_DIM):
        return w.permute(0, 1, 3, 2).contiguous().reshape(P3 * 4)
    if w.ndim == 4 and tuple(w.shape) == (3, N, HEAD_DIM, 4):
        return w.contiguous().reshape(P3 * 4)
    if (w.ndim == 3 and tuple(w.shape) == (P3, 1, 4)) or (w.ndim == 2 and tuple(w.shape) == (P3, 4)):
        return w.contiguous().reshape(P3 * 4)
    raise ValueError(f"Unsupported conv1d_weight shape {tuple(w_conv.shape)} for P3={P3}, N={N}")
def _sc_u16(sc: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    return sc.contiguous().view(torch.uint8).reshape(rows, k // 64, 2).view(torch.uint16).reshape(rows, k // 64)
def _get_workspace(dev: torch.device, dev_idx: int, N: int, H: int) -> Dict[str, torch.Tensor]:
    key = (dev_idx, N, H)
    ws_d = _WS_CACHE.get(key)
    if ws_d is None:
        B_cap, M_cap, loc_cap = _DYN_B_CAP, _DYN_M_CAP, _DYN_LOC_CAP
        _e = lambda sh, dt: torch.empty(sh, dtype=dt, device=dev)
        ws_d = {
            "x_bf16_dum": _e((loc_cap * H,), torch.uint16), "x_loc_dum": _e((loc_cap * H,), torch.uint8), "sc_loc_dum": _e((loc_cap * (H // 32),), torch.uint8),
            "ws_x": _e((M_cap, H), torch.float8_e4m3fn), "ws_sc": _e((M_cap, SF_H_PAIRS), torch.uint16),
            "ws_qkv": _e((M_cap, QKV_N), torch.bfloat16), "ws_fa": _e((M_cap, R_DIM), torch.bfloat16), "ws_ga": _e((M_cap, R_DIM), torch.bfloat16),
            "ws_beta": _e((M_cap, N_BETA_PAD), torch.bfloat16), "ws_decay": _e((M_cap, P_DIM), torch.bfloat16), "ws_gate": _e((M_cap, P_DIM), torch.bfloat16),
            "ws_kq": _e((B_cap, 4, 48, HEAD_DIM), torch.bfloat16), "ws_kq_lo": _e((B_cap, 4, 48, HEAD_DIM), torch.bfloat16),
            "ws_kq_inv": _e((B_cap, N, 16), torch.float32), "ws_am": _e((B_cap, N, 8, 16), torch.float32),
            "ws_uw_3h": _e((B_cap, 4, 16, 384), torch.float32),
            "ws_yg_fp8": _e((M_cap, P_DIM), torch.float8_e4m3fn), "ws_yg_sc": _e((M_cap, N), torch.uint32),
            "zeros_acc": torch.zeros((B_cap,), dtype=torch.int32, device=dev),
        }
        _WS_CACHE[key] = ws_d
    return ws_d
def mega_recurrent_kda(
    hidden_states: torch.Tensor, qkv_projection_weight: torch.Tensor, decay_projection_a_weight: torch.Tensor,
    decay_projection_b_weight: torch.Tensor, beta_projection_weight: torch.Tensor, output_gate_projection_weight: Optional[torch.Tensor],
    output_norm_weight: torch.Tensor, output_projection_weight: torch.Tensor, conv1d_weight: torch.Tensor,
    conv_state: torch.Tensor, recurrent_state: torch.Tensor, conv_state_indices: torch.Tensor, ssm_state_indices: torch.Tensor,
    conv_num_accepted_tokens: Optional[torch.Tensor], num_accepted_tokens: Optional[torch.Tensor],
    A_log: torch.Tensor, dt_bias: torch.Tensor, scale: float, lower_bound: float, rms_norm_eps: float = 1e-5,
    output_gate: Optional[torch.Tensor] = None, replayssm_rawv: Optional[torch.Tensor] = None, replayssm_rawk: Optional[torch.Tensor] = None,
    replayssm_g: Optional[torch.Tensor] = None, replayssm_beta: Optional[torch.Tensor] = None, replayssm_ring_indices: Optional[torch.Tensor] = None,
    replayssm_track_indices: Optional[torch.Tensor] = None, replayssm_steps_to_track: Optional[torch.Tensor] = None,
    pad_slot_id: Optional[int] = None, initial_state_source: Optional[torch.Tensor] = None, initial_state_indices: Optional[torch.Tensor] = None,
    head_start: Optional[int] = None, head_end: Optional[int] = None, output_gate_a_weight: Optional[torch.Tensor] = None,
    output_gate_b_weight: Optional[torch.Tensor] = None, query_start_loc: Optional[torch.Tensor] = None, seq_len: Optional[int] = None,
    qkv_projection_weight_scale: Optional[torch.Tensor] = None, decay_projection_a_weight_scale: Optional[torch.Tensor] = None,
    beta_projection_weight_scale: Optional[torch.Tensor] = None, output_projection_weight_scale: Optional[torch.Tensor] = None,
    output_gate_a_weight_scale: Optional[torch.Tensor] = None, hidden_states_scale: Optional[torch.Tensor] = None,
    mx_quant_scale_alg: int = 0, seq_gather_src: Optional[torch.Tensor] = None, seq_gather_dst: Optional[torch.Tensor] = None,
    seq_pad_mask: Optional[torch.Tensor] = None, seq_out_zero_mask: Optional[torch.Tensor] = None, out: Optional[torch.Tensor] = None,
    tp_peer_sym_ptrs: Optional[torch.Tensor] = None, tp_rank: int = 0, tp_world_size: int = 1, tp_epoch: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pure-TileLang 0.1.16 Single-Kernel MegaKDA-TP matching exact CCE v6.6-RC11 53-param spec."""
    # --- Synchronous Zero-Host-Sync Spec & Safety Validation ---
    if hidden_states.device.type != "npu": raise ValueError(f"hidden_states must be on NPU, got {hidden_states.device}")
    if hidden_states.ndim not in (2, 3):
        raise ValueError(f"hidden_states must be 2D [T, H] or 3D [B, S, H], got shape={tuple(hidden_states.shape)}")
    if not math.isfinite(float(scale)): raise ValueError(f"scale must be finite, got {scale}")
    if not (-5.0 <= float(lower_bound) <= 0.0): raise ValueError(f"lower_bound must be in [-5.0, 0.0], got {lower_bound}")
    if not (math.isfinite(float(rms_norm_eps)) and float(rms_norm_eps) > 0.0):
        raise ValueError(f"rms_norm_eps must be finite and > 0, got {rms_norm_eps}")
    if int(mx_quant_scale_alg) not in (0, 1): raise ValueError(f"mx_quant_scale_alg must be 0 or 1, got {mx_quant_scale_alg}")
    if output_gate is not None or output_gate_projection_weight is not None:
        raise NotImplementedError("Pure-TileLang MegaKDA requires low-rank gate (output_gate_a/b_weight); external output_gate / full-rank W_z not supported")
    if initial_state_source is not None or initial_state_indices is not None:
        if (initial_state_source is None) != (initial_state_indices is None):
            raise ValueError("initial_state_source and initial_state_indices must both be provided or both None")
    has_init_src = (initial_state_source is not None)
    if head_start is not None or head_end is not None:
        raise NotImplementedError("head_start/head_end head-group slicing is not supported in this build")
    if query_start_loc is not None:
        raise NotImplementedError("Variable-length ragged query_start_loc is not supported in this build")
    if any(x is not None for x in (seq_gather_src, seq_gather_dst, seq_pad_mask, seq_out_zero_mask)):
        raise NotImplementedError("Deprecated seq_gather_* ABI slots must be None in standard KDA-TP mode")
    n_replay = sum(x is not None for x in (replayssm_rawv, replayssm_rawk, replayssm_g, replayssm_beta))
    if n_replay not in (0, 4):
        raise ValueError("ReplaySSM buffers (replayssm_rawv/rawk/g/beta) must all be provided or all None")
    has_replay = (n_replay == 4)
    if has_replay and has_init_src:
        raise ValueError("ReplaySSM cannot be combined with Dual-Pool (initial_state_source/initial_state_indices)")
    has_trk_i, has_trk_s = (replayssm_track_indices is not None), (replayssm_steps_to_track is not None)
    if has_trk_i != has_trk_s: raise ValueError("replayssm_track_indices and replayssm_steps_to_track must both be provided or both None")
    if (not has_replay) and (replayssm_ring_indices is not None or has_trk_i):
        raise ValueError("replayssm_ring_indices and replayssm_track_* require ReplaySSM buffers")
    if qkv_projection_weight.dtype != torch.float8_e4m3fn:
        raise NotImplementedError(f"Pure-TileLang MegaKDA requires MXFP8 (float8_e4m3fn) weights, got {qkv_projection_weight.dtype}")
    if any(x is None for x in (output_gate_a_weight, output_gate_b_weight, qkv_projection_weight_scale,
                               decay_projection_a_weight_scale, beta_projection_weight_scale,
                               output_projection_weight_scale, output_gate_a_weight_scale)):
        raise ValueError("MXFP8 low-rank mode requires output_gate_a/b_weight and all 5 weight_scale tensors")
    if conv_state.dtype != torch.bfloat16:
        raise NotImplementedError(f"Pure-TileLang MegaKDA requires BF16 conv_state, got {conv_state.dtype}")
    if has_replay:
        if recurrent_state.dtype not in (torch.bfloat16, torch.float16) or recurrent_state.ndim != 4:
            raise NotImplementedError(f"ReplaySSM requires 4D BF16/FP16 recurrent_state, got {recurrent_state.dtype} ndim={recurrent_state.ndim}")
    else:
        if recurrent_state.ndim not in (4, 5):
            raise ValueError(f"Non-ReplaySSM recurrent_state must be 4D or 5D, got shape={tuple(recurrent_state.shape)}")
        if recurrent_state.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise NotImplementedError(f"Non-ReplaySSM requires FP32/BF16/FP16 recurrent_state, got {recurrent_state.dtype}")
        if has_init_src:
            if initial_state_source.ndim != 4:
                raise ValueError(f"initial_state_source must be 4D, got shape={tuple(initial_state_source.shape)}")
            if initial_state_source.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                raise NotImplementedError(f"initial_state_source requires FP32/BF16/FP16, got {initial_state_source.dtype}")
    dev = hidden_states.device
    dev_idx = int(dev.index if dev.index is not None else torch.npu.current_device())
    default_pad_id = 0 if ((not has_replay) and (not has_init_src) and (recurrent_state.ndim == 4)) else -1
    pad_id = default_pad_id if pad_slot_id is None else int(pad_slot_id)
    ws = int(tp_world_size) if (tp_peer_sym_ptrs is not None and int(tp_world_size) > 1) else 1
    rank = int(tp_rank) if ws > 1 else 0
    if ws not in (1, 8):
        raise NotImplementedError(f"Pure-TileLang MegaKDA supports tp_world_size in {{1, 8}}, got {ws}")
    if ws > 1 and not (0 <= rank < ws): raise ValueError(f"tp_rank={rank} out of range for tp_world_size={ws}")
    if hidden_states.ndim == 3:
        B_local, T_len, H = int(hidden_states.shape[0]), int(hidden_states.shape[1]), int(hidden_states.shape[2])
        if seq_len is not None and int(seq_len) != T_len: raise ValueError(f"3D hidden_states dim1={T_len} != explicit seq_len={seq_len}")
        local_rows = B_local * T_len
        x_2d = hidden_states.reshape(local_rows, H)
        out_shape: Tuple[int, ...] = (B_local, T_len, H)
    else:
        local_rows, H = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        if seq_len is not None:
            T_len = int(seq_len)
            if T_len <= 0 or (local_rows % T_len) != 0:
                raise ValueError(f"2D hidden_states rows={local_rows} not divisible by seq_len={T_len}")
            B_local = local_rows // T_len
        elif local_rows == 0:
            T_len, B_local = 1, 0
        else:
            B_from_idx = int(conv_state_indices.numel())
            if B_from_idx <= 0 or (B_from_idx % ws) != 0:
                raise ValueError(f"Cannot infer seq_len from conv_state_indices.numel()={B_from_idx} with ws={ws}")
            B_local = B_from_idx // ws
            if B_local <= 0 or (local_rows % B_local) != 0:
                raise ValueError(f"2D hidden_states rows={local_rows} not divisible by B_local={B_local}")
            T_len = local_rows // B_local
            if not (1 <= T_len <= 16): raise ValueError(f"Inferred seq_len={T_len} out of [1, 16]; pass explicit seq_len")
        x_2d = hidden_states
        out_shape = (local_rows, H)
    if H != H_DIM:
        raise NotImplementedError(f"Pure-TileLang MegaKDA requires H={H_DIM}, got H={H}")
    B = B_local * ws
    if B == 0 or local_rows == 0:
        if out is not None:
            if out.dtype != torch.bfloat16 or int(out.numel()) != 0:
                raise ValueError(f"Empty batch out buffer must be empty bfloat16, got shape={tuple(out.shape)} dtype={out.dtype}")
            return out
        return torch.empty(out_shape, dtype=torch.bfloat16, device=dev)
    rec_is_5d = (recurrent_state.ndim == 5)
    N = int(recurrent_state.shape[2] if rec_is_5d else recurrent_state.shape[1])
    if N != N_HEADS:
        raise NotImplementedError(f"Pure-TileLang MegaKDA requires N={N_HEADS}, got N={N}")
    conv_l = int(conv_state.shape[1])
    if conv_l < T_len + 2: raise ValueError(f"conv_state length {conv_l} must be >= seq_len + 2 ({T_len + 2})")
    if has_replay:
        ring_l = int(replayssm_rawv.shape[2])
        if ring_l < T_len or ring_l > 64 or (ring_l % 8) != 0:
            raise ValueError(f"replayssm cache_len {ring_l} must be a multiple of 8 in [{T_len}, 64]")
    elif rec_is_5d and int(recurrent_state.shape[1]) < T_len:
        raise ValueError(f"5D recurrent_state step dim {recurrent_state.shape[1]} must be >= seq_len ({T_len})")
    if not (1 <= B <= _DYN_B_CAP and (B % ws) == 0 and 1 <= T_len <= 8):
        raise NotImplementedError(f"Unsupported (tp_world_size, B, seq_len)=({ws}, {B}, {T_len}); expected B in [1,{_DYN_B_CAP}] divisible by ws and seq_len in [1,8]")
    if out is not None:
        if out.dtype != torch.bfloat16 or not out.is_contiguous() or int(out.numel()) != local_rows * H:
            raise ValueError(f"out must be contiguous bfloat16 with {local_rows * H} elems, got shape={tuple(out.shape)} dtype={out.dtype}")
    M_alloc = ((B * T_len + 512 + 127) // 128) * 128
    ws_d = _get_workspace(dev, dev_idx, N, H)
    in_is_bf16 = (hidden_states_scale is None) or (x_2d.dtype != torch.float8_e4m3fn)
    if in_is_bf16:
        x_loc_u8, sc_loc_u8 = ws_d["x_loc_dum"][:local_rows * H], ws_d["sc_loc_dum"][:local_rows * (H // 32)]
    else:
        if int(hidden_states_scale.numel()) != local_rows * (H // 32):
            raise ValueError(f"hidden_states_scale numel={hidden_states_scale.numel()} != expected {local_rows * (H // 32)}")
        x_loc_u8 = x_2d.contiguous().view(torch.uint8).reshape(local_rows * H)
        sc_loc_u8 = hidden_states_scale.contiguous().view(torch.uint8).reshape(local_rows * (H // 32))
    weight_nd = int(torch_npu.get_npu_format(qkv_projection_weight)) != 29
    if any((int(torch_npu.get_npu_format(w_m)) != 29) != weight_nd for w_m in (decay_projection_a_weight, beta_projection_weight, output_projection_weight)):
        raise ValueError("Main weight group (qkv / decay_a / beta / output_projection) must share the same ND or FRACTAL_NZ format")
    ga_nd = int(torch_npu.get_npu_format(output_gate_a_weight)) != 29
    fb_nd = int(torch_npu.get_npu_format(decay_projection_b_weight)) != 29
    gb_nd = int(torch_npu.get_npu_format(output_gate_b_weight)) != 29
    wqkv_t = qkv_projection_weight.contiguous() if weight_nd else _nz_view(qkv_projection_weight, (H // 32, QKV_N, 32), torch.uint8)
    wfa_t = decay_projection_a_weight.contiguous() if weight_nd else _nz_view(decay_projection_a_weight, (H // 32, R_DIM, 32), torch.uint8)
    wbeta_t = beta_projection_weight.contiguous() if weight_nd else _nz_view(beta_projection_weight, (H // 32, N_BETA_PAD, 32), torch.uint8)
    wo_t = output_projection_weight.contiguous() if weight_nd else _nz_view(output_projection_weight, (P_DIM // 32, H, 32), torch.uint8)
    wga_t = output_gate_a_weight.contiguous() if ga_nd else _nz_view(output_gate_a_weight, (H // 32, R_DIM, 32), torch.uint8)
    wfb_t = decay_projection_b_weight.contiguous() if fb_nd else _nz_view(decay_projection_b_weight, (R_DIM // 16, P_DIM, 16), torch.bfloat16)
    wgb_t = output_gate_b_weight.contiguous() if gb_nd else _nz_view(output_gate_b_weight, (R_DIM // 16, P_DIM, 16), torch.bfloat16)
    if ws > 1:
        if tp_epoch is None: raise ValueError("tp_epoch is required when tp_world_size > 1")
        peer_ptrs_t, my_pp, my_x, my_sc, bar_buf, tot_b, off_x0, xb, off_sc0, scb, off_p0, pb, off_sig0_u32, max_loc_tok = _resolve_tp_views(tp_peer_sym_ptrs, rank, ws, dev_idx)
        if local_rows > max_loc_tok: raise ValueError(f"local_rows={local_rows} exceeds KdaTpCommContext.max_local_tokens={max_loc_tok}")
        epoch_t = tp_epoch
    else:
        xb, scb, pb = _align512(_DYN_M_CAP * H), _align512(_DYN_M_CAP * (H // 32)), _align512(_DYN_M_CAP * H * 2)
        off_x0, off_sc0, off_p0, off_sig0_u32, tot_b = 512, 512 + 2 * xb, 512 + 2 * xb + 2 * scb, (512 + 2 * xb + 2 * scb + 2 * pb) // 4, _align512(8704 + 2 * xb + 2 * scb + 2 * pb)
        if "s1_pp" not in ws_d:
            ws_d["s1_pp"] = torch.empty((2, pb // 2), dtype=torch.bfloat16, device=dev)
            ws_d["s1_sym"] = torch.empty((4096,), dtype=torch.uint8, device=dev)
            ws_d["s1_ptrs"] = torch.full((8,), ws_d["s1_sym"].data_ptr(), dtype=torch.int64, device=dev)
        my_pp, my_x, my_sc, peer_ptrs_t = ws_d["s1_pp"], ws_d["ws_x"], ws_d["ws_sc"], ws_d["s1_ptrs"]
        st_dev = _SINGLE_DEV_STATE.get(dev_idx)
        if st_dev is None:
            st_dev = (torch.zeros((32, 8), dtype=torch.int64, device=dev).view(torch.uint64), torch.zeros((1,), dtype=torch.int64, device=dev))
            _SINGLE_DEV_STATE[dev_idx] = st_dev
        bar_buf, epoch_t = st_dev
    if int(conv_state.shape[0]) > 0x7FFFFFFF or int(recurrent_state.shape[0]) > 0x7FFFFFFF:
        raise ValueError("State pool size exceeds int32 addressable range")
    if has_replay and int(replayssm_rawv.shape[0]) > 0x7FFFFFFF:
        raise ValueError("State pool size exceeds int32 addressable range")
    if has_init_src and int(initial_state_source.shape[0]) > 0x7FFFFFFF:
        raise ValueError("initial_state_source pool size exceeds int32 addressable range")
    c_slots = _norm_slot_idx(conv_state_indices, B, dev, pad_id)
    ssm_len = B if (has_replay or rec_is_5d) else (B * T_len)
    s_slots = _norm_slot_idx(ssm_state_indices, ssm_len, dev, pad_id)
    c_acc = _norm_idx_i32(conv_num_accepted_tokens, B, dev, 1)
    n_acc = _norm_idx_i32(num_accepted_tokens, B, dev, 0 if has_replay else 1)
    if has_replay:
        r_slots = _norm_slot_idx(replayssm_ring_indices if replayssm_ring_indices is not None else s_slots, B, dev, pad_id)
        if has_trk_i:
            t_slots = _norm_slot_idx(replayssm_track_indices, B, dev, pad_id)
            t_steps = _norm_idx_i32(replayssm_steps_to_track, B, dev, -1)
            commit_kda_replayssm(
                recurrent_state, replayssm_rawv, replayssm_rawk, replayssm_g, replayssm_beta,
                s_slots, n_acc, ring_indices=r_slots, mamba_track_indices=t_slots,
                mamba_steps_to_track=t_steps, null_block_id=pad_id,
            )
            n_acc = ws_d["zeros_acc"][:B]
    w_conv_1d = _norm_conv_w_ch_major(conv1d_weight, 3 * P_DIM, N)
    norm_is_bf16 = (output_norm_weight.dtype == torch.bfloat16)
    w_norm_t = output_norm_weight.reshape(HEAD_DIM).contiguous() if (norm_is_bf16 or output_norm_weight.dtype == torch.float32) else output_norm_weight.reshape(HEAD_DIM).to(torch.float32).contiguous()
    a_log_f = (A_log.to(torch.float32) if A_log.dtype != torch.float32 else A_log).reshape(N).contiguous()
    dt_bias_f = (dt_bias.to(torch.float32) if dt_bias.dtype != torch.float32 else dt_bias).reshape(P_DIM).contiguous()
    out_t = torch.empty(out_shape, dtype=torch.bfloat16, device=dev) if out is None else out
    out_1d = out_t.reshape(local_rows * H)
    x_bf16_t = (x_2d.to(torch.bfloat16) if x_2d.dtype != torch.bfloat16 else x_2d).contiguous().reshape(local_rows * H) if in_is_bf16 else ws_d["x_bf16_dum"][:local_rows * H].view(torch.bfloat16)
    meta_a = (
        epoch_t, float(scale), float(lower_bound), float(rms_norm_eps), pad_id, rank, int(mx_quant_scale_alg),
        int(off_x0), int(xb), int(off_sc0), int(scb), int(off_p0 // 2), int(off_sig0_u32), my_pp, peer_ptrs_t,
    )
    c_dt = "int64" if c_slots.dtype == torch.int64 else "int32"
    s_dt = "int64" if s_slots.dtype == torch.int64 else "int32"
    if not has_replay:
        _dt_s = lambda dt: "float32" if dt == torch.float32 else ("float16" if dt == torch.float16 else "bfloat16")
        rec_dt = _dt_s(recurrent_state.dtype)
        init_src_t = initial_state_source if has_init_src else (recurrent_state.reshape(-1, N, HEAD_DIM, HEAD_DIM) if rec_is_5d else recurrent_state)
        init_dt = _dt_s(init_src_t.dtype)
        i_slots = _norm_slot_idx(initial_state_indices, B, dev, pad_id) if has_init_src else c_slots
        i_dt = "int64" if i_slots.dtype == torch.int64 else "int32"
        nr_head = (
            x_bf16_t, x_loc_u8, sc_loc_u8, wqkv_t, _sc_u16(qkv_projection_weight_scale, QKV_N, H),
            wfa_t, _sc_u16(decay_projection_a_weight_scale, R_DIM, H), wga_t, _sc_u16(output_gate_a_weight_scale, R_DIM, H),
            wbeta_t, _sc_u16(beta_projection_weight_scale, N, H), wfb_t, wgb_t, wo_t, _sc_u16(output_projection_weight_scale, H, P_DIM),
            w_conv_1d, w_norm_t, a_log_f, dt_bias_f, conv_state, recurrent_state, init_src_t,
            c_slots, s_slots, i_slots, c_acc, n_acc, out_1d,
        )
        nr_ws = (
            ws_d["ws_x"], ws_d["ws_sc"], ws_d["ws_qkv"], ws_d["ws_fa"], ws_d["ws_ga"], ws_d["ws_beta"],
            ws_d["ws_decay"], ws_d["ws_gate"], ws_d["ws_yg_fp8"], ws_d["ws_yg_sc"],
        )
        _compile_megakda_m10_nonreplay(ws, weight_nd, in_is_bf16, norm_is_bf16, ga_nd, fb_nd, gb_nd, rec_is_5d, has_init_src, init_dt, rec_dt, c_dt, s_dt, i_dt)(*nr_head, *nr_ws, *meta_a, int(B), int(B_local), int(T_len))
        return out_t
    head_a = (
        x_bf16_t, x_loc_u8, sc_loc_u8, wqkv_t, _sc_u16(qkv_projection_weight_scale, QKV_N, H),
        wfa_t, _sc_u16(decay_projection_a_weight_scale, R_DIM, H), wga_t, _sc_u16(output_gate_a_weight_scale, R_DIM, H),
        wbeta_t, _sc_u16(beta_projection_weight_scale, N, H), wfb_t, wgb_t, wo_t, _sc_u16(output_projection_weight_scale, H, P_DIM),
        w_conv_1d, w_norm_t, a_log_f, dt_bias_f, conv_state, recurrent_state, replayssm_rawv, replayssm_rawk, replayssm_g, replayssm_beta,
        c_slots, s_slots, r_slots, c_acc, n_acc, out_1d,
    )
    st_dt = "float16" if recurrent_state.dtype == torch.float16 else "bfloat16"
    r_dt = "int64" if r_slots.dtype == torch.int64 else "int32"
    kq = ws_d["ws_kq"] if st_dt == "bfloat16" else ws_d["ws_kq"].view(torch.float16)
    kq_lo = ws_d["ws_kq_lo"] if st_dt == "bfloat16" else ws_d["ws_kq_lo"].view(torch.float16)
    kq_inv = ws_d["ws_kq_inv"]
    if ws == 8 and ((T_len == 6 and B in (64, 128, 256)) or (T_len == 8 and B == 128)):
        turbo_ws = (
            ws_d["ws_qkv"][:M_alloc], ws_d["ws_fa"][:M_alloc], ws_d["ws_ga"][:M_alloc], ws_d["ws_beta"][:M_alloc],
            ws_d["ws_decay"][:M_alloc], ws_d["ws_gate"][:M_alloc], kq[:B], kq_lo[:B], kq_inv[:B], ws_d["ws_uw_3h"][:B],
            ws_d["ws_yg_fp8"][:M_alloc], ws_d["ws_yg_sc"][:M_alloc],
        )
        _compile_megakda_m10_turbo(B, conv_l, ring_l, weight_nd, in_is_bf16, norm_is_bf16, ga_nd, fb_nd, gb_nd, T_len=T_len, st_dt=st_dt, c_dt=c_dt, s_dt=s_dt, r_dt=r_dt)(*head_a, *turbo_ws, *meta_a)
        return out_t
    dyn_ws = (
        ws_d["ws_x"], ws_d["ws_sc"], ws_d["ws_qkv"], ws_d["ws_fa"], ws_d["ws_ga"], ws_d["ws_beta"],
        ws_d["ws_decay"], ws_d["ws_gate"], kq, kq_lo, kq_inv, ws_d["ws_uw_3h"], ws_d["ws_am"],
        ws_d["ws_yg_fp8"], ws_d["ws_yg_sc"],
    )
    fixed = (B, T_len) if ws == 8 and (B, T_len) in _SPECIAL else (0, 0)
    _compile_megakda_m10_dynamic(ws, weight_nd, in_is_bf16, norm_is_bf16, ga_nd, fb_nd, gb_nd, *fixed, st_dt=st_dt, c_dt=c_dt, s_dt=s_dt, r_dt=r_dt)(*head_a, *dyn_ws, *meta_a, int(B), int(B_local), int(T_len))
    return out_t
def mega_kda_tp(*args: Any, comm: Optional[KdaTpCommContext] = None, **kwargs: Any) -> torch.Tensor:
    if comm is not None:
        kwargs.setdefault("tp_peer_sym_ptrs", comm.peer_sym_ptrs)
        kwargs.setdefault("tp_rank", comm.rank)
        kwargs.setdefault("tp_world_size", comm.world_size)
        kwargs.setdefault("tp_epoch", comm.epoch)
    return mega_recurrent_kda(*args, **kwargs)
def commit_kda_replayssm(
    checkpoint_state: torch.Tensor, replayssm_rawv: torch.Tensor, replayssm_rawk: torch.Tensor,
    replayssm_g: torch.Tensor, replayssm_beta: torch.Tensor, ssm_state_indices: torch.Tensor, accept_lens: torch.Tensor,
    ring_indices: Optional[torch.Tensor] = None, mamba_track_indices: Optional[torch.Tensor] = None,
    mamba_steps_to_track: Optional[torch.Tensor] = None, null_block_id: int = -1,
) -> None:
    if checkpoint_state.device.type != "npu": raise ValueError(f"checkpoint_state must be on NPU, got {checkpoint_state.device}")
    if checkpoint_state.ndim not in (4, 5): raise ValueError(f"checkpoint_state must be 4D or 5D, got shape={tuple(checkpoint_state.shape)}")
    if checkpoint_state.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise NotImplementedError(f"commit_kda_replayssm supports bfloat16/float16/float32 checkpoint_state, got {checkpoint_state.dtype}")
    has_ti, has_ts = (mamba_track_indices is not None), (mamba_steps_to_track is not None)
    if has_ti != has_ts: raise ValueError("mamba_track_indices and mamba_steps_to_track must both be provided or both None")
    dev = checkpoint_state.device
    st5 = checkpoint_state.unsqueeze(0) if checkpoint_state.ndim == 4 else checkpoint_state
    rv5 = replayssm_rawv.unsqueeze(0) if replayssm_rawv.ndim == 4 else replayssm_rawv
    rk5 = replayssm_rawk.unsqueeze(0) if replayssm_rawk.ndim == 4 else replayssm_rawk
    rg5 = replayssm_g.unsqueeze(0) if replayssm_g.ndim == 4 else replayssm_g
    rb4 = replayssm_beta.unsqueeze(0) if replayssm_beta.ndim == 3 else replayssm_beta
    nl, N, L, B = int(st5.shape[0]), int(st5.shape[2]), int(rv5.shape[3]), int(ssm_state_indices.numel())
    if B == 0 or nl == 0:
        return
    if L <= 0 or L > 64 or (L % 8) != 0: raise ValueError(f"replayssm cache_len L={L} must be a multiple of 8 in (0, 64]")
    st_dt = {torch.float16: "float16", torch.bfloat16: "bfloat16", torch.float32: "float32"}[st5.dtype]
    s_slots = _norm_slot_idx(ssm_state_indices, B, dev, int(null_block_id))
    r_slots = _norm_slot_idx(ring_indices if ring_indices is not None else s_slots, B, dev, int(null_block_id))
    acc_t = _norm_idx_i32(accept_lens, B, dev, 0)
    tr_t = _norm_slot_idx(mamba_track_indices, B, dev, int(null_block_id)) if has_ti else s_slots
    st_t = _norm_idx_i32(mamba_steps_to_track, B, dev, -1) if has_ts else acc_t
    s_dt = "int64" if s_slots.dtype == torch.int64 else "int32"
    r_dt = "int64" if r_slots.dtype == torch.int64 else "int32"
    t_dt = "int64" if tr_t.dtype == torch.int64 else "int32"
    _compile_commit_replayssm(N, L, st_dt, has_ti, s_dt=s_dt, r_dt=r_dt, t_dt=t_dt)(st5, rk5, rv5, rg5, rb4, s_slots, r_slots, acc_t, tr_t, st_t, int(null_block_id))
def preload_megakda_kernels(
    comm: Optional[KdaTpCommContext] = None,
    shapes: Tuple[Tuple[int, int], ...] = ((128, 6), (128, 8), (256, 6), (64, 6), (128, 1), (64, 1), (16, 6)),
    pool: int = 512, conv_l: int = 8, ring_l: int = 8,
    weight_nds: Tuple[bool, ...] = (True, False), in_bf16s: Tuple[bool, ...] = (False, True), *, recurrent_state_dtype: torch.dtype = torch.bfloat16,
) -> None:
    if recurrent_state_dtype not in (torch.bfloat16, torch.float16): raise ValueError("Expected a BF16 or FP16 recurrent state")
    st_dt = "float16" if recurrent_state_dtype == torch.float16 else "bfloat16"
    ws = comm.world_size if comm is not None else 1
    for w_nd in weight_nds:
        for bf in in_bf16s:
            _compile_megakda_m10_dynamic(ws, w_nd, bf, True, w_nd, w_nd, w_nd, 0, 0, st_dt=st_dt)
            if ws == 8:
                for B, S in _SPECIAL: _compile_megakda_m10_dynamic(ws, w_nd, bf, True, w_nd, w_nd, w_nd, B, S, st_dt=st_dt)
            for B, S in shapes:
                if ws == 8 and ((S == 6 and B in (64, 128, 256)) or (S == 8 and B == 128)):
                    _compile_megakda_m10_turbo(B, max(conv_l, S + 2), max(ring_l, ((S + 7) // 8) * 8), w_nd, bf, True, w_nd, w_nd, w_nd, T_len=S, st_dt=st_dt)
def get_workspace_bytes(B: int, S: int, N: int, has_ext_gate: bool = False, gate_rank: int = 0, is_mxfp8: bool = False, H: int = 7168) -> int:
    P = N * 128
    M = B * S + 512
    return M * (H + H // 32 + 16 * P + 512)
def get_cached_workspace_bytes() -> int:
    return sum(t.numel() * t.element_size() for d in _WS_CACHE.values() for t in d.values())
def clear_workspace_cache() -> None:
    _WS_CACHE.clear()
__all__ = [
    "mega_recurrent_kda", "mega_kda_tp", "KdaTpCommContext", "create_kda_tp_comm",
    "kda_tp_get_effective_cores", "kda_tp_query_dispatch_signature", "preload_megakda_kernels",
    "commit_kda_replayssm", "get_workspace_bytes", "get_cached_workspace_bytes", "clear_workspace_cache",
]
