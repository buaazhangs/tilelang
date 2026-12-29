# 昇腾 A5（Ascend 950 / 灵衢 UnifiedBus）通信栈分层架构全景

本文聚焦 **Ascend 950（A5 / `dav-3510` / `arch35`）** 灵衢（UnifiedBus）超节点通信栈，**自下而上（L0 → L1 → L2 → L3）** 梳理各层仓库定位、交付形态、UBMEM/URMA 双语义行为与依赖关系及适用场景。

---

## 一、全栈极简分层架构图

```text
  ▲  ─────────────────────────── 用户态 / Device 态 ───────────────────────────────
  │  L3 算子与集合库   │  cann/hccl (HCCL + MC² Server: libhccl.so / libhccl_fwk.so)
  │  (算法级·泛化优先) │     ├── 集合算法 (Ring/Mesh/SoleMesh/HD/NHR) + MC² Server(AI CPU/CCU)
  │                    │     ├── 运行时控制面 ──────────→ 调 L1 libhcomm.so / libhccl_fwk.so
  │                    │     └── 编译期 AIV/CCU 内核 ───→ 展开 L2 cann/asc-comm 头文件
  │                    │  cann/shmem (ACLSHMEM / OpenSHMEM: libshmem.so)
  │                    │     ├── PGAS 全局对称堆 · 单边 Put/Get/Atomic/Barrier
  │                    │     ├── 运行时建链/SymWin ─────→ 调 L1 libhcomm.so / libhccl_fwk.so
  │                    │     └── 编译期搬运原语 ────────→ 展开 L2 UBMEM(MTE) / URMA(UDMA)
  │  ──────────────────┼───────────────────────────────────────────────────────────
  │  L2 数据面         │  cann/asc-comm (Header-Only AscendC 模板头文件，编译期展开，无独立 .so)
  │  (Device 热路径)   │     ├── UBMEM 内存语义 ────────→ AIV MTE (DataCopy/Load-Store) + TeamBarrier
  │                    │     ├── URMA L0 队列直写 ──────→ urma_jetty 手拼 64B SQE + 敲 Doorbell
  │                    │     ├── URMA L1 统一 P2P ──────→ AscendC::Hcomm<UBC_CTP> (WriteNbi/Drain)
  │                    │     ├── URMA L1-CCU 独立核 ────→ AscendC::ccu::* (Write/LocalReduce/CKE)
  │                    │     └── L2 MC² Client 代理 ────→ AscendC::Hccl<AICPU|CCU> → 呼叫 L3 MC² Server
  │                    │         (注: 全部消费 L1 下发的 ChannelHandle / 映射 VA 表 / EngineCtx)
  │  ──────────────────┼───────────────────────────────────────────────────────────
  │  L1 控制面库       │  cann/hcomm (libhcomm.so / libhccl_fwk.so, Host 冷路径)
  │  (通信域/拓扑/建链)│  管理通信域(HcclComm) · HcclRankGraph · SharedJetty · EngineCtx
  │                    │     ├── URMA 建链 / Jetty ─────→ 调 liburma.so (UMDK)
  │                    │     ├── UBMEM 内存映射 ────────→ 调 libobmm.so + libruntime.so
  │                    │     └── NPU / CCU / HBM / TS ──→ 调 libruntime.so / libascend_hal.so (HAL)
  │  ──────────────────┼──────────────────────────────┬────────────────────────────
  │  L0 用户态库       │  UMDK: liburma.so            │  libobmm.so + libruntime / HAL
  │  (薄封装·内核旁路) │  • 控制面: ioctl 调内核驱动  │  • OBMM: 跨卡内存 Export / Import
  │                    │  • 数据面: mmap 旁路直写队列 │  • HAL/Runtime: 映射 VA、管 CCU/HBM/TS
  │  ══════════════════╧══════ 系统调用 / ioctl / mmap ════════════════════════════
  │  ─────────────────────────── 内核态 (Kernel Space) ────────────────────────────
  │  L0 内核驱动       │  uburma / UDMA 内核驱动      │  UMMU / OBMM 内核驱动 · Ascend HDK
  │  (特权硬件驱动)    │  分配物理 Jetty(JFS/JFR/JFC) │  写硬件 UMMU 地址翻译表 · 管 NPU/TS/CCU
  │                    │  建立 UB_CTP / UB_RTP 连接   │  权限校验与安全回收 (Unmap/Tear-down)
  │  ══════════════════════════ 硬件寄存器 / MMIO / 页表 ══════════════════════════
  │  物理硬件与 UB 栈  │  统一事务层 (Read/Write/Atomic) → 传输层 (UB_CTP/RTP, UBMEM 旁路)
自下而上逐层封装        │  → 网络层 (EID/路由) → 链路层 (流控/校验) → 物理层 (灵衢 Clos/FullMesh)
```

---

## 二、自下而上逐层拆解

### L0：内核驱动与用户态系统库（硬件能力暴露层）

#### 1. L0 内核驱动（Kernel Space）
* **仓库 / 交付形态与依赖（含双语义差异）**
  * **URMA 语义**：`uburma` / `UDMA` 内核驱动（随 openEuler / 灵衢驱动包交付，内核模块 `.ko`）。无上层依赖，直接管理硬件 UB 控制器与 UDMA 引擎。
  * **UBMEM 语义**：`UMMU` / `OBMM` 内核驱动 + `Ascend HDK` 驱动（内核模块 `.ko`）。直接管理硬件 UMMU 地址翻译单元、HBM 内存页表、TS（STARS）任务调度器与 CCU 硬件资源。
* **核心职责**
  * 承担所有特权级硬件操作：分配物理 Jetty（JFS/JFR/JFC）队列、配置 `UB_CTP` / `UB_RTP` 传输连接、写入硬件 UMMU 跨卡地址翻译表与访问权限、将硬件队列/Doorbell 通过 `mmap` 映射给用户态或 NPU Device 侧。
* **适用场景**
  * 操作系统底层硬件托管与隔离，不直接面向业务或算子开发者编程。

#### 2. L0 用户态库（User Space 薄封装）
* **仓库 / 交付形态与依赖（含双语义差异）**
  * **URMA 语义**：**UMDK**（UnifiedBus Memory Development Kit），交付 **`liburma.so`** + 头文件。控制面通过 `ioctl` 依赖 `uburma/UDMA` 内核驱动；数据面通过 `mmap` 旁路内核直接读写队列与 Doorbell。
  * **UBMEM 语义**：**OBMM**（交付 **`libobmm.so`**）+ **ACL Runtime / HAL**（交付 **`libruntime.so` / `libascendcl.so` / `libascend_hal.so`**）。通过系统调用依赖 `UMMU/OBMM` 与 `Ascend HDK` 内核驱动，完成跨卡内存 `Export/Import` 与本端虚拟地址空间映射；此外 `libruntime`/`HAL` 亦负责 NPU 侧 CCU 实例、CKE 事件、Stream/Event 与 HBM 管理。
* **核心职责**
  * 把内核驱动的底层能力以稳定 C API 暴露给用户态，是 L1 控制面（`hcomm`）调用硬件的唯一安全入口。
* **适用场景**
  * 供 L1 通信基础库（`hcomm`）调用；在通用 CPU 分布式缓存/RPC 场景下也可直接调 `liburma.so`，但在 NPU 算子场景通常不直接裸调（因涉及 NPU 私有 HAL 与 Device 侧地址映射）。

---

### L1：控制面通信基础库（`cann/hcomm`）

* **仓库名称、交付形态与依赖（含双语义差异）**
  * **仓库与交付**：`cann/hcomm`，交付动态库 **`libhcomm.so`**（在 CANN 9.x 中其控制面 API 也随 **`libhccl_fwk.so`** 统一导出，配套头文件 `hccl/hccl_res.h`、`hccl/hccl_rank_graph.h`、`adv_api/hcomm/hcomm_host.h`）。
  * **URMA 语义行为与依赖**：运行时依赖 L0 **`liburma.so`** + **`libruntime`/`HAL`**。为每个 Peer 或共享池调用 `HcclChannelAcquire(COMM_PROTOCOL_UBC_CTP / UB_RTP)` 创建物理 Jetty 通道、注册内存段（`HcclCommMemReg` / `HcclCommSymWinRegister`）、生成并下发 `ChannelHandle`（或通过 `MakeMultiChannelHandle` 将多 Peer 聚合到单条物理 **SharedJetty**）；返回的远端地址为**对端原始 VA**（只能经 URMA Channel 访问）。
  * **UBMEM 语义行为与依赖**：运行时依赖 L0 **`libobmm.so`** + **`libruntime`/`HAL`**。通过 `HcclChannelAcquire(COMM_PROTOCOL_UB_MEM)` 触发内存导出（Export）、跨卡带外握手、本端导入（Import）并配置硬件 UMMU 页表；通过 `HcclChannelGetHcclBuffer` / `HcclChannelGetRemoteMems` 返回**本端可直接解引用的映射 VA**，无需建立硬件通信队列。
* **核心职责**
  * 承担所有 **Host 侧冷路径** 管理：通信域（`HcclComm`）生命周期、多网层拓扑发现（`HcclRankGraph`，识别 Clos / FullMesh 与可达协议）、通道建链与断链、对称/自定义内存注册、共享 Jetty 资源收敛、以及 `EngineCtx` 设备上下文打包缓存与回收。
* **适用场景**
  * 几乎所有上层通信库（HCCL、SHMEM）和通算融合算子（`ops-transformer` 的 `Mc2Context`、`CommChannelBuilder`、`ElasticBuffer`、`MoonEP`）的**统一控制面底座**，只在初始化/首次调用时执行一次，热路径零开销。

---

### L2：Device 侧数据面编程库（`cann/asc-comm`）

* **仓库名称、交付形态与依赖（含双语义差异）**
  * **仓库与交付**：`cann/asc-comm`，核心交付形态为 **Header-Only AscendC C++ 模板头文件库**（`adv_api/hcomm/hcomm.h`、`ccu/hcomm/ccu_primitives.hpp`、`ccu_host_launch.h`、`adv_api/hccl/hccl.h`），**编译期直接内联进 AI Core / CCU Kernel 二进制，无独立 `.so` 运行时依赖**。
  * **强依赖关系**：数据面消费 L1 **`cann/hcomm`** 建链生成的 `ChannelHandle`、`EngineCtx`、映射地址表与 CCU 实例句柄。
  * **URMA 语义行为**：按抽象粒度分为三档——
    * **L0 队列直写（`urma_jetty`）**：直接构造 64B SQE 写入 SQ 并敲 Doorbell（如 `MoonEP` 风格）；
    * **L1 统一语义 P2P（`AscendC::Hcomm<COMM_PROTOCOL_UBC_CTP>`）**：提供 `WriteNbi` / `ReadNbi` / `WriteStrongNbiWithCqe` / `BatchCommit` / `Drain` / `WriteWithNotifyNbi`，封装 WQE 批提交与弱序/合并 CQE 优化；
    * **L1-CCU 独立核直编（`AscendC::ccu::*`）**：通过 `__ccu_host__` + `<<<sched, instance, ccuStream>>>` 直接编写 CCU 核通信程序（`ccu::Write` / `LocalCopy` / `LocalReduce` / `EventRecord` / `NotifyWait`），仅走 `UB_CTP`，通过 XN/CKE 寄存器与 AI Core 零 Host 握手。
  * **UBMEM 语义行为**：数据面不经过协议队列，AIV 拿到 L1 映射好的对端 VA 表后，直接以 **AscendC MTE 指令（`DataCopy` / `DataCopyPad` / Load-Store）** 完成 `本端 UB ↔ 对端 GM` 读写，并配合 `TeamBarrier`（基于 UBMEM 标志位）完成卡间/核间同步。
* **核心职责**
  * 负责 **Device 侧热路径** 的高效数据搬运、队列提交与完成回收、片上/跨卡低时延同步（Event / Notify / Barrier）以及硬件级通算解耦卸载（AIV 直驱 / CCU 独立核）。
* **适用场景**
  * 面向极致性能的**自定义通算融合算子开发**（如 `ops-transformer` 中的 `Apace::AivComm`、`MoE EP Dispatch/Combine`、`Engram Fetch`、`QuantAllReduce` MTE One-Shot、`ccu_alltoall` 等），牺牲部分通用性换取零额外 GM 搬运与 Tile 级通算掩盖。

---

### L3：算子与集合库（算法级 + 泛化优先的独立通信库）

L3 面向 AI 框架（PyTorch `torch_npu` / MindSpore / GE）和通用分布式业务，提供**开箱即用、内置充分优化算法、强泛化能力**的独立通信接口。

#### 1. `cann/hccl`（HCCL — 华为高性能集合通信库）
* **仓库名称、交付形态与依赖（含双语义差异）**
  * **仓库与交付**：`cann/hccl`，交付 **`libhccl.so`** + **`libhccl_fwk.so`**（含 Host C API、集合算法调度及 AI CPU / CCU 侧执行体）。
  * **依赖关系**：**运行时依赖 L1 `cann/hcomm`** 完成通信域、拓扑查询与建链；**编译期依赖 L2 `cann/asc-comm`** 构建其 AIV 展开与 CCU 调度内核。
  * **双语义行为**：对上层完全屏蔽底层差异，内部根据 `HcclRankGraph` 拓扑、消息大小及环境变量（`HCCL_OP_EXPANSION_MODE=AIV | AI_CPU | CCU_SCHED`）自动选择最优路径——超节点内小包/低时延优先走 **UBMEM（AIV MTE）**，中大包或 CCU 卸载走 **URMA（UDMA / CCU `UB_CTP`）**。
* **核心职责**
  * 提供标准全员集合通信（`AllReduce`、`AllGather`、`ReduceScatter`、`AlltoAll`、`AlltoAllV`、`Broadcast`）与 P2P 原语；内置 Ring、Mesh、SoleMesh、HD、NHR 等多种集合算法与自动选路、容错快恢能力。
* **关于 MC² Server 的归属澄清**
  * **是的，MC² Server 的调用与执行主体属于 `cann/hccl` 库！**
  * 具体边界为：**Host 侧启动与资源管理接口**（如 `HcclAllocComResourceByTiling`、`CcuKernelLaunch`、`Mc2AcquireCcResCtx`、`Mc2CcKernelLaunch`）以及运行在 AI CPU / CCU 上的**固化内置集合通信 Server**（如 `CcuSchedAllGatherSoleMesh`）均交付在 **HCCL** 中；
  * 而 AI Core 计算 Kernel 内用来提交/等待任务的 **MC² Client 接口**（`AscendC::Hccl<HCCL_SERVER_TYPE_AICPU | HCCL_SERVER_TYPE_CCU>` 的 `AllGather/Commit/Wait`，头文件 `adv_api/hccl/hccl.h`）则属于 **L2 `cann/asc-comm` 的代理层头文件**，负责通过 GM 消息区（AI CPU）或 XN/CKE 寄存器（CCU）呼叫 HCCL 的 MC² Server。
* **适用场景**
  * 通用大模型分布式训练（TP / DP / PP / EP / CP）、标准推理集合通信，以及低门槛 Tile 级通算融合（通过 MC² Client-Server 代理调用，如 `all_gather_matmul_v2`、`matmul_reduce_scatter_v2`）。

#### 2. `cann/shmem`（ACLSHMEM — 昇腾对称共享内存通信库）
* **仓库名称、交付形态与依赖（含双语义差异）**
  * **仓库与交付**：`cann/shmem`，基于 OpenSHMEM 标准，交付 **`libshmem.so`** + Host/Device 头文件 + Python 绑定。
  * **依赖关系**：**运行时复用 L1 `cann/hcomm`** 完成通信域建链与对称内存窗口注册（`HcclCommSymWinRegister`）；**编译期复用 L2 `cann/asc-comm`** 及底层硬件搬运原语。
  * **双语义行为**：向用户暴露统一的全局对称堆（PGAS）与单边原语（`put` / `get` / `put_nbi` / `amo` 原子操作 / `barrier` / `quiet`），底层按可达域与数据特征自动路由到 **UBMEM（AIV MTE / SIMT 直访）** 或 **URMA（UDMA 异步单边读写）**。
* **核心职责**
  * 封装跨卡对称堆分配（`aclshmem_malloc`）、通信团队管理（Team）与标准化单边 RMA/原子/同步语义，无需全员阻塞即可由单侧发起远端显存读写。
* **适用场景**
  * 需要标准 OpenSHMEM / PGAS 编程模型的跨卡单边通信场景（如稀疏路由、异步激活/参数单边访问、KV Cache 共享与通用自定义单边融合算子）。
