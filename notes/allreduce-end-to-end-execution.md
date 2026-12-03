# NCCL AllReduce 端到端执行过程详解（v2.32.6-1）

本文基于 NCCL（`v2.32.6-1`，见 [makefiles/version.mk](../makefiles/version.mk)）源码，系统梳理一次 `ncclAllReduce` 调用从 Host API 进入、任务规划与调优、流同步与 Kernel 发射、GPU 设备端多算法与原语执行、跨节点 Proxy/NIC 流水线协同直至异步资源回收的完整执行过程、内部机制与关键动作。

---

## 全景执行架构图

![NCCL AllReduce End-to-End Execution Pipeline](./allreduce-end-to-end-execution.svg)

---

## 阶段 1：API 入口、参数校验与任务入队（Host Control Plane）

1. **API 封装与元数据构造**（[src/collectives.cc](../src/collectives.cc#L195-L211)）
   - 用户调用 `ncclAllReduce(sendbuff, recvbuff, count, datatype, op, comm, stream)`（或带 `ncclCollConfig_t` 的 `ncclAllReduceConfig`），内部统一转发至 `ncclAllReduceConfigImpl()`。
   - 构造 `struct ncclInfo`，将集合通信类型设为 `ncclFuncAllReduce`，并设定 AllReduce 步长常数：`ALLREDUCE_CHUNKSTEPS`（`NCCL_STEPS / 2 = 4`）与 `ALLREDUCE_SLICESTEPS`（`NCCL_STEPS / 4 = 2`），其中 `NCCL_STEPS = 8`（见 [src/include/coll_sizes.h](../src/include/coll_sizes.h#L16-L17) 与 [src/include/device.h](../src/include/device.h#L26)）。

2. **隐式 Group 语义与合法性校验**（[src/enqueue/enqueue.cc](../src/enqueue/enqueue.cc#L3570-L3623)）
   - `ncclEnqueueCheck()` 先通过 `CommCheck()` 和 `revokedFlag` 验证通信域合法性，随后调用 `ncclGroupStartInternal()` 递增线程局部 `ncclGroupDepth`。即使调用方未显式包裹 `ncclGroupStart()`/`ncclGroupEnd()`，单次 `ncclAllReduce` 也会以隐式 Group 的形式统一走入组调度流水线。
   - 依次执行 `ncclCommEnsureReady()`（等待异步初始化就绪）、`ArgsCheck()`（检查参数与指针边界）以及 `taskAppend()`，并自增 `comm->opCount++`。

3. **执行路径路由与任务入队**（[src/enqueue/enqueue.cc](../src/enqueue/enqueue.cc#L3417-L3568)、[src/enqueue/enqueue.cc](../src/enqueue/enqueue.cc#L2832-L2929)）
   - `taskAppend()` 按通信域规模与策略进行分流：
     - `count == 0` 直接忽略返回；
     - `comm->nRanks == 1` 调用 `ncclLaunchOneRank()` 走单卡快速路径；
     - 若 `NCCL_CTA_POLICY_ZERO` 且满足 Copy Engine 条件（`ceAvailable || hierCeAvailable`），走 `ceCollTaskAppend()`；
     - **默认 GPU Kernel 路径**进入 `collTaskAppend()`：
       - 调用 `hostToDevRedOp()` 将规约操作序列化为 `ncclDevRedOpFull`（防止用户后续提前销毁自定义 `PreMulSum` 算子）；
       - 解析并合并 `env > per-call > comm` 层级的资源配置（`minCTAs`、`maxCTAs`、`nvlsCTAs`、`cgaClusterSize`、`algMask`、`CTAPolicy`）；
       - 计算通信流量 `trafficBytes = count * elementSize * ncclFuncTrafficPerByte(ncclFuncAllReduce, nRanks)`，其中 AllReduce 的流量倍数为 `2`（见 [src/channel.cc](../src/channel.cc#L17-L28)）；
       - 分配 `ncclTaskColl` 并插入 `comm->planner.collSorter`（按 `trafficBytes` 排序）。

4. **触发 Group 提交**（[src/group.cc](../src/group.cc#L1044-L1120)）
   - `ncclEnqueueCheck()` 尾部调用 `ncclGroupEndInternal()`；当 `ncclGroupDepth` 递减至 `0` 时调用 `groupLaunch()`。
   - 默认模式（`NCCL_ENQUEUE_REARCH_ENABLE=0`）执行 `groupLaunchLegacy()`；若启用 `NCCL_ENQUEUE_REARCH_ENABLE=1` 则进入 `groupLaunchEnqueueRearch()`。

---

## 阶段 2：任务预处理、代价模型调优、按需建链与规划（Prepare & Plan）

在 `groupLaunchLegacy()`（[src/group.cc](../src/group.cc#L761-L887)）中，Host 按 Clique（共享 `intraComm0` 的同进程通信域链表）推进准备与规划：

1. **任务归类、聚合与代价模型调优** — `ncclPrepareTasks()`（[src/enqueue/enqueue.cc](../src/enqueue/enqueue.cc#L432-L656)）
   - 若通信域支持对称内存且非跨 Clique（`comm->symmetricSupport && !comm->p2pCrossClique`），优先调用 `ncclMakeSymmetricTaskList()`（[src/scheduler/symmetric_sched.cc](../src/scheduler/symmetric_sched.cc#L94-L145)）将可走 Symmetric Kernel 的任务分流至 `collSymTaskQueue`。
   - 其余常规任务按 `(func, devRedOp, datatype)` 分桶，并将未设置 `aggIsolate` 且字节数在 **4 倍以内**（`aggEnd->trafficBytes < 4 * aggBeg->trafficBytes`）的任务聚合同批估算。
   - 调用 `ncclGetAlgoInfo()` → `ncclTuningCompute()`（[src/enqueue/enqueue.cc](../src/enqueue/enqueue.cc#L2220-L2292)、[src/tuning/tuning.cc](../src/tuning/tuning.cc#L180-L200)）：基于拓扑延迟/带宽代价模型或外部 Tuner 插件，为本组操作选出最优 **Algorithm**（`RING`、`TREE`、`NVLS`、`NVLS_TREE`、`COLLNET_DIRECT`、`COLLNET_CHAIN`）与 **Protocol**（`LL`、`LL128`、`SIMPLE`），并确定 `nWarps`、`nMaxChannels` 及内核 ID `devFuncId`。
   - 若选中 `NCCL_PROTO_LL`，因协议携带同步标记位开销，将 `trafficBytes` 乘以 4；随后按 `{isCollnet, isNvls}` 分入 `collBins[2][2]`。

2. **运行时按需建链（Lazy Preconnect）** — `ncclCollPreconnect()`（[src/group.cc](../src/group.cc#L226-L280)）
   - 当启用了按需连接（`comm->runtimeConn`）且所选算法尚未初始化通道连接（`comm->initAlgoChannels[algo] == false`）时，通过 `asyncJobLaunch()` 并发拉起 `ncclCollPreconnectFunc()`：调用 `ncclTransportRingConnect()`、`ncclTransportTreeConnect()`、`ncclNvlsBufferSetup()`、`ncclCollNetDirectBufferSetup()` 等。
   - 建链过程中为每个 Channel 上的对端 Connector 分配 `NCCL_STEPS = 8` 个槽位的 FIFO 缓冲区 `buffs[3]`（分别服务 `LL`、`LL128`、`SIMPLE`）、`head`/`tail` 同步指针与 `connFifo`。

3. **用户缓冲区注册（User Buffer Registration）** — `ncclTasksRegAndEnqueue()`（[src/enqueue/enqueue.cc](../src/enqueue/enqueue.cc#L360-L420)、[src/register/coll_reg.cc](../src/register/coll_reg.cc#L149-L240)）
   - 调用 `ncclRegisterCollBuffers()` 尝试 Local 注册或 CUDA Graph 捕获期注册：
     - `NCCL_IPC_REG_BUFFER`：P2P 跨卡直接读写用户缓冲区（如非 in-place 下避免额外中间拷贝）；
     - `NCCL_NVLS_REG_BUFFER`：NVLink Switch 多播内存注册（生成 `ncclDevWorkCollReg`）；
     - `NCCL_NET_REG_BUFFER`：GPUDirect RDMA 网卡直访用户显存注册。
   - 在作用域内存栈 `comm->memScoped` 上构建设备端工作项 `ncclDevWorkColl`（或 `ncclDevWorkCollReg`）。

4. **Channel 切分、Chunking 与 Plan 打包** — `ncclLaunchPrepare()` → `scheduleCollTasksToPlan()` → `finishPlan()`（[src/enqueue/enqueue.cc](../src/enqueue/enqueue.cc#L658-L935)、[src/enqueue/enqueue.cc](../src/enqueue/enqueue.cc#L245-L339)）
   - **`ncclComputeCollChannelLayout()`**：按总流量和单通道预算将 `count` 分配到连续的 `[channelLo .. channelHi]`（边界与中间通道数量记为 `countLo`、`countMid`、`countHi`）。
   - **`calcCollChunking()`**（[src/enqueue/enqueue.cc](../src/enqueue/enqueue.cc#L2294-L2560)）：依据协议 `stepSize`、`chunkSteps`、`sliceSteps` 与具体算法计算对齐 `grainSize` 后的 `chunkSize`、循环轮次 `nLoops` 及总步数 `nsteps`，构造每个 Channel 的 `ncclProxyOp`，并调用 `ncclAddProxyOpIfNeeded()` 过滤出确需 Proxy 线程推进的传输（如跨节点网络边）。
   - **`ncclAddWorkBatchToPlan()` & `finishPlan()`**：将每个 Channel 上连续可融合的任务封装为 `ncclDevWorkBatch`，并根据大小预算确定 `workStorageType`：
     - `ncclDevWorkStorageTypeArgs`：内联放入 Kernel 启动参数 `ncclDevKernelArgs`；
     - `ncclDevWorkStorageTypeFifo`：放入主机映射环形缓冲 `workFifoBuf`；
     - `ncclDevWorkStorageTypePersistent`：CUDA Graph 模式下持久化分配设备缓冲。
   - 归并各通道的 `proxyOpQueue` 到 `plan->proxyOpQueue`。

---

## 阶段 3：流同步、Work 上传、Kernel 发射与 Proxy 唤醒（Launch）

由 `doLaunches()`（[src/group.cc](../src/group.cc#L427-L503)）在 Clique 内协调推进：

1. **流间依赖构建**（[src/enqueue/enqueue.cc](../src/enqueue/enqueue.cc#L1832-L1918)）
   - 在 `ncclLaunchPrepare()` 后半段选定首个用户流 `launchStream = planner->streams->stream`，通过 `cudaEventRecord` / `cudaStreamWaitEvent` 使 `launchStream` 等待同一 Group 内所有其他用户流、内部 `sharedRes->deviceStream` 以及上下文发射序流 `context->launchOrder`。
   - 若处于 CUDA Graph 捕获模式或存在阻塞发射要求，向 `hostStream` 插入 `cudaLaunchHostFunc(hostStream, hostStreamPlanCallback, plan)` 并使 `launchStream` 等待之。

2. **上传 Work 描述符** — `ncclLaunchKernelBefore_NoUncapturedCuda()` → `uploadWork()`（[src/enqueue/enqueue.cc](../src/enqueue/enqueue.cc#L1400-L1527)、[src/enqueue/enqueue.cc](../src/enqueue/enqueue.cc#L1930-L1940)）
   - 根据 `workStorageType` 将 `ncclDevWorkColl` 写入参数区、Host-mapped `workFifoBuf`（空间不足时调用 `waitWorkFifoAvailable()` 等待 GPU 释放），或异步拷贝至 `workBufPersistent`，并把每个 `ncclDevWorkBatch` 的 `offsetBase` 重定位为绝对偏移。

3. **启动 CUDA Kernel** — `ncclLaunchKernel()`（[src/enqueue/enqueue.cc](../src/enqueue/enqueue.cc#L1947-L2073)）
   - 配置 `grid = {nChannels, 1, 1}`（**一个 CTA / Thread Block 严格对应一个 Channel**）、`block = {threadPerBlock, 1, 1}`。
   - 调用 `cuLaunchKernelEx` 注入发射属性：SM90+ 上的 Thread Block Cluster (`CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION`)、`CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN`（默认 `cudaLaunchMemSyncDomainRemote`）、CUDA 12.3+ 的 `CU_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT` 等。

4. **激活 Host Proxy 与流收尾** — `ncclLaunchKernelAfter_NoCuda()` & `ncclLaunchFinish()`（[src/enqueue/enqueue.cc](../src/enqueue/enqueue.cc#L1593-L1612)、[src/enqueue/enqueue.cc](../src/enqueue/enqueue.cc#L2075-L2176)）
   - 非 Graph 模式下直接执行 `hostStreamPlanTask()`：调用 `uploadProxyOps()` 将 `plan->proxyOpQueue` 提交至对应 Peer 的 `ncclProxyOpsPool`，再通过 `ncclProxyStart()`（[src/proxy.cc](../src/proxy.cc#L1018-L1033)）唤醒后台 `ncclProxyProgress` 线程。
   - `ncclLaunchFinish()` 在 `launchStream` 上记录 `finishedEvent`，并让其他参与流及 `sharedRes->deviceStream` 推进至该事件。

---

## 阶段 4：GPU 设备端 Kernel 执行（Device Kernel & Primitives）

1. **CTA 初始化与 Batch 调度** — `ncclKernelMain()`（[src/device/common.h](../src/device/common.h#L420-L502)）
   - **Channel 定位**：利用 `__popcll(args->channelMask & ((1ull << tid) - 1))` 将 `blockIdx.x` 映射为物理 `ncclShmem.channelId`。
   - **共享内存预加载**：Warp 0 将 `ncclKernelComm` 拷入 `ncclShmem.comm`，Warp 1 将 `ncclDevChannel` 拷入 `ncclShmem.channel`，其余 Warp 调用 `loadWorkBatchToShmem()` 把 `ncclDevWorkBatch` 与 `ncclDevWorkColl`（使用 `ld.param.v2.u64` 或 `ld.v2.u64`）加载到 `ncclShmem.workStorage`。
   - **Batch 执行循环**：通过 `RunWorkBatch<ncclFuncAllReduce, T, RedOp, Algo, Proto>::run()` 调用 `RunWorkColl<...>::run()`（[src/device/common.h](../src/device/common.h#L302-L336)），完成后沿 `nextBatchIx` 跳转至下一批直至结束。

2. **AllReduce 核内算法逻辑**（[src/device/all_reduce.h](../src/device/all_reduce.h)）
   - **Ring (`runRing`, `ncclPatternRingTwice`)**（[src/device/all_reduce.h](../src/device/all_reduce.h#L14-L83)）：
     - `ncclCollCbdPart()` 将当前 Channel 负责的数据按 `nranks` 切分为每步 `chunkCount` 个元素，以 `loopCount = nranks * chunkCount` 循环：
     - **Phase 1 — Reduce-Scatter（$N-1$ 步）**：第 0 步 `directSend()` 发送本地 `ringIx - 1` 块到 `ring->next`；中间 $N-2$ 步 `directRecvReduceDirectSend()` 从 `ring->prev` 收数据并与本地 `sendbuff` 归约后发往 `ring->next`；第 $N-1$ 步 `directRecvReduceCopyDirectSend(..., postOp=true)` 归约生成第 `ringIx` 块的最终结果（含除数等 `postOp`），写入 `recvbuff` 并推送至下一跳。
     - **Phase 2 — All-Gather（$N-1$ 步）**：连续 $N-2$ 步 `directRecvCopyDirectSend()` 将已完成的块沿环写入 `recvbuff` 并转发；最后 1 步 `directRecv()` 接收最终块落入 `recvbuff`。
   - **Tree (`runTreeSplit`, 双二叉树)**（[src/device/all_reduce.h](../src/device/all_reduce.h#L145-L225)）：
     - 将同一个 CTA 内线程切分为 **Reduce-Up 组**（`tid < nthreadsSplit`，由叶子向树根规约）和 **Broadcast-Down 组**（`tid >= nthreadsSplit`，由树根向叶子广播），实现收发双工流水线与 $O(\log N)$ 跳数；树根节点（`tree->up == -1`）执行 `directRecvReduceCopyDirectSend(postOp=true)`。
   - **NVLS / NVLS_TREE / CollNet**（[src/device/all_reduce.h](../src/device/all_reduce.h#L248-L760)）：
     - 将 CTA 内 Warp 划分为 **Scatter / Gather / Reduce / Bcast** 四个并行组；节点内结合 NVSwitch 多播地址与 `multimem.ld_reduce` 硬件规约，跨节点由 `nvls->out`、`treeUp`/`treeDown` 或 `collnetDirect`/`collnetChain` 借助 IB SHARP 完成网内规约。

3. **Primitives 与三大协议同步机制**（[src/device/prims_simple.h](../src/device/prims_simple.h)、[src/device/prims_ll.h](../src/device/prims_ll.h)）
   - 每个 `Primitives` 实例在 CTA 内部划分少数同步线程（`RoleWaitRecv`、`RoleWaitSend`、`RolePostSend`、`RolePostRecv`）与多数计算线程（执行 128-bit 向量化 `reduceCopy<Unroll, RedOp, T>()`）。
   - **`SIMPLE` 协议（`ProtoSimple<2, 2>`）**：基于 8 槽位带外环形 FIFO（`buffs[NCCL_PROTO_SIMPLE]`）与独立 `head`/`tail` 计数器。发送端 `waitPeer()` 轮询 `head + NCCL_STEPS >= step + StepPerSlice`，写入数据后执行 `fence_acq_rel_sys()` 再由 `postPeer()` 更新 `tail`；接收端等待 `tail >= step + StepPerSlice`，完成归约/拷贝后更新 `head`。支持 P2P 直写/直读（`DirectWrite`/`DirectRead`）、NVLS `multimem` 与 `NetRegMode`。
   - **`LL` 协议（`ProtoLL`）**：采用 16 字节 `ncclLLFifoLine {data1, flag1, data2, flag2}` 将同步 flag 内嵌于数据中，接收端直接通过 `ld.volatile.global.v4.u32` 轮询 flag 匹配即可消费（无需 `fence_acq_rel_sys()` 与独立 `tail` 写操作，有效载荷带宽 50%）。
   - **`LL128` 协议（`ProtoLL128`）**：采用 128 字节缓存行（15 个 8B 数据 + 1 个 8B 内联 flag），兼顾低延迟与约 93.75% 的带宽利用率。

---

## 阶段 5：节点内传输与跨节点 Proxy / NIC 流水线

1. **节点内直接数据通路（无 Host Proxy 介入）**
   - **P2P**（NVLink / PCIe）：GPU 通过 BAR/NVLink 映射指针直接读写对端 FIFO 或已注册的 `directBuff`。
   - **NVLS**：利用 NVSwitch 多播地址空间进行硬件归约与广播。
   - **SHM**：在无法建立 P2P 时退化为主机锁页共享内存。

2. **跨节点 Host Proxy 异步引擎**（[src/proxy.cc](../src/proxy.cc#L956-L1016)、[src/transport/net.cc](../src/transport/net.cc#L1327-L1790)）
   - 后台线程 `ncclProxyProgress()` 醒来后持续轮询 `progressOps()`，将网卡收发与 GPU 计算彻底重叠：
   - **发送端 `sendProxyProgress()`**：
     1. 确认存在已提交的缓冲槽位且 GPU 写入就绪（`SIMPLE` 检查 `connFifo[slot].size != -1` 且 `*recvTail > tail`；`LL`/`LL128` 检查内联 flag）；
     2. 调用 `ncclNet->isend()` 提交 RDMA/Socket 异步发送（`NetRegMode` 下直接零拷贝发送用户缓冲切片）；
     3. `ncclNet->test()` 确认 NIC 发送完成后，重置 `connFifo[slot].size = -1` 并写入 `*sendHead = base + done`，向 GPU 释放发送缓冲信用。
   - **接收端 `recvProxyProgress()`**：
     1. 预先调用 `ncclNet->irecv()` 投递异步接收请求到 FIFO（或已注册的 `recvbuff`）；
     2. `ncclNet->test()` 收包完成后，若使用 GPUDirect RDMA 且需要保序刷新，执行 GDR Flush（`gdcFlush` 读取或 `ncclNet->iflush()` 确保 NIC PCIe Posted Write 对 GPU 可见），随后更新 `*recvTail = base + transmitted` 通知 GPU 消费；
     3. 轮询 `*sendHead > base + done` 确认 GPU 消费完毕后调用 `irecvConsumed()` 回收槽位。

---

## 阶段 6：完成通知、流推进与异步资源回收（Completion & Cleanup）

1. **GPU Kernel 结束与流推进**（[src/device/common.h](../src/device/common.h#L498-L502)、[src/enqueue/enqueue.cc](../src/enqueue/enqueue.cc#L2098-L2176)）
   - Kernel 退出前调用 `profiler(FINI)` 更新各通道的 `workCounter` 和 `progressCounters`。
   - `launchStream` 上的 `finishedEvent` 就绪后，所有依赖用户流及 `sharedRes->deviceStream` 均可安全推进并消费 `recvbuff` 中的最终规约结果。

2. **Plan 与内存对象异步回收**（[src/enqueue/enqueue.cc](../src/enqueue/enqueue.cc#L1624-L1688)、[src/enqueue/enqueue.cc](../src/enqueue/enqueue.cc#L2089-L2120)）
   - 非 CUDA Graph 模式下，`hostStreamPlanTask()` 将 `plan->reclaimer` 投入 MPSC 队列 `comm->callbackQueue`；当后续 Group 周期累计到 `GROUP_MAX_RECLAIM_STEPS` 时，由 `ncclCommPollCallbacks()` 调用 `reclaimPlan()` 释放 `ncclTaskColl`、`ncclProxyOp`、`ncclKernelPlan` 回内存池 `memPool_*` 并清理临时注册句柄。
   - 当 `workFifoBuf` 消费超过阈值时，挂接在 `finishedEvent` 上的 `KernelFinishCallback_fn` 推进 `comm->workFifoConsumed` 以回收环形队列槽位。
   - CUDA Graph 模式下，持久化 Plan 与 `workBufPersistent` 保留至图销毁触发 `persistentDestructor()` 时再统一释放。

3. **Group 退出与异步错误状态同步**（[src/group.cc](../src/group.cc#L898-L916)）
   - `ncclGroupCommLeave()` 弹出 `comm->memScoped` 临时栈并重置 `comm->planner`；若通信域配置为非阻塞模式（`!comm->config.blocking`），更新异步错误状态供 `ncclCommGetAsyncError()` 查询。
