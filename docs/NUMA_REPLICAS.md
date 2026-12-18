# NUMA-local inference replicas (4.20.2)

## Decision

GO for operator-run experiments; HOLD runtime integration. The best first comparison is one vkllm server against independent processes pinned by the operator to distinct CPU NUMA nodes or GPUs, with an external router. This is a deployment pattern, not a vkllm runtime feature. The current serving engine has one model and serializes inference through an engine lock; replicas can remove that shared queue for independent requests, but each process owns model/runtime state and its own queue.

The potential gain is locality and concurrent progress across sockets/devices. Costs are per-process repacking, scratch, recurrent/KV state, conversation snapshots, GPU buffers, load/warm-up and duplicate cache ownership. File-backed read-only pages may be shared by the OS; do not assume either full physical duplication or perfect local placement. Do not change defaults until real multi-socket/multi-GPU owner measurements show the tradeoff.

## Current vkllm ownership and limits

Source observations, from local project code:

- src/server.c documents connection workers and a serialized engine lock around a shared model and one live conversation state (top comments and eng_lock near lines 64–77). It measures queue wait as timings.queue_s near lines 413–454. HTTP responsiveness is not concurrent model inference.
- src/main.c's Srv owns one Model pointer, live tokens and checkpoints (around lines 2257–2261). max_slots defaults to 1, capped at 16, and stores completed conversation snapshots/token histories with LRU restore (around lines 2427 onward and 2791 onward). These slots are reuse, not independent workers or concurrently executing models.
- src/model.c creates one model whose worker count comes from the process-global pool (around line 4194). This pool parallelizes internal kernel work and differs from the HTTP connection threads. Multiple processes each need bounded thread counts to avoid oversubscribing cores.
- model_snap_take copies model state into a server prefix snapshot and rejects some cases, including Inkling and SSD-paged KV (around lines 3243–3256). More slots retain more state and token arrays; usable KV capacity is lower than simply dividing RAM by model-file size.
- CPU repacked matrices are additional load-time copies of eligible weights (src/model.c, rp_mat / repack paths near lines 154 onward). Count these private allocations per process until measurement demonstrates otherwise.
- src/gpu_vk.c owns a selected physical/logical device, queues, buffers and allocations. A second process has its own device allocations and queues; it does not get free VRAM or implicit shared weights/caches.

Increasing max_slots may improve same-process prefix-hit TTFT, but leaves the engine serialized. It is not equivalent to replicas.

## CPU NUMA and host-memory locality

A NUMA machine exposes memory with different locality to CPUs. Pinning worker threads to one socket without coordinating memory placement can still leave hot weight pages remote. Linux memory policy and first faults influence placement; automatic NUMA balancing can migrate pages but is an OS optimization with overhead, not a guaranteed improvement. The exact behavior depends on OS, scheduler and memory pressure.

A shared, read-only file mapping may benefit from OS page-cache sharing. Placement can still be remote for some readers. Per-process repacks, scratch, KV/recurrent state, request buffers and conversation snapshots are separate capacity costs. Copy-on-write/writable pages are not equivalent to immutable shared cache pages.

Compare, with operator control and no vkllm affinity writes:
1. One unpinned process, default placement.
2. One process with a socket-local worker affinity and deliberate matching memory policy.
3. One process per NUMA node, bounded internal threads and matching operator-supplied policy.
4. If justified, an explicit read-mostly placement policy (for example interleaving) as a separate scenario.

Respect cpusets, reserved cores and administrator policy. Include cold page faults, repack, file cache, page migration and memory pressure. If effective topology or placement cannot be observed, label it unknown.

## GPU topology, peer access and staging

The current Vulkan backend is selected around one physical/logical device per model. Seeing two GPUs does not imply a device group, peer visibility, compatible heaps or efficient transfers. Vulkan heap and peer capabilities are explicit and conditional. Do not infer peer access from CUDA reports or GPU vendor/model names.

- Conservative GPU experiment: one process per distinct, explicitly selected GPU. Each owns allocations, queues, model offload and caches. Verify per-device available budget including other processes.
- Multiple processes on one GPU add competing allocations and queue/compute demand. Do not assume two instances yield concurrent speedup.
- A second GPU cannot be treated as shared VRAM absent an explicitly supported and validated device-group/peer configuration.
- Cross-GPU tensor parallelism is separate future architecture: it requires shard-aware scheduling, transfers, synchronization, allocation/ownership and error recovery. This task does not implement it.
- CPU/GPU staging cost depends on the backend's host visibility and transfer path. Integrated GPUs may use shared host memory; inspect implementation-reported memory properties instead of assuming discrete-GPU behavior.

The Vulkan specification describes device-local vs host-local heaps and device groups as capability-based [Vulkan memory and devices](https://docs.vulkan.org/spec/latest/chapters/fundamentals.html), [device groups](https://docs.vulkan.org/spec/latest/chapters/devsandqueues.html), and [peer-memory features](https://docs.vulkan.org/refpages/latest/refpages/source/VkPeerMemoryFeatureFlagBitsKHR.html).

## Deployment alternatives

| Option | Concurrency/locality | Main costs and risks |
|---|---|---|
| One current server | One inference at a time; queued clients share one model/prefix owner | Head-of-line queue; socket/weight placement may be remote |
| One process per CPU NUMA node | Independent requests may progress across processes; each pool can be operator-local | Private repack/state/scratch; core oversubscription; duplicated snapshots; uneven routing |
| One process per distinct GPU | Independent queues on separate devices | Per-device weight/KV allocations and warm-up; unequal GPUs or stale routing |
| Several processes on one GPU | Possible workload overlap, not guaranteed | Duplicated allocations, memory pressure/OOM, queue and compute contention |
| Tensor-parallel model across devices (future) | One request spans shards and synchronizes | Not current replication; peer/link cost, collective synchronization and complex failure modes |

The router's policy is a tradeoff. Sticky sessions protect prefix reuse but may overload one warm replica. Least-loaded routing balances queueing but can cause prefix misses. Use bounded per-replica queues, propagate cancellation, define per-user quotas and do not silently retry a partially streamed request elsewhere. Cache and conversation state belongs only to its serving replica.

## Owner/operator validation

Hold constant: model revision, precision, prompt and output distributions, context, sampler, build, power mode, filesystem-cache condition, total host/device capacity and total worker threads. A change in hardware resources is scale-up, not a NUMA-placement comparison.

Measure separate cold foreground and confirmed prefix-hit foreground, then a fixed concurrent arrival schedule and sustained run. Record:
- cold load and first-request times; visible TTFT, prefix restore and total completion;
- queue wait p50/p95/p99, per-user decode/committed throughput, completed useful tokens/s and requests/s;
- canceled/failed work separately, per-user served share and queue depth per replica;
- per-node host memory and process private/RSS high-water; per-GPU allocations/budget and other-process load;
- replica routing, prefix-hit ratio, CPU sets, NUMA policy / observed locality if available, storage activity, GPU/link activity, thermal/power behavior;
- usable KV/recurrent/snapshot capacity after model, repack, scratch and OS headroom.

Include the one-process baseline with the same total worker count as the replicas. Report single-user foreground latency as well as aggregate throughput; faster total throughput can still starve or slow a foreground user. No NUMA or multi-GPU results were measured here; static reasoning cannot establish first-touch placement, peer bandwidth, fairness or sustained speed.

## Recommendation

1. First verify queue wait is material using existing server timings.
2. On a NUMA host, compare one process to one per node with explicitly operator-controlled CPU and memory placement and a sticky-session policy.
3. On a multi-GPU host, test one process per selected GPU and verify memory headroom; assume no peer access.
4. Only then decide whether deployment guidance or an engine-level replica manager is warranted. Keep automatic affinity, cross-GPU sharing and tensor parallelism out of scope until separately designed and measured.

Primary references: Linux kernel [NUMA memory policy](https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html), [automatic NUMA balancing](https://docs.kernel.org/admin-guide/sysctl/kernel.html); Intel [Optimization Reference Manual](https://cdrdv2-public.intel.com/821612/248966-Optimization-Reference-Manual-V1-050.pdf); Khronos Vulkan references above. These explain OS/device capabilities; they do not predict vkllm's performance.