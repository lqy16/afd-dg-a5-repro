# 无命中 4K 端到端消融

[返回入口](../README.md) · [环境和排障](environment.md) · [锁定清单](../sources.lock.json)

## 版本

分支都位于 [lqy16/afd-plugin](https://github.com/lqy16/afd-plugin)。每个链接指向不可变提交。取源码时用 `python3 -B prepare.py fetch` 一次取全。四个异步版本采用相同的框架改动，包括连续预投递、DBO 与 Send 提前到另一微批 Recv 前。实验只改变算子侧的两个因素。

| 目录 | Git 分支 | 快照 | 每次 F 领取上限 | A 分片与 R10 |
|---|---|---|---:|---|
| native | repro/va035-dg/e2e-native | [259bdccd](https://github.com/lqy16/afd-plugin/commit/259bdccd9b5d2cc17eefb22e22c440eb224232c4) | 原生 DP8 EP8 | 无 |
| B | repro/va035-dg/e2e-b | [911efcd6](https://github.com/lqy16/afd-plugin/commit/911efcd6e468ddc01aab02b96a54ca13df9fb3ed) | 1 | 关 |
| M | repro/va035-dg/e2e-m | [ad291292](https://github.com/lqy16/afd-plugin/commit/ad29129273165823d797b158be094b6151177e72) | 4 | 关 |
| S | repro/va035-dg/e2e-s | [371887f9](https://github.com/lqy16/afd-plugin/commit/371887f9f25a8ee0e061144724399bfa3a714187) | 1 | 开 |
| MS | repro/va035-dg/e2e-ms | [abe9ef2b](https://github.com/lqy16/afd-plugin/commit/abe9ef2ba883503a63923885da84aa546470c80a) | 4 | 开 |

**B 和 S 是实测工作目录的固化版。** 当时分别从 M 和 MS 导出，在 FFN 上替换为 cf64dff6 的单来源实现，保留空闲返回与连续预投递，用零填充 8×5 的回执，改回单来源工作区与 JIT 调用。S 另保留分片寻址。现在这两份改动已直接提交，运行不再依赖补丁或其他分支历史。用可归并内核把上限调成 1 仍会保留更宽的内部工作区和不同的内核，无法复现当时 B 与 S。

- M 和 MS 的算子由 803b4b3c 引入同层归并，8741b7fe 提供上限配置。每次扫描就绪任务，最多领取 4 张同层票，不主动等满。每个 DP 有两个 DBO 槽位，一次 4 票可能来自少于 4 个 DP。
- S 和 MS 把约 3/4 激活分发到其他 A 卡，F 从相应物理分片拉取并回写。R10 利用共享专家计算期间的 AIV0 中转远端返回数据，随后规约。两项作为一个整体，无法单独归因。
- 四组实测框架 SHA256 均为 `c30f743fab847ec2e45571dae4a0d830ae484ff3194b50170f1b296870d35056`。准备脚本校验启动器、框架 Python 文件和各版本原始清单中的 73 或 74 个算子源文件。
- native 只用原生启动路径和镜像内 DeepGEMM。同步 MegaMoE 的迁入源码也可在 [op-base](op.md#版本) 中查看。原生入口无需编译 CANN 异步算子。

## 运行条件

```bash
# 已在宿主机解压且有同路径挂载的容器，先设置 CONTAINER、MODEL_PATH
export TRIAL=e2e01
bash a5.sh check e2e &&
bash a5.sh build e2e &&
bash a5.sh run e2e
```

真实 Flash 1017 权重和 tokenizer，Engram、SWA bounded replay、专家强均、chunked prefill 及深度 2 的异步调度开启。APC 关闭。eager 模式，max_model_len 16384，TP、PP、PCP、DCP 都是 1。每条请求 4096 个输入 token、输出 1 个 token。这里的同步指原生融合 MegaMoE，调度器本身仍然异步。性能模式做强均，回答质量不在测试范围内。

| 指标 | Native | B、M、S、MS |
|---|---|---|
| 物理卡 | 0–7，DP8 EP8 | A 0–3，DP4CP1，F 4–7，EP4 |
| 每个输入 rank | 1 × 4096，MBT 4096，2 个请求槽 | 2 × 4096，MBT 8192，4 个请求槽，DBO 拆成两个 4096 |
| 专家 | 原生 EPLB，32 个冗余专家 | F 每卡 96 个路由专家，共享专家在 A |
| 预热、探测、正式步数 | 10、10、120 | 10、5、120 |
| 全机正式提交 | 960 条，3,932,160 个输入 token | 相同 |

编译时 AFD_MAX_MBT=8192，两个物理槽各 4096 行，外层 AFD_DG_MERGE_LIMIT=4，B/S 有效宽度固定为 1。每组异步版本有自己的 build、calibrate、benchmark 目录。初始 KV 和安全余量各 4 GiB。校准与测试由不同进程启动，共用同一份构建和校准签名。脚本不采集 msprof，无算子逐核打点。

## 结果和验收

新结果在 `reports/$TRIAL/e2e/`，其中 [throughput.csv 示例](../reference/e2e/throughput.csv) 同列五组，`tps` 为整机输入吞吐，`wall_tps` 含排空，`fwd_ms`、`gap_ms` 是各输入 rank P50 的中位数。各输入 rank 的首个完成时间取最大值作为起点，末个完成时间取最小值作为终点。统计左开右闭公共区间内各 rank 完成的请求，乘 4096 再除以区间秒数。公共窗口内的完成数通常小于 960。

分析器按 A 侧 steady 的 first_task 和 end_task 截出每张 F 的稳态回执，排除空轮询与关停。层号 0–19 每票 4096 行，20–39 每票 128 行。Top6 强均下每 F 每票对应 6144 或 192 条路由。每组每 F 应有 38,400 票、121,651,200 条路由，四 F 合计 153,600 票。每个槽和层组合恰好出现 120 次。校验每次领取的同层性、槽位唯一性、各 F 消费的票据集合和累计路由。

- [claims.csv](../reference/e2e/claims.csv) 的 claims 为各 F 有效本地领取次数之和，tickets 为总票数。merge_pct 的分子为至少两票的领取次数，cross_pct 的分子为覆盖至少两个 DP 的领取次数，两者分母均为 claims。mean_width = tickets / claims。
- [layers.csv](../reference/e2e/layers.csv) 和 claims_by_f.csv 按层或 F 卡展开。rounds.csv、windows.csv、window_merge.csv、stability.csv 检查各步归并和吞吐波动。[contrasts.csv](../reference/e2e/contrasts.csv) 给出两因素差分。
- 原实验 M 的前 20 层跨 DP 调用率为 33.39%，MS 为 4.80%。MS 同时开启两项改进后吞吐低于 M。归并机会会随各 DP 的到达时序变化，仅靠回执不能确定因果或拆分内核内部等待。

历史同步来自 12 月 19 日的原始 PASS，异步来自 12 月 24 日。新测会运行自己的 native-benchmark，核对公共配置、模型、拓扑和硬件。原生和异步的 compare_key 生成逻辑不同，仅要求四种异步的 compare_key 一致。包中 [同步摘要](../data/e2e/native_dp8.json) 可用于历史复算，不能替代新测的同步基线。
