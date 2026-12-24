# 异步 Base 单算子与原生 EP4、EP8 对照

[返回入口](../README.md) · [环境和排障](environment.md)

## 版本

算子仓库 [lqy16/afd-plugin 的 op-base 分支](https://github.com/lqy16/afd-plugin/tree/repro/va035-dg/op-base/csrc/npu/deep_gemm) 固定在 [7680aa97](https://github.com/lqy16/afd-plugin/commit/7680aa97cff37e6087826563fc7d3b47a4353862)。它包含最初的 64K 专用构建 cc765500、单层驱动 d51fb238 和相应报告工具。异步内核与归并前 3dca3817 的基础实现一致。没有同层多票归并、A 分片、R10 或逐核打点。

单算子使用固定次数提交和两个槽位。端到端 B 为配合框架有空闲返回和固定宽度回执。两者分别编译。同步对照实际调用镜像的 `deep_gemm`，设备侧 MegaMoE 主头文件与仓库迁入版 SHA256 均为 `839a5c5cc3a9947e7ab6eadcb53723dbb310218e1eb4efd1eb9d1f63b29c5429`。

## 运行

在已解压的同路径挂载目录中执行，容器需符合[环境要求](environment.md)。使用生成的单层权重，不读取 Flash checkpoint。

```bash
export TRIAL=operator01
bash a5.sh check op &&
bash a5.sh build op &&
bash a5.sh run op
```

`build_sweep.sh` 复制一套独立构建，容量放到每张 A 每槽 65536 行，19 位行数字段可表示 CP4 汇总的 262144 行。按 CP1、2、4 各预编译 Send、FFN、Recv 三个内核，共 9 份。驱动记录 BS_BUILD 和 JIT 缓存的绝对路径。原始结果保存在 `work/$TRIAL/op/csrc/npu/deep_gemm/build/sweep.*/`。

### 负载

每一份输入中的 T 指每个输入 rank 的实际行数。H=5120，I=2304，384 个 FP4 路由专家，1 个 FP8 共享专家，预量化输入，Top6，均衡路由，clamp=10，路由权重倍率 1.5。包含共享专家和规约。上游激活量化、Gate、Attention、CP 切分和分配在计时之外。

| 模式 | 实际并行方式 | 每份输入 | 每份总路由 | 每张 F 每份调用次数 | 强均每 F 每次调用的路由数 |
|---|---|---:|---:|---:|---:|
| cp1 | DP4CP1 + EP4 | 4T | 24T | 4 | 1.5T |
| cp2 | DP2CP2 + EP4 | 4T | 24T | 2 | 3T |
| cp4 | DP1CP4 + EP4 | 4T | 24T | 1 | 6T |
| ep4 | 原生同步 DP4 EP4 | 4T | 24T | 1 | 6T |
| ep8 | 原生同步 DP8 EP8 | 8T | 48T | 1 | 6T |

异步的 4 张 A 分别是 4 份独立输入分片。一个逻辑 DP 内的 CP 个 A rank 一起被处理。多 CP 来源属于同一个 DP 的固定分组，与端到端 M 的动态跨 DP 归并不同。同步 EP4 阶段只用 4 卡，整套作业预留八卡。

### 扫描计划和计时

1. 初测按 ep4、ep8、cp4、cp2、cp1 顺序执行。T 从 128 到 65536，依次翻倍共十档。每点预热 3 对，3 轮，每轮 12 对，T 大于 16384 时每轮 6 对。
2. 复测沿用当时的选择。只运行 ep8、cp4、cp2，按 65536、32768、16384、8192、4096、1024 倒序，参数为 `--rounds 5 --pairs 24 --warmup 5`。T 大于 16384 时每轮为 12 对。汇总时按有效样本数合并，保留两次独立统计。cp1 有完整初测。
3. 每对输入包含两个槽。先双 Send，Host Store 收齐完成事件后各 F 连续运行相应次数的 FFN，全部完成后双 Recv。每阶段交替使用约 2 和 6 ms 设备延迟，事件只包住延迟后的算子。提交超出延迟窗口则排除整对。同步也有匹配延迟，并额外测连续无延迟对照。仍包含算子内部同步和等待。
4. 初测的 EP4 输出是共同参考。校验输入和权重摘要、专家计数、首尾回执、路由数以及每份最多 512 行 BF16 输出的完整通道摘要，覆盖末行。超过 512 行时为抽样校验。计时阶段关闭回执。

## 读表

`reports/$TRIAL/op/summary.csv` 的 `card_ns_route` 是一对输入中所有参与卡的事件时间之和（纳秒）除以该对总有效 Top6 路由数。异步分子包含四张 A 的 Send 和 Recv，以及四张 F 的全部 FFN，分母是 48T。已经按卡时求和，不再除以 8。指标越低越好。阶段之间刻意留出的空闲不计入卡时。

- [summary.csv](../reference/op/summary.csv) 列出 50 个点。send_ms、ffn_ms、recv_ms 按每卡每份输入归一化，ffn_ms 已包含处理所有 DP 的调用。单次 FFN 均值需再除以 ffns_per_F。
- [claims.csv](../reference/op/claims.csv) 直接列出每张 F 每次处理的路由数及单次时延。要固定每次 F 的路由数，可对比 cp1 的 T=16384、cp2 的 T=8192、cp4 的 T=4096，三者均为 24576 条。
- [comparisons.csv](../reference/op/comparisons.csv) 同时给相同 T 和相同整组输入量的对照。后者用 EP8 的 T/2 配对。per_run.csv、pairs.csv、rounds.csv 供检查各轮波动和晚提交。
- 历史共 3420 个计量对，晚提交 0。EP8 在 T=8192 被波动规则标记。检查 stable、last_run_stable、between_runs_pct 和 delay_diff_pct，必要时单独重新测量，保留原记录。复算产生相同波动标记也属于校验通过。
