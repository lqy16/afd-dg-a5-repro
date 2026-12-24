# A5 上的 DeepGEMM MegaMoE 复现实验

用同一份仓库完成两项实验。**只查看和复算历史结果**需要 Python 3.10+ 标准库。**重新测量**需要已具备指定镜像的 Ascend 950DT 八卡服务器。端到端实验另需 Flash 1017 权重。无需以前的会话、中继、原实验目录或在线安装依赖。

| 入口 | 运行内容 | 先看的结果 |
|---|---|---|
| [e2e](docs/e2e.md) | VA 0.35 无命中 4K prefill，原生 DP8 EP8 和 4A4F 四组消融 | [吞吐](reference/e2e/throughput.csv) · [归并](reference/e2e/claims.csv) · [逐层](reference/e2e/layers.csv) |
| [op](docs/op.md) | 异步 Base 单层，DP4CP1、DP2CP2、DP1CP4，均为 4A+4F，另有原生 EP4、EP8 对照 | [50 个测点](reference/op/summary.csv) · [固定每次 FFN 工作量](reference/op/claims.csv) |
| [A5 环境](docs/environment.md) | 已有容器、新建容器、版本、空闲检查、断点和故障处理 | [源码锁定清单](sources.lock.json) |

## 1. 在普通电脑上复算

在 Linux 或 WSL 的新目录执行。历史回执已随仓库提供，不需要下载算子或模型。

```bash
git clone https://github.com/lqy16/afd-dg-a5-repro.git
cd afd-dg-a5-repro
python3 -B run.py replay
```

成功会同时看到 `REFERENCE_MATCH e2e` 和 `REFERENCE_MATCH op`。程序核对 [归档校验和](data/SHA256SUMS)，从计时、路由、回执和输出摘要重建表格，逐项比对已发布的 CSV。计算结果写到 `reports/replay/`。只查一项可以执行 `python3 -B run.py replay op` 或 `python3 -B run.py replay e2e`。同步端到端基线只保留了当日 PASS 摘要和逐卡分位数，复算时用公共时间窗和完成 token 数核对。

## 2. 准备可离线使用的源码包

最短路径是下载 [Release 的离线包和校验文件](https://github.com/lqy16/afd-dg-a5-repro/releases/latest)，把 `afd-dg-a5-repro.tar.gz` 和 `afd-dg-a5-repro.tar.gz.sha256` 一起传到服务器。GitHub 自动生成的 Source code 压缩包只包含复现工具。

也可以在联网电脑的仓库根目录自己生成离线包。

```bash
python3 -B prepare.py pack
```

这一步从 [lqy16/afd-plugin](https://github.com/lqy16/afd-plugin) 拉取六个分支，检查完整提交号、文件摘要、四组共用的框架和各自的实测算子清单。打包内容包括脚本、数据、源码、DeepJIT 头文件和许可证。将 `dist/` 下的两个文件传到 A5。只取源码可用 `python3 -B prepare.py fetch`。提交和分支对照见 [端到端版本表](docs/e2e.md#版本) 和 [单算子版本](docs/op.md#版本)。

## 3. 在 A5 上真机重跑

确认 [镜像、设备和权重要求](docs/environment.md)。以下命令都在宿主机执行，使用新的工作目录。镜像与权重不随包分发。只跑单算子时，把 `SUITE=all` 改为 `SUITE=op`，这条路径不读取权重。只跑端到端则用 `SUITE=e2e`。

```bash
sha256sum -c afd-dg-a5-repro.tar.gz.sha256
tar -xzf afd-dg-a5-repro.tar.gz
cd afd-dg-a5-repro
export SUITE=all
export TRIAL=trial01
export MODEL_PATH=/mnt/xds/sfs/DeepSeek-V4.1-Flash-1017/v1
export CONTAINER=afd-dg-a5-repro
bash a5.sh create "$SUITE"
bash a5.sh build "$SUITE" && bash a5.sh run "$SUITE"
```

已有同镜像容器时，将 `CONTAINER` 改为实际名称，用 `bash a5.sh check "$SUITE"` **替换** create。要求容器能按相同绝对路径访问工作目录和所需权重。新容器使用现场 Ascend 特权配置，参数见 [a5.sh](a5.sh)。两套实验共享一个容器，各自独立编译和缓存。

- `build` 编译和预生成 JIT 产物，无需等待空卡。原生同步运行镜像内的 DeepGEMM。
- `run` 先等八卡连续空闲 300 秒。请事先取得八卡使用窗口。端到端先重新测原生同步，接着按 B、M、S、MS 顺序分别校准和压测。单算子先全量扫描，再按历史参数倒序复测。两套实验串行执行。
- 原始目录为 `work/$TRIAL/`。测量记录保存在 `work/$TRIAL/records/`，自动解析的表在 `reports/$TRIAL/{e2e,op}/`。失败时保留日志，原命令重试会复用成功阶段。**独立重测须换 TRIAL 并重新执行 build 和 run**。
- 只重算新记录用 `TRIAL=trial01 python3 -B run.py report all`。可以把 `work/trial01/records/` 按原层级复制到办公机的本仓库，用同一命令解析。无需上传完整日志或权重。

## 历史结果速览

端到端以八卡合计的有效输入 token/s 计。归并包含同 DP 的两个槽，跨 DP 率只统计一次调用实际覆盖两个或以上 DP 的情况。

| 版本 | 输入 token/s | 相对原生 | 多票调用率 | 跨 DP 调用率 |
|---|---:|---:|---:|---:|
| 原生 DP8 EP8 | 211,365 | 100% | — | — |
| B · Base | 77,293 | 36.57% | 0% | 0% |
| M · 仅同层归并 | 117,409 | 55.55% | 50.05% | 31.86% |
| S · 仅 A 分片和 R10 | 98,924 | 46.80% | 0% | 0% |
| MS · 两项改进 | 108,180 | 51.18% | 17.90% | 7.70% |

历史同步基线为 2026-12-19，四组异步为 2026-12-24，每组一个有效稳态窗口。单算子为 2026-12-23 的两轮扫描。每张 A 输入 4096 行时，异步 DP4CP1、DP2CP2、DP1CP4 的全流程成本分别为 **301.43、160.81、114.11 卡·ns/route**。单算子剔除了人为延迟和阶段间空转，不能直接换算成端到端吞吐。

复现时先检查输入规模、校验结果、有效样本数和归并率，再比较耗时。脚本只要求历史数据复算匹配参考值。真机测试保留新结果，频率、主机负载、跨 DP 时序会改变性能。

## 交给下一位执行者

从本页第 1 步开始。确认需要的实验和可用硬件后按第 2、3 步执行。交付新结果时附上仓库版本、TRIAL、两套汇总 CSV、异常测点及日志路径，区分历史复算和新测量。无需改动已有分支或系统 Python 环境。
