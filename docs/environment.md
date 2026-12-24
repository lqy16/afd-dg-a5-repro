# A5 运行环境与排障

[返回入口](../README.md) · [端到端](e2e.md) · [单算子](op.md)

## 前提

| 项目 | 原实验条件 |
|---|---|
| 设备 | 单台 aarch64，8 张 Ascend 950DT，卡号 0–7，同机 UBMEM 可达，HCCL 能建八卡通信域 |
| Docker | 已安装 Ascend runtime，宿主机具备 docker 操作权限、flock 和驱动设备 |
| 本地镜像 | `local/vllm-ascend:a5-v035-9191355f-20261216` |
| 镜像 ID | `sha256:4477ba5bfe2e0aead362024a9ae2bfa23120fcea3513b5e932e04a8483e6fd90` |
| vLLM / vLLM Ascend | `4cc0dd4cb95e7cbe783e2532778520cfda95b914` / `9191355fcfe9d1c876b52c290932037c56ccbc44` |
| 运行时 | CANN 9.3.0.P253，Python 3.12，torch 2.13.0+cpu，torch-npu 2.13.0.post1+dev20261216 |
| 镜像内算子 | DeepGEMM-Ascend `fd5d22d`，DeepSelect `bfa4507`，FlashMLA `bfba1fd` |
| 端到端模型 | DeepSeek V4.1 Flash 1017 / v1，真实 48 个 safetensors 分片及相应 config、tokenizer、索引。Host UVA Engram，需充足的主机内存 |

同一镜像另有本地标签时可设置 `IMAGE`。镜像 ID 和包版本会核验。镜像的构建清单在 `/usr/share/vllm-ascend/build-info.json`。仅有公开代码时仍需取得该实验镜像，复现工具不包含专用工具链、模型或驱动。模型四个元数据文件按 [run.py](../run.py) 的 SHA256 校验，48 个分片按索引逐项检查存在和大小，未逐个哈希整份权重。

## 两种容器用法

宿主机在解压根目录执行。使用无空格和冒号的路径。不要把工作目录放进只读模型挂载下。选择其中一条。

```bash
# 已有容器，工作目录和模型路径在容器内同名可见
export CONTAINER=已有容器名
bash a5.sh check all
```

```bash
# 全新容器，只跑单算子
export CONTAINER=afd-dg-a5-op
bash a5.sh create op
bash a5.sh build op
bash a5.sh run op
```

create 不拉取镜像，也不会替换已有容器。沿用原 A5 的 host 网络、IPC、memlock unlimited、Ascend runtime、特权容器与容器内 root。挂载当前项目目录、只读驱动和固件、拓扑、HCCL rootinfo、hixlep 和两份 IB 库。设备包括 davinci0–7、davinci_manager、hisi_hdc、ummu、uburma、infiniband。端到端还会同路径只读挂载 MODEL_PATH。若权重依赖外部符号链接，使用已经挂载真实目标的容器。create op 不挂模型，后续端到端需使用有模型挂载的容器。

`check` 不启动推理。确认出现 `A5_ENV_OK`，端到端还应看到 `MODEL_OK`。脚本按镜像现有路径初始化 CANN、IR 和 ATB。各版本用独立的本地扩展和 JIT 目录，无需 pip install，也不需要构建旧 CANN 版 AFD 自定义算子。

## 任务生命周期

- `TRIAL` 只用英文字母、数字、下划线和连字符。未设置时用 trial01。代码从只读用途的 sources 复制到 work 下执行，每次 build 和 run 都校验固定源码。构建后不要移动目录，缓存和阶段记录包含绝对路径。
- `a5.sh run` 使用宿主机锁串行化本工具的 run 进程。容器中每 5 秒检查 npu-smi 的 8 条空闲记录，累计满 300 秒后复核。运行阶段之间也会检查，发现占用会退出，重试重新计时。锁不约束其他平台或手工任务，执行时仍需独占资源。若本机 npu-smi 文本格式不同，先在容器检查空闲标识。
- 运行时主窗口显示每阶段和日志路径，详细输出在 `work/$TRIAL/<版本>/` 的时间戳日志。可以在另一个窗口 tail 当前日志。单算子的一次扫描内部按模式串行跑，无需为每个模式再等 300 秒。
- 失败后先定位该时间戳日志，端到端继续看对应 `runs/<阶段>_*/A.log`、`F.log` 和 `error_*.txt` 的最早错误。原 TRIAL 重试跳过已成功标记的阶段。需要更换硬件、权重、编译参数或清除旧校准时换新 TRIAL。
- 可在拉起前执行 `docker exec "$CONTAINER" npu-smi info`。出现 HCCL 建链或 getpwuid 错误先检查容器身份、设备映射、拓扑和驱动挂载。文本任务历史上有可选 torchcodec 导入警告，结合最终退出码和 summary.json 判断。
- `build` 只生成本地扩展。若出现 ELF 或 JIT 缓存错误，检查原路径、可写权限、工具链、编译日志中的九个 ELF 与 `ASYNC_BUILD_OK`。没有 `BS_BUILD_OK 65536` 时不要拿 4096 行的端到端扩展跑 64K 单算子。
