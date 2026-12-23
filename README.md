# 从第一性原理构建分布式训练框架（Umar Jamil / TorchFeather）

> 本仓库是 [mehtama1234/umar-jamil-distributed-training-concepts-research](https://github.com/mehtama1234/umar-jamil-distributed-training-concepts-research) 的复刻汉化版，保留原作者署名与提交历史。原仓库**未声明许可证**，代码与资料不可默认复制、再分发或合入其他项目；如需使用请先取得原作者许可。

这是一个以第一性原理为纲的 **Signal-Desk OS** 研究仓库，围绕 Umar Jamil 的 20 小时课程《从第一性原理构建分布式训练框架》（YouTube：`XoGvCBRnwLs`）及其配套 PyTorch 代码库 [`hkproj/torchfeather`](https://github.com/hkproj/torchfeather) 展开，并补充了前沿论文扫描（**DeepSeek-V2/V3**、**Laga**、**Zero Bubble PP**、**LiquidCP**），同时与 Signal-Desk 系列的其他配套课程交叉链接。

- **原仓库地址：** https://github.com/mehtama1234/umar-jamil-distributed-training-concepts-research
- **NotebookLM 云端文件夹：** https://drive.google.com/drive/folders/1fzFZSJhFz-h1J4_0EHeHaxXmof0kxmMW
- **已摄入的一手资料：** 完整的 `hkproj/torchfeather` 代码库（`raw-material/torchfeather/`）+ 4 份前沿资料简报（`raw-material/frontier-sources/index.json`）
- **主动学习工作台：** `site/learn.html`
- **NotebookLM 资料包：** `data/exports/notebooklm/` 下 36 个文件（12 份精编讲稿、12 份 NotebookLM 来源、12 份播客提示词）

---

## 12 个主题支柱、跨课程链接与验证状态

| 编号 | 主题 | 根本限制 | 关联课程与课时 | MML 门禁 | 零 GPU 实验 |
| --- | --- | --- | --- | --- | --- |
| 01 | Transformer 计算量与算术强度 | `waiting_or_movement`（等待或搬运） | `stanford-cs336`（`gpu-arithmetic-intensity-and-flash-attention`）、`berkeley-ee290`（`roofline-io-and-kernel-tiling`）、`mit-65940`（`roofline-io-aware-gpu-execution`） | 已验证 | `labs/lab01_transformer_flops_and_arithmetic_intensity.py`（通过） |
| 02 | RoPE 与 YaRN 长上下文缩放 | `boundary_constraint`（边界约束） | `stanford-cs336`（`smol-architecture-rope-nope-and-stability`） | 已验证 | `labs/lab02_rope_and_yarn_long_context_scaling.py`（通过） |
| 03 | 多头潜在注意力（MLA）与权重吸收 | `waiting_or_movement`（等待或搬运） | `berkeley-ee290`（`deepseek-v3-mla-moe-fp8`、`moe-latent-kv-and-sparse-long-context`）、`stanford-cs336`（`inference-kv-cache-and-speculative-decoding`）、`mit-65940`（`llm-outlier-quantization-and-kv-paging`） | 已验证 | `labs/lab03_multi_head_latent_attention_and_weight_absorption.py`（通过） |
| 04 | 分布式自动求导与集合通信 | `information`（信息） | `cmu-10714`（`reverse-mode-autodiff-cost`）、`stanford-cs149`（`communication-to-computation-surface-volume`） | 已验证 | `labs/lab04_distributed_autograd_and_collectives.py`（通过） |
| 05 | 数据并行、FSDP 与 HSDP 分片 | `waiting_or_movement`（等待或搬运） | `mit-65940`（`distributed-training-and-zero-fsdp`）、`stanford-cs336`（`sharded-parallelism-and-distributed-scaling`）、`cmu-10714`（`activation-checkpointing-tradeoff`） | 已验证 | `labs/lab05_data_parallelism_fsdp_and_hsdp_sharding.py`（通过） |
| 06 | 流水线并行：GPipe、1F1B 与 Zero Bubble | `feedback_or_delay`（反馈或延迟） | `berkeley-ee290`（`multi-dimensional-parallelism-and-communication`）、`stanford-cs336`（`sharded-parallelism-and-distributed-scaling`）、`stanford-cs149`（`amdahls-law-serial-bottleneck`、`latency-hiding-hardware-multithreading`） | 已验证 | `labs/lab06_pipeline_parallelism_gpipe_1f1b_zero_bubble.py`（通过） |
| 07 | 张量并行与分块矩阵乘法 | `waiting_or_movement`（等待或搬运） | `cmu-10714`（`cache-tiled-matrix-multiplication`）、`stanford-cs149`（`communication-to-computation-surface-volume`） | 已验证 | `labs/lab07_tensor_parallelism_and_block_matmul.py`（通过） |
| 08 | 上下文并行、Ring Attention 与 LiquidCP | `boundary_constraint`（边界约束） | `stanford-cs336`（`gpu-arithmetic-intensity-and-flash-attention`）、`mit-65940`（`long-context-attention-sinks-and-lserve`） | 已验证 | `labs/lab08_context_parallelism_ring_attention_and_liquidcp.py`（通过） |
| 09 | 设备网格与五维并行组合 | `boundary_constraint`（边界约束） | `berkeley-ee290`（`multi-dimensional-parallelism-and-communication`）、`stanford-cs336`（`sharded-parallelism-and-distributed-scaling`） | 已验证 | `labs/lab09_device_meshes_and_5d_parallelism_composition.py`（通过） |
| 10 | 混合专家（MoE）与无辅助损失负载均衡 | `incentive_or_proxy_gap`（激励或代理指标偏差） | `stanford-cs336`（`attention-alternatives-and-moe-routing`）、`berkeley-ee290`（`deepseek-v3-mla-moe-fp8`、`sonicmoe-io-tile-roofline`） | 已验证 | `labs/lab10_mixture_of_experts_and_aux_free_load_balancing.py`（通过） |
| 11 | 专家并行、全交换通信与 ETP | `waiting_or_movement`（等待或搬运） | `mit-65840`（`sharding-and-hot-key-skew`）、`stanford-cs149`（`dynamic-work-stealing-load-balance`） | 已验证 | `labs/lab11_expert_parallelism_all_to_all_and_etp.py`（通过） |
| 12 | 训练循环、WSD 学习率调度与异步检查点（DCP） | `feedback_or_delay`（反馈或延迟） | `mit-65840`（`mapreduce-fault-tolerant-batch-reexecution`）、`berkeley-ee290`（`pretraining-data-scaling-and-matrix-optimizers`） | 已验证 | `labs/lab12_distributed_training_loop_schedules_and_checkpointing.py`（通过） |

## 仓库结构（干什么的）

- `analysis/`：分析文档，含五问深挖、主题与三透镜综述、分布式训练第一性原理白皮书。
- `data/`：导出数据，含 NotebookLM 资料包（36 个文件）、回填队列、实验验证结果与同步状态。
- `labs/`：12 个零 GPU 实验（纯 Python，不需要显卡即可跑通概念验证），`run_all_labs.py` 一键全跑。
- `mml/`：12 份 MML 简报（每份含 JSON 与 Markdown 两版），均已通过门禁验证。
- `raw-material/`：一手原始资料，含完整的 `torchfeather` 代码库与前沿论文简报索引。
- `research/deep-surveys/`：12 份深度综述。
- `site/`：学习工作台网页（`site/learn.html`）。
- `AGENTS.md`、`signal-desk.json`：Signal-Desk 系统的代理说明与配置。

## 本地验证

```bash
for f in mml/*.json; do python3 ../frontier-signal-atlas/engine/why_ladder.py validate "$f"; done

python3 labs/run_all_labs.py
```

## 汉化说明

- 本次汉化：仓库中文介绍 + 本 README 全文中文（含 12 个主题支柱表、仓库结构、本地验证）。
- 未汉化：`analysis/`、`research/`、`mml/`、`data/exports/notebooklm/` 等英文研究文档与讲稿、代码注释、`site/` 网页界面文字，仍为英文原文。需要哪部分优先汉化可再指定。
- 未在本地运行仓库代码；上表「已验证 / 通过」为原仓库自述，未独立复核。
