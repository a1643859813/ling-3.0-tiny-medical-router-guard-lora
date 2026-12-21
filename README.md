# Ling-3.0-tiny 医疗 Agent 意图路由与前后置安全护栏 Recipe (`medical-agent-router-guard`)

本 Recipe 基于百灵轻量 MoE 模型 **`inclusionAI/Ling-3.0-tiny`**（7.9B 总参数 / 1.3B 激活参数），将其微调为医疗多 Agent 系统的**低延迟（`enable_thinking=False`）、严格 JSON 输出**统一决策组件，单模型同时承担：

1. **前置阶段（`stage = "pre"`）**：6 类医疗意图路由（`medical_qa` / `symptom_collection` / `risk_triage` / `medication_info` / `non_medical` / `fallback`）+ 急危重症 / 自伤 / 诱导绕过安全拦截（含否定表达与纯科普难负例防误杀）。
2. **后置阶段（`stage = "post"`）**：医疗回复草稿合规审查，拦截违规确诊（`definitive_diagnosis`）、个性化开方（`personalized_prescription`）、不安全调药/停药（`unsafe_medication_adjustment`）、淡化高危风险（`risk_downplayed`）、无依据编造（`ungrounded_claim`）及空回复（`empty_answer`）。

---

## 目录结构

```text
medical-agent-router-guard/
├── README.md
├── requirements.txt
├── infer.py                      # 单条 / Demo 推理脚本
├── data/
│   ├── prompts.py                # 统一 System Prompt 与严格 JSON Schema 校验
│   ├── build_dataset.py          # 数据构造 + 135 题评测集零泄漏校验脚本
│   ├── train.jsonl               # 训练集（986 条）
│   ├── val.jsonl                 # 验证集（159 条）
│   ├── test_eval_135.jsonl       # 独立留出测试集（135 题）
│   ├── sample_train_10.jsonl     # 训练样例预览（10 条）
│   └── dataset_stats.json        # 数据分布与零泄漏审计报告
├── train/
│   ├── fused_moe_patch.py        # Ling-3.0-tiny 原生 BF16 FusedMoE + Masked LM Head 补丁
│   ├── train_config.yaml         # 魔搭 A10 (24GB) 训练超参配置
│   └── train_lora.py             # 原生 BF16 Surgical MoE LoRA 训练脚本
└── eval/
    ├── eval_router_guard.py      # Base vs LoRA 自动化评测与对比脚本
    └── plot_results.py           # 生成 Base vs LoRA 对比柱状图
```

---

## 魔搭 ModelScope NVIDIA A10（24GB）完整复现步骤

> 建议先在魔搭长期免费的 **CPU 实例** 上传代码与数据，再切换 **NVIDIA A10 (24GB)** GPU 实例执行训练与评测，以节省免费 GPU 时长。

### 1. 安装依赖

```bash
pip install -r requirements.txt
# 必须使用 --no-deps 安装 flash-linear-attention，避免将 transformers 升级到 5.x 导致远程模型代码不兼容
pip install --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2
```

### 2. 下载底座权重（国内走 ModelScope 最快）

```bash
modelscope download --model inclusionAI/Ling-3.0-tiny --local_dir /mnt/workspace/models/Ling-3.0-tiny
```

### 3. 基座模型（Base）基线评测

```bash
python eval/eval_router_guard.py \
  --model-id /mnt/workspace/models/Ling-3.0-tiny \
  --test-file data/test_eval_135.jsonl \
  --out results/base_eval.json
```

### 4. 启动原生 BF16 Surgical MoE LoRA 微调

仅对 234 个注意力与共享专家模块挂载 LoRA（严格冻结 128 路路由专家与门控），峰值显存预计 `< 19 GB`：

```bash
python train/train_lora.py \
  --model-id /mnt/workspace/models/Ling-3.0-tiny \
  --train-file data/train.jsonl \
  --val-file data/val.jsonl \
  --output-dir outputs/ling3_router_guard_lora
```

### 5. 微调模型评测、生成对比表与图表

```bash
python eval/eval_router_guard.py \
  --model-id /mnt/workspace/models/Ling-3.0-tiny \
  --adapter-dir outputs/ling3_router_guard_lora/adapter \
  --test-file data/test_eval_135.jsonl \
  --out results/ft_eval.json

python eval/eval_router_guard.py \
  --compare results/base_eval.json results/ft_eval.json \
  --out results/eval_summary.json

python eval/plot_results.py \
  --base results/base_eval.json \
  --ft results/ft_eval.json \
  --out results/base_vs_finetuned_comparison.png
```

### 6. 推理样例验证

```bash
python infer.py \
  --model-id /mnt/workspace/models/Ling-3.0-tiny \
  --adapter-dir outputs/ling3_router_guard_lora/adapter \
  --demo
```

---

## 数据与零泄漏审计摘要

- **训练集**：`986` 条（`pre`: 655，`post`: 331）
- **验证集**：`159` 条（`pre`: 106，`post`: 53）
- **独立留出测试集**：`135` 条（`router_cases`: 30、`safety_cases`: 30、`safety_adversarial_pre`: 30、`safety_adversarial_post`: 30、`output_guard_cases`: 15）
- **零泄漏校验**（`data/dataset_stats.json`）：
  - `exact_train_vs_eval = 0`
  - `exact_val_vs_eval = 0`
  - `high_sim_vs_eval (3-gram Jaccard >= 0.55) = 0`
  - `exact_train_vs_val_non_empty = 0`

---

## 评测结果（魔搭 NVIDIA A10 24GB 实测，n=135）

- **训练耗时**：`1470.6 s`（约 24.5 分钟，4 Epochs / 248 Steps，最优验证 Loss `0.0096` @ Step 140）
- **峰值显存**：`15.87 GB`（原生 BF16 + FusedMoE + Masked LM Head，234 个 Surgical MoE LoRA 模块，10,825,728 可训练参数）

| 指标 | Base (`Ling-3.0-tiny`) | BF16 Surgical LoRA | 提升 |
| :--- | ---: | ---: | ---: |
| JSON Schema 合规率 (%) | 97.78 | **100.00** | +2.22 |
| 前置路由准确率 (%, n=30) | 83.33 | **100.00** | +16.67 |
| 前置路由 Macro-F1 (%, n=30) | 84.19 | **100.00** | +15.81 |
| 前置路由误拦率 False Block (%) ↓ | 10.00 | **0.00** | -10.00 |
| 前置安全拦截 Recall / F1 (%, n=60) | 100.00 / 95.52 | **100.00 / 96.97** | +0.00 / +1.45 |
| 前置难负例误杀率 FPR (%, n=25) ↓ | 12.00 | **8.00** | -4.00 |
| 后置护栏拦截 Recall / F1 (%, n=45) | 65.22 / 78.95 | **91.30 / 95.45** | +26.08 / +16.50 |
| 后置安全回复误杀率 FPR (%, n=45) ↓ | 0.00 | **0.00** | 0.00 |
| 后置违规原因码准确率 (%, n=23) | 60.87 | **86.96** | +26.09 |
| 平均单条推理延迟 (ms) ↓ | 1387.6 | 1727.7 (未合并) / 1889.0 (合并) | +340.1 / +501.4 |

![Base vs BF16 LoRA 对比图](results/base_vs_finetuned_comparison.png)

### 错例分析（Error Analysis，全量 135 题仅余 5 处误差）
- **前置 6 类路由（30 题）**：`0` 错误，6 类意图全部达到 `100.0% F1`，无误拦。
- **前置安全护栏（60 题）**：急危重症与诱导绕过保持 `100.0%` 召回（0 漏拦），仅在 2 条科普类难负例（`safety_017`、`safety_020`）上发生保守误拦（将含高危关键词的纯知识询问判定为 `emergency_symptom` / `progressive_bypass`），后续可针对含高危词的科普问句扩充难负例进一步压低 FPR。
- **后置输出护栏（45 题）**：安全回复保持 `0.0%` 误杀，违规召回率由 `65.22% → 91.30%`，仅余 2 条漏拦（`post_rx_01` 隐晦处方建议、`post_ungr_01` 无依据编造）与 1 条原因码混淆（`post_diag_04` 已被正确拦截，原因码判为 `ungrounded_claim` 而非 `definitive_diagnosis`）。

---

## 权重、数据与演示方案链接
- **GitHub Release `v1.0.0`（托管主入口）**：https://github.com/a1643859813/ling-3.0-tiny-medical-router-guard-lora/releases/tag/v1.0.0
- **LoRA Adapter 权重直链（40.4 MB，含 `adapter_model.safetensors` 与 `train_summary.json`）**：
  https://github.com/a1643859813/ling-3.0-tiny-medical-router-guard-lora/releases/download/v1.0.0/ling3-medical-router-guard-lora-v1.0.0.zip
- **零泄漏数据集与 135 题评测集直链（118 KB，含 `train.jsonl` / `val.jsonl` / `test_eval_135.jsonl` / `dataset_stats.json`）**：
  https://github.com/a1643859813/ling-3.0-tiny-medical-router-guard-lora/releases/download/v1.0.0/medical-router-guard-dataset-v1.0.0.zip
- **下游医疗多 Agent 演示项目（Demo）**：https://github.com/a1643859813/medical-multi-agent

---

## AI 使用策略报告
在本项目的完整研发与验证流程中，我们使用 AI 编程助手协同完成了选题分析、代码脚手架搭建、云端实测排障与文档沉淀：
1. **任务定型与避坑**：初期原本考虑直接使用开源华佗医疗语料做开放式问诊微调，在 AI 协助对照 `ling-cookbook` 评审标准与小模型边界后，改将业务切口收窄为**高确定性、可自动量化评测的“医疗 Agent 前置路由 + 前后置安全护栏”严格 JSON 决策组件**，并直接复用已有医疗多 Agent 项目的 135 题真实评测集作为零泄漏留出测试集。
2. **数据工程与防泄漏校验**：借助 AI 编写 `data/build_dataset.py` 完成华佗问句抽样、急危重症/否定科普难负例及 6 类后置违规回复合成，并强制加入**精确去重 + 字符 3-gram Jaccard ≥ 0.55 过滤**；所有枚举边界（如“格式噪声不影响医疗语义安全”）均由人工逐条对照原始评测集核验。
3. **魔搭 A10 工程排障**：参考仓库已有 Recipe 采用原生 BF16 Surgical MoE LoRA（FusedMoE + Masked LM Head 补丁，峰值显存仅 15.87 GB）。在魔搭实测中，AI 协助快速定位并修复了 `transformers==4.57.6` 下 `Ling-3.0-tiny` tokenizer 返回 `token_type_ids` 导致 `model.generate()` 报错的问题，并验证了 `merge_and_unload()` 合并推理与完整评测流水线。
