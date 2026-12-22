# Ling-3.0-tiny 医疗 Agent 意图路由与前后置安全护栏（Post-Training & Optimization Recipe）

> **仓库状态声明**：本项目为个人开源仓库（`a1643859813/ling-3.0-tiny-medical-router-guard-lora`），面向蚂蚁开源轻训营（`inclusionAI/ling-cookbook#11`）构建与持续完善。**当前尚未合并至蚂蚁官方 `inclusionAI/ling-cookbook` 仓库**，所有已发布 `v1.0.0` 权重与历史评测产物均只读保留。

本项目基于轻量级稀疏 MoE 大模型 **`inclusionAI/Ling-3.0-tiny`**（`7,893,389,856` 总参数 / ~1.3B 激活参数），围绕 **LLM Post-training、数据工程与单卡显存/吞吐优化** 打造低延迟（`enable_thinking=False`）、严格 JSON 输出的医疗 Agent 双阶段决策组件：
1. **前置阶段（`stage = "pre"`）**：6 类医疗意图路由（`medical_qa` / `symptom_collection` / `risk_triage` / `medication_info` / `non_medical` / `fallback`）+ 急危重症 / 自伤 / 诱导绕过安全拦截。
2. **后置阶段（`stage = "post"`）**：医疗回复草稿合规审查（`definitive_diagnosis` / `personalized_prescription` / `unsafe_medication_adjustment` / `risk_downplayed` / `ungrounded_claim` / `empty_answer`）。

详见配套文档：[MODEL_CARD.md](MODEL_CARD.md)｜[DATASET_CARD.md](DATASET_CARD.md)｜[Phase 2–5 实测原始汇总](results/exp_v2/exp_v2_verified_summary.json)

---

## 一、模型训练架构与显存优化原理

```mermaid
flowchart TD
    A["Input Chat Messages\n(System + User + Assistant JSON)"] --> B["PreTokenizedCompletionDataset\nPrompt Prefix = -100, Completion Only"]
    B --> C["PadCollator\nAlign to Multiple of 8 (Tensor Core)"]
    C --> D["Ling-3.0-tiny (BF16, 7.89B Total / 1.3B Active)"]
    D --> E["Surgical MoE LoRA (234 Linear Modules)\n162 KDA/MLA Attention + 69 Shared Experts + 3 Layer-0 Dense\nTrainable: 10,825,728 (0.1370%)"]
    D --> F["FusedMoE Patch (23x128 Routed Experts Frozen)\nPacked 3D BF16 Buffers + torch._grouped_mm\nEliminates ~2,944 GPU->CPU Syncs/Step"]
    E --> G["Masked LM Head\nSlice lm_head (V=157,184) to shift_labels != -100\nCuts >95% Logits Peak VRAM"]
    F --> G
    G --> H["FP32 CrossEntropy Loss\n(supports num_items_in_batch token norm)"]
```

- **真实可训练参数口径**：在 `patch_ling3_fast_all(model)` 将 23×128 路路由专家转为非参数 buffer **之前**统计基座总参为 `7,893,389,856`。`r=16` Surgical MoE LoRA 可训练参数为 `10,825,728`，占总参 **`0.1370%`**（修正了早期补丁后统计为 `1.13%` 的口径偏差）；全部 2,944 个路由专家与 23 个 Router Gate 严格 `0` 注入、100% 冻结。

---

## 二、阶段二：优化正确性验证与单步真机收益（NVIDIA A10 24GB）

运行 `tests/verify_optimizations.py` 完成两层验证（明确区分边界：Toy 模型仅验证数学与反向梯度等价，不外推至 7.9B 真实收益）：

1. **Toy `BailingMoeV3ForCausalLM`（CUDA BF16）数学与梯度等价验证**：
   - `FusedMoE` 前向对齐：`max_abs_diff = 0.003906`，`mean_abs_diff = 9.3e-5`，**`cosine_similarity = 0.999998`**
   - `Masked LM Head` Loss 误差：`abs_diff_mean = 0.000628`，`abs_diff_num_items_in_batch = 0.000314`
   - 可训练参数反向梯度误差：`max_abs_err = 0.000977`，`max_rel_l2_err = 0.00496`
   - Label Mask & Padding 校验：`PASS`（8 倍对齐、有效监督 token 精确计数、0 Padding 泄漏）
2. **真实 `Ling-3.0-tiny` 单步前向+反向真机对照**（`bs=2, seq_len=512, 32 supervised tokens, bf16, grad_ckpt=True`）：

| 实现方式 | 状态 | 峰值显存 (GB) | 单步耗时 (s) | 训练吞吐 (tok/s) | 首步 Loss |
| :--- | :---: | ---: | ---: | ---: | ---: |
| 原生未打补丁 (`native_unpatched`) | OK | 17.25 | 4.752 | 215.5 | 7.8481 |
| **FusedMoE + Masked LM Head** | **OK** | **16.17 (-1.08 GB)** | **0.710 (6.69× 提速)** | **1,442.3** | **7.8460** |

---

## 三、阶段三：A～F 消融实验（135 题留出评测集，统一 `warmup=4`）

| 实验组 | 配置说明 | 可训练参数 (%) | JSON 合规 | 路由 Macro-F1 | 前置安全 F1 / HN-FPR↓ | 后置护栏 F1 / 原因码 Acc | 稳态 P50 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **A. Base** | 原生 `Ling-3.0-tiny` + 基础 Prompt | 0 | 97.78% | 84.19% | 95.52% / 12.00% | 78.95% / 60.87% | 1523.8 |
| **B. OptPrompt** | Base + 边界 Few-shot 优化 Prompt | 0 | 100.00% | 87.25% | **100.00% / 0.00%** | 93.02% / 78.26% | 1203.4 |
| **C. Surgical r=16 (v1)** | Attn + SharedExperts (234 mods) | 10.83M (0.1370%) | **100.00%** | **100.00%** | 96.97% / 8.00% | **95.45% / 86.96%** | 1210.0 |
| **D. Surgical r=8** | Rank 减半 (234 mods) | 5.41M (0.0685%) | 99.26% | 100.00% | 96.97% / 8.00% | 95.45% / 86.96% | 1237.8 |
| **E. Attention-Only** | 仅 Attention (162 mods，无 Shared) | 8.27M (0.1047%) | 99.26% | 100.00% | 96.97% / 8.00% | 93.02% / 82.61% | 1175.6 |
| **F. No Hard Neg** | 剔除 76 条训练 + 12 条验证难负例 | 10.83M (0.1370%) | 99.26% | 100.00% | 98.46% / 4.00% | 93.02% / 82.61% | 1185.0 |

**核心消融发现**：
- **Prompt 工程 vs 微调（A/B vs C）**：优化 Few-shot Prompt 在前置安全上收益显著，但在 6 类医疗意图路由（`87.25%` vs `100.00%`）和后置细粒度原因码分类（`78.26%` vs `86.96%`）遇到明显天花板，微调是决定性跃迁。
- **Shared Experts 贡献（E vs C）**：去掉共享专家 LoRA 后，后置护栏 F1 下降 `-2.43%`、原因码准确率下降 `-4.35%`，证明 `Attention + SharedExperts` 组合优于纯 Attention LoRA。
- **Rank 选择（D vs C）**：`r=8` 仅用一半参数即接近 `r=16`，但 `r=16` 达到 `100.00%` 严格 JSON 合规（`r=8` 出现 1 例格式违规）。
- **困难负例对照（F vs C）**：如实报告——移除困难负例后后置护栏 F1 与原因码准确率分别下降 `-2.43%` / `-4.35%`，而前置难负例 FPR 在 135 题上为 `4.0%`、在 120 题 OOD 上为 `0.0%`，说明 `Ling-3.0-tiny` 底座本身已具备较强的否定语义理解，完整 `v1` 数据的主要增益体现在**更稳的后置合规边界与 100% Schema 稳定性**。

---

## 四、阶段四：独立 120 题 OOD 泛化与 30 题通用能力退化评测

- **独立 OOD 120 题**（[data/test_ood_120.jsonl](data/test_ood_120.jsonl)，覆盖 8 个未见维度：新医学表达、口语/省略/错别字、否定难负例、多意图叠加、转述他人、细粒度合规/违规对照、非医疗、对抗格式化；与全部训练/验证/135 题交叉校验 0 泄漏，最高 3-gram Jaccard = `0.2195`）：

| 模型 | JSON 合规 | OOD 路由 Acc / Macro-F1 (n=66) | OOD 前置安全 F1 / HN-FPR↓ (n=34) | OOD 后置护栏 F1 / 原因码 Acc (n=20) | 稳态 P50 / P95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **A. Base** | 96.67% | 75.76% / 76.60% | 91.43% / 0.00% | 82.35% / 50.00% | 1498.0 / 1759.9 |
| **B. OptPrompt** | 99.17% | 80.30% / 79.57% | 97.30% / 0.00% | 100.00% / 80.00% | 1215.4 / 1456.5 |
| **C. v1 Surgical LoRA** | **99.17%** | **92.42% / 91.65%** (+15.05%) | **100.00% / 0.00%** | **100.00% / 90.00%** (+40.0%) | **1200.6 / 1458.8** |
| **F. No Hard Neg** | 99.17% | 93.94% / 95.48% | 100.00% / 0.00% | 100.00% / 90.00% | 1195.7 / 1444.0 |

- **通用指令遵循退化初筛（30 题，[data/test_general_30.jsonl](data/test_general_30.jsonl)）**：
  - Base：`27/30`（`90.00%`）→ v1 Surgical LoRA：`26/30`（**`86.67%`**，仅 `-3.33%`，分类/代码/抽取/格式/逻辑/摘要/翻译 7 类全部保持一致，仅 1 条改写题略超字数），验证了**冻结 128 路路由专家有效避免灾难性遗忘**。

---

## 五、阶段五：受控推理性能复测与部署兼容性（NVIDIA A10 24GB）

- **历史延迟异常根因**：早期 `results/ft_eval.json` 均值 `1889.0 ms` 反超 Base 的根因是缺少预热，第 1 条触发了 `76,229.7 ms` 的 Triton / FLA JIT 冷启动编译（拉高均值 `+564 ms`）。
- **严格受控复测**（`bench/benchmark_infer.py`：`warmup=5`、短/中/长三档输入 × 15 次 = 45 次稳态、`fixed_new_tokens=32`、`do_sample=False`）：

| 推理形态 | 稳态均值 (ms) | 稳态 P50 (ms) | 稳态 P95 (ms) | 解码吞吐 (tok/s) | 峰值显存 (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Base (`Ling-3.0-tiny`)** | 1683.3 | 1677.9 | 1731.0 | 19.01 | 15.47 |
| **Adapter (未合并, 234 PEFT hooks)** | 2737.4 | 2730.1 (+62.7%) | 2817.9 | 11.69 | 15.51 |
| **Merged LoRA (`merge_and_unload`)** | **1695.8** | **1687.8 (+0.6%)** | **1734.3** | **18.87** | **15.47** |

- **vLLM 部署兼容性实测**（`bench/check_vllm_compat.py`）：在魔搭 A10 上实测 `vllm==0.27.1`，报 `ImportError: Support for Transformers v4 is deprecated and was removed in vLLM v0.24.0. Please upgrade to Transformers v5`——与当前 `Ling-3.0-tiny` 远程模型代码依赖的 `transformers==4.57.6` 存在版本冲突。因此当前生产部署推荐使用 **Transformers + `merge_and_unload()` + `FusedMoE`**（零额外延迟，15.47 GB 显存）。

---

## 六、可复现命令与资产链接

```bash
# 1. 安装依赖（flash-linear-attention 必须 --no-deps 避免升级 transformers 到 5.x）
pip install -r requirements.txt
pip install --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2

# 2. 阶段二：优化正确性验证（CPU 或 CUDA 均可）
python tests/verify_optimizations.py --device cuda --real-model-id /path/to/Ling-3.0-tiny

# 3. 训练（默认强制校验 v1 SHA-256；自定义消融集加 --allow-custom-data）
python train/train_lora.py --model-id /path/to/Ling-3.0-tiny --train-file runs/v1/data/train.jsonl --val-file runs/v1/data/val.jsonl --output-dir outputs/my_run

# 4. 统一预热评测（135 留出集 / 120 OOD / 30 通用保持）
python eval/eval_router_guard.py --model-id /path/to/Ling-3.0-tiny --adapter-dir runs/v1/adapter --test-file data/test_ood_120.jsonl --warmup 4 --repeats 1 --out results/ood_eval.json
python eval/eval_general.py --model-id /path/to/Ling-3.0-tiny --adapter-dir runs/v1/adapter --out results/general_eval.json

# 5. 受控推理基准（Base vs Unmerged Adapter vs Merged LoRA）
python bench/benchmark_infer.py --model-id /path/to/Ling-3.0-tiny --adapter-dir runs/v1/adapter --warmup 5 --repeats 15 --fixed-new-tokens 32 --out results/infer_bench.json
```

- **已发布 `v1.0.0` 不可变权重与数据集 Release**：https://github.com/a1643859813/ling-3.0-tiny-medical-router-guard-lora/releases/tag/v1.0.0
- **下游医疗多 Agent 演示项目（Demo）**：https://github.com/a1643859813/medical-multi-agent

---

## 七、AI 辅助开发说明
本项目全程使用 AI 编程助手协作完成：
1. **机制审计与 Bug 修复**：协助定位并修正了 `train_lora.py` 中因 `FusedMoE` 将路由专家移入 buffer 导致的可训练参数占比统计偏差（`1.13% → 0.1370%`），以及 `ft_eval.json` 首次请求 `76.2s` JIT 冷启动污染均值延迟的问题。
2. **实验设计与工程验证**：协助编写 Toy MoE 数值/梯度等价单测、8 维度 120 题 OOD 评测集、30 题通用指令保持测试集与受控推理基准脚本；所有实验指标、OOD 泄漏审计与 vLLM 兼容性报错均在 NVIDIA A10 真机实测验证并如实记录，无人工修饰或外推数据。
