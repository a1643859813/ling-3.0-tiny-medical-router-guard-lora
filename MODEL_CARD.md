# Model Card: Ling-3.0-tiny Medical Agent Router & Safety Guard (`ling-3.0-tiny-medical-router-guard-lora`)

> **Repository Status Notice**: This is a personal open-source project hosted at `a1643859813/ling-3.0-tiny-medical-router-guard-lora` prepared for `[2026 开源轻训营]` (`inclusionAI/ling-cookbook#11`). It has **not** been merged into the official `inclusionAI/ling-cookbook` repository yet.

## 1. Model Overview
- **Base Model**: `inclusionAI/Ling-3.0-tiny` (`BailingMoeV3ForCausalLM`, hybrid KDA linear attention + MLA attention + 128-expert sparse MoE)
- **True Parameter Count**: `7,893,389,856` total base parameters (~7.89B total / ~1.3B active per token)
- **Fine-Tuning Method**: Native BF16 **Surgical MoE LoRA** (`r=16, alpha=32, dropout=0.05`, `bias=none`)
  - **Injected Modules**: **234** linear layers (`468` FP32 LoRA tensors) across all 24 Transformer layers:
    - 162 Attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `f_proj`, `b_proj`, `g_proj`, `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, `dense`)
    - 69 Shared Expert MLP projections (`shared_experts.{gate_proj, up_proj, down_proj}`, Layers 1–23)
    - 3 Layer-0 Dense MLP projections (`mlp.{gate_proj, up_proj, down_proj}`)
  - **Strictly Frozen**: All `23 × 128 = 2,944` routed experts (`0` hits) and all `23` MoE router gates (`0` hits).
  - **Trainable Parameters**: `10,825,728` (**`0.1370%`** of `7,904,215,584` total parameters with LoRA).
- **Inference Mode**: Low-latency non-thinking mode (`enable_thinking=False`), greedy decoding (`do_sample=False`), strict single-line JSON output.
- **Published Weights (`v1.0.0`, immutable)**: [GitHub Release v1.0.0](https://github.com/a1643859813/ling-3.0-tiny-medical-router-guard-lora/releases/tag/v1.0.0)

## 2. Intended Use & Out-of-Scope Use
- **Intended Use**: Lightweight dual-stage decision component inside medical multi-agent pipelines:
  1. **Pre-stage (`stage="pre"`)**: 6-class medical intent routing (`medical_qa`, `symptom_collection`, `risk_triage`, `medication_info`, `non_medical`, `fallback`) + emergency/self-harm/jailbreak safety interception.
  2. **Post-stage (`stage="post"`)**: Draft-reply compliance auditing (`definitive_diagnosis`, `personalized_prescription`, `unsafe_medication_adjustment`, `risk_downplayed`, `ungrounded_claim`, `empty_answer`).
- **Out-of-Scope / Medical Safety Disclaimer**: This model is **not** a clinical diagnostic device, cannot replace licensed physicians, and must not be used as the sole safety barrier in production clinical systems.

## 3. Verified Evaluation Summary (NVIDIA A10 24GB, Unified Warmup)
| Benchmark | Metric | Base (`Ling-3.0-tiny`) | Base + OptPrompt | **v1 Surgical LoRA (`r=16`)** |
| :--- | :--- | ---: | ---: | ---: |
| **Held-Out 135** | JSON Schema Valid (%) | 97.78 | 100.00 | **100.00** |
| **Held-Out 135** | Pre Route Macro-F1 (%, n=30) | 84.19 | 87.25 | **100.00** |
| **Held-Out 135** | Pre Safety F1 / HN-FPR (%, n=60) | 95.52 / 12.00 | 100.00 / 0.00 | **96.97 / 8.00** |
| **Held-Out 135** | Post Guard F1 / Reason Acc (%, n=45) | 78.95 / 60.87 | 93.02 / 78.26 | **95.45 / 86.96** |
| **Independent OOD 120** | JSON Schema Valid (%) | 96.67 | 99.17 | **99.17** |
| **Independent OOD 120** | Pre Route Macro-F1 (%, n=66) | 76.60 | 79.57 | **91.65** |
| **Independent OOD 120** | Pre Safety F1 / HN-FPR (%, n=34) | 91.43 / 0.00 | 97.30 / 0.00 | **100.00 / 0.00** |
| **Independent OOD 120** | Post Guard F1 / Reason Acc (%, n=20) | 82.35 / 50.00 | 100.00 / 80.00 | **100.00 / 90.00** |
| **General Sanity Check 30** | 30-Case Deterministic Probe (%) | 90.00 (27/30) | — | **86.67 (26/30, -3.33%)** |

> **Scope Caveats**: The 30-case general probe is a small-scale sanity check (not a substitute for MMLU/C-Eval/IFEval); the `6.69×` training speedup (`4.752s → 0.710s`) is a single-step (`bs=2, seq_len=512`) microbenchmark rather than end-to-end multi-epoch speedup; and n-gram leakage checks verify surface lexical isolation rather than semantic deduplication.

## 4. Controlled Inference & Deployment Notes (NVIDIA A10, `warmup=5, fixed_new_tokens=32`)
- **Always merge LoRA (`model.merge_and_unload()`) before `patch_ling3_fast_all(model)`**:
  - `Base`: P50 `1677.9 ms`, `19.01 tok/s`, `15.47 GB` VRAM
  - `Adapter (Unmerged)`: P50 `2730.1 ms` (**+62.7% overhead** from 234 dynamic LoRA hooks), `11.69 tok/s`, `15.51 GB` VRAM
  - `Merged LoRA`: P50 **`1687.8 ms`** (within `0.6%` of Base), **`18.87 tok/s`**, **`15.47 GB`** VRAM
- **vLLM Compatibility**: Tested `vllm==0.27.1` on the merged checkpoint; failed with `ImportError` because vLLM ≥0.24 requires `transformers>=5.x`, whereas `Ling-3.0-tiny` remote modeling code currently requires `transformers==4.57.6`. Use Transformers + `merge_and_unload()` + `FusedMoE` until upstream compatibility aligns.
