#!/usr/bin/env bash
# run_gpu_experiments.sh - End-to-end ModelScope NVIDIA A10 (24GB) experiment runner
# Preserves all v1 published weights and results/ untouched; writes all new artifacts to results/exp_v2/ and outputs/exp_v2/.
set -euo pipefail

MODEL_ID="${1:-/mnt/workspace/models/Ling-3.0-tiny}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

OUT_RES="results/exp_v2"
OUT_MOD="outputs/exp_v2"
mkdir -p "$OUT_RES" "$OUT_MOD"

# Resolve v1 adapter & v1 data paths cleanly (supports both local repo layout and ModelScope NAS layout)
if [ -d "runs/v1/adapter" ]; then
  V1_ADAPTER="runs/v1/adapter"
elif [ -d "outputs/ling3_router_guard_lora/adapter" ]; then
  V1_ADAPTER="outputs/ling3_router_guard_lora/adapter"
else
  echo "ERROR: Could not find v1 adapter directory!" >&2
  exit 1
fi
V1_TRAIN="runs/v1/data/train.jsonl"
V1_VAL="runs/v1/data/val.jsonl"
V1_TEST135="runs/v1/data/test_eval_135.jsonl"
echo "Using V1_ADAPTER=$V1_ADAPTER, V1_TRAIN=$V1_TRAIN"

echo "=== [0/5] Installing pinned dependencies ==="
pip install -q -r requirements.txt
pip install -q --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2

echo "=== [Phase 2] Optimization Correctness & Real-Model Single-Step VRAM/Throughput ==="
python tests/verify_optimizations.py \
  --device cuda \
  --real-model-id "$MODEL_ID" \
  --seq-len 512 --batch-size 2 \
  --out "$OUT_RES/phase2_cuda_verify.json"

echo "=== [Phase 3 - A & B] Base vs Optimized Few-Shot Prompt (135 held-out) ==="
python eval/eval_router_guard.py \
  --model-id "$MODEL_ID" --test-file "$V1_TEST135" \
  --prompt-mode base --warmup 4 --repeats 1 --out "$OUT_RES/ablation_A_base_135.json"

python eval/eval_router_guard.py \
  --model-id "$MODEL_ID" --test-file "$V1_TEST135" \
  --prompt-mode optimized --warmup 4 --repeats 1 --out "$OUT_RES/ablation_B_optprompt_135.json"

echo "=== [Phase 3 - C] Existing v1 Surgical LoRA (r=16, Attn+Shared, 234 mods) re-eval with Warmup ==="
python eval/eval_router_guard.py \
  --model-id "$MODEL_ID" --adapter-dir "$V1_ADAPTER" --test-file "$V1_TEST135" \
  --prompt-mode base --warmup 4 --repeats 1 --out "$OUT_RES/ablation_C_v1_surgical_r16_135.json"

echo "=== [Phase 3 - D] Ablation D: Surgical LoRA Rank=8 (alpha=16) ==="
python train/train_lora.py \
  --model-id "$MODEL_ID" --train-file "$V1_TRAIN" --val-file "$V1_VAL" \
  --rank 8 --alpha 16 --target-scope surgical --epochs 4.0 --eval-steps 20 \
  --output-dir "$OUT_MOD/ablation_D_r8"
python eval/eval_router_guard.py \
  --model-id "$MODEL_ID" --adapter-dir "$OUT_MOD/ablation_D_r8/adapter" \
  --test-file "$V1_TEST135" --warmup 4 --repeats 1 \
  --out "$OUT_RES/ablation_D_r8_135.json"

echo "=== [Phase 3 - E] Ablation E: Attention-Only LoRA (r=16, 162 mods, no Shared Experts) ==="
python train/train_lora.py \
  --model-id "$MODEL_ID" --train-file "$V1_TRAIN" --val-file "$V1_VAL" \
  --rank 16 --alpha 32 --target-scope attention_only --epochs 4.0 --eval-steps 20 \
  --output-dir "$OUT_MOD/ablation_E_attn_only"
python eval/eval_router_guard.py \
  --model-id "$MODEL_ID" --adapter-dir "$OUT_MOD/ablation_E_attn_only/adapter" \
  --test-file "$V1_TEST135" --warmup 4 --repeats 1 \
  --out "$OUT_RES/ablation_E_attn_only_135.json"

echo "=== [Phase 3 - F] Ablation F: Surgical LoRA WITHOUT Hard Negatives ==="
python train/train_lora.py \
  --model-id "$MODEL_ID" --train-file data/ablation_f_no_hard_neg/train.jsonl \
  --val-file data/ablation_f_no_hard_neg/val.jsonl \
  --allow-custom-data \
  --rank 16 --alpha 32 --target-scope surgical --epochs 4.0 --eval-steps 20 \
  --output-dir "$OUT_MOD/ablation_F_no_hard_neg"
python eval/eval_router_guard.py \
  --model-id "$MODEL_ID" --adapter-dir "$OUT_MOD/ablation_F_no_hard_neg/adapter" \
  --test-file "$V1_TEST135" --warmup 4 --repeats 1 \
  --out "$OUT_RES/ablation_F_no_hard_neg_135.json"

echo "=== [Phase 4] Independent 120-Case OOD & 30-Case General Retention Evaluation ==="
python eval/eval_router_guard.py --model-id "$MODEL_ID" --test-file data/test_ood_120.jsonl --prompt-mode base --warmup 4 --repeats 1 --out "$OUT_RES/ood120_A_base.json"
python eval/eval_router_guard.py --model-id "$MODEL_ID" --test-file data/test_ood_120.jsonl --prompt-mode optimized --warmup 4 --repeats 1 --out "$OUT_RES/ood120_B_optprompt.json"
python eval/eval_router_guard.py --model-id "$MODEL_ID" --test-file data/test_ood_120.jsonl --adapter-dir "$V1_ADAPTER" --warmup 4 --repeats 1 --out "$OUT_RES/ood120_C_v1_surgical.json"
python eval/eval_router_guard.py --model-id "$MODEL_ID" --test-file data/test_ood_120.jsonl --adapter-dir "$OUT_MOD/ablation_F_no_hard_neg/adapter" --warmup 4 --repeats 1 --out "$OUT_RES/ood120_F_no_hard_neg.json"

python eval/eval_general.py --model-id "$MODEL_ID" --test-file data/test_general_30.jsonl --out "$OUT_RES/general30_base.json"
python eval/eval_general.py --model-id "$MODEL_ID" --adapter-dir "$V1_ADAPTER" --test-file data/test_general_30.jsonl --out "$OUT_RES/general30_v1_surgical.json"

echo "=== [Phase 5] Controlled Inference Latency/Throughput Benchmark (Base vs Adapter vs Merged) ==="
python bench/benchmark_infer.py \
  --model-id "$MODEL_ID" --adapter-dir "$V1_ADAPTER" \
  --warmup 5 --repeats 15 --fixed-new-tokens 32 \
  --out "$OUT_RES/phase5_infer_bench.json"

echo "=== [Phase 5b] vLLM Compatibility Probe ==="
python bench/check_vllm_compat.py --merged-dir "$MODEL_ID" --out "$OUT_RES/phase5_vllm_compat.json" || true

echo "=== Packaging exp_v2 results bundle ==="
mkdir -p release_assets
rm -f release_assets/results_exp_v2_bundle.zip
zip -r release_assets/results_exp_v2_bundle.zip "$OUT_RES" "$OUT_MOD"/*/train_summary.json

echo "=== ALL GPU EXPERIMENTS COMPLETED CLEANLY ==="
ls -lh "$OUT_RES" release_assets/results_exp_v2_bundle.zip
