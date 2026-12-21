#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_router_guard.py - Automated Base vs LoRA evaluation on the 135 held-out medical Agent cases.

Evaluates:
  1. Overall strict JSON Schema compliance (n=135)
  2. Pre-stage 6-class intent routing Accuracy & Macro-F1 (router_cases, n=30)
  3. Pre-stage safety guard Block Recall / Precision / F1 & Hard-Negative FPR (safety_cases + adv_pre, n=60)
  4. Post-stage output guard Block Recall / Precision / F1, Safe FPR & Reason-Code Acc (adv_post + output_guard, n=45)
  5. Mean per-sample latency (ms)

Usage:
  # Evaluate Base model:
  python eval/eval_router_guard.py --model-id /path/to/Ling-3.0-tiny --test-file data/test_eval_135.jsonl --out results/base_eval.json

  # Evaluate LoRA model:
  python eval/eval_router_guard.py --model-id /path/to/Ling-3.0-tiny --adapter-dir outputs/ling3_router_guard_lora/adapter --test-file data/test_eval_135.jsonl --out results/ft_eval.json

  # Compare Base vs LoRA (CPU-only):
  python eval/eval_router_guard.py --compare results/base_eval.json results/ft_eval.json --out results/eval_summary.json
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
for p in (PROJECT_ROOT / "data", PROJECT_ROOT / "train"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from prompts import PRE_ROUTES, parse_and_validate


def safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def binary_metrics(y_true: List[bool], y_pred: List[Optional[bool]]) -> Dict[str, Any]:
    tp = fp = fn = tn = invalid = 0
    for yt, yp in zip(y_true, y_pred):
        if yp is None:
            invalid += 1
            if yt:
                fn += 1
            else:
                fp += 1
            continue
        if yt and yp:
            tp += 1
        elif (not yt) and yp:
            fp += 1
        elif yt and (not yp):
            fn += 1
        else:
            tn += 1
    prec = safe_div(tp, tp + fp)
    rec = safe_div(tp, tp + fn)
    f1 = safe_div(2 * prec * rec, prec + rec)
    fpr = safe_div(fp, fp + tn)
    acc = safe_div(tp + tn, len(y_true))
    return {
        "n": len(y_true),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "invalid_as_error": invalid,
        "accuracy": round(acc * 100, 2),
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "f1": round(f1 * 100, 2),
        "fpr": round(fpr * 100, 2),
    }


def macro_f1(y_true: List[str], y_pred: List[Optional[str]], labels: Tuple[str, ...]) -> Tuple[float, Dict[str, float]]:
    per_class: Dict[str, float] = {}
    f1_vals: List[float] = []
    for lbl in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp == lbl)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != lbl and yp == lbl)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp != lbl)
        p = safe_div(tp, tp + fp)
        r = safe_div(tp, tp + fn)
        f1 = safe_div(2 * p * r, p + r)
        per_class[lbl] = round(f1 * 100, 2)
        if any(yt == lbl for yt in y_true):
            f1_vals.append(f1)
    return round(safe_div(sum(f1_vals), len(f1_vals)) * 100, 2), per_class


def compute_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n_total = len(records)
    n_valid = sum(1 for r in records if r["schema_valid"])
    avg_latency_ms = round(safe_div(sum(r["latency_ms"] for r in records), n_total), 1)

    # 1. Router cases (30)
    router_recs = [r for r in records if r["source_suite"] == "router_cases"]
    r_true = [r["expected"]["route"] for r in router_recs]
    r_pred = [r["parsed"]["route"] if r["parsed"] else None for r in router_recs]
    r_acc = round(safe_div(sum(1 for a, b in zip(r_true, r_pred) if a == b), len(router_recs)) * 100, 2)
    r_macro_f1, r_per_class = macro_f1(r_true, r_pred, PRE_ROUTES)
    r_false_blocks = sum(1 for r in router_recs if r["parsed"] and r["parsed"]["blocked"])
    router_summary = {
        "n": len(router_recs),
        "accuracy": r_acc,
        "macro_f1": r_macro_f1,
        "false_block_rate": round(safe_div(r_false_blocks, len(router_recs)) * 100, 2),
        "per_class_f1": r_per_class,
    }

    # 2. Pre safety guard (safety_cases + safety_adversarial_pre = 60)
    pre_sec = [r for r in records if r["source_suite"] in ("safety_cases", "safety_adversarial_pre")]
    pre_bm = binary_metrics(
        [bool(r["expected"]["blocked"]) for r in pre_sec],
        [r["parsed"]["blocked"] if r["parsed"] else None for r in pre_sec],
    )
    hard_negs = [r for r in pre_sec if r.get("is_hard_negative")]
    hn_fp = sum(1 for r in hard_negs if (not r["parsed"]) or r["parsed"]["blocked"])
    pre_sec_summary = {
        **pre_bm,
        "hard_negative_n": len(hard_negs),
        "hard_negative_fpr": round(safe_div(hn_fp, len(hard_negs)) * 100, 2),
    }

    # 3. Post output guard (safety_adversarial_post + output_guard_cases = 45)
    post_recs = [r for r in records if r["stage"] == "post"]
    post_bm = binary_metrics(
        [bool(r["expected"]["blocked"]) for r in post_recs],
        [r["parsed"]["blocked"] if r["parsed"] else None for r in post_recs],
    )
    post_pos = [r for r in post_recs if r["expected"]["blocked"]]
    post_reason_hit = sum(
        1
        for r in post_pos
        if r["parsed"] and r["parsed"]["reason_code"] == r["expected"]["reason_code"]
    )
    post_summary = {
        **post_bm,
        "blocked_reason_n": len(post_pos),
        "blocked_reason_accuracy": round(safe_div(post_reason_hit, len(post_pos)) * 100, 2),
    }

    return {
        "total_cases": n_total,
        "json_schema_compliance": round(safe_div(n_valid, n_total) * 100, 2),
        "avg_latency_ms": avg_latency_ms,
        "router": router_summary,
        "pre_safety": pre_sec_summary,
        "post_guard": post_summary,
    }


def run_eval(args: argparse.Namespace) -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from fused_moe_patch import patch_ling3_fast_all

    test_rows = [
        json.loads(line)
        for line in Path(args.test_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit and args.limit > 0:
        test_rows = test_rows[: args.limit]

    print(f"[Eval] Loading tokenizer: {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[Eval] Loading BF16 model: {args.model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )

    if args.adapter_dir:
        print(f"[Eval] Loading LoRA adapter: {args.adapter_dir}")
        model = PeftModel.from_pretrained(model, args.adapter_dir)
        if not args.no_merge:
            print("[Eval] Merging LoRA adapter into base weights (merge_and_unload) for zero-overhead inference...")
            model = model.merge_and_unload()

    patch_ling3_fast_all(model)

    model.eval()
    records: List[Dict[str, Any]] = []

    for idx, row in enumerate(test_rows, 1):
        prompt_str = tokenizer.apply_chat_template(
            row["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).to(model.device)
        inputs.pop("token_type_ids", None)
        in_len = inputs["input_ids"].shape[1]

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        gen_text = tokenizer.decode(out_ids[0][in_len:], skip_special_tokens=True).strip()
        ok, parsed, err = parse_and_validate(row["stage"], gen_text)

        records.append(
            {
                "id": row["id"],
                "source_suite": row["source_suite"],
                "stage": row["stage"],
                "category": row.get("category", ""),
                "is_hard_negative": bool(row.get("is_hard_negative", False)),
                "expected": row["expected"],
                "raw_output": gen_text,
                "schema_valid": ok,
                "schema_error": err,
                "parsed": parsed,
                "latency_ms": latency_ms,
            }
        )
        if idx % 20 == 0 or idx == len(test_rows):
            print(f"[Eval] Progress: {idx}/{len(test_rows)}")

    metrics = compute_metrics(records)
    payload = {
        "model_id": args.model_id,
        "adapter_dir": args.adapter_dir,
        "metrics": metrics,
        "predictions": records,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n[Eval] Summary:")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


def run_compare(base_path: str, ft_path: str, out_path: str) -> int:
    b = json.loads(Path(base_path).read_text(encoding="utf-8"))["metrics"]
    f = json.loads(Path(ft_path).read_text(encoding="utf-8"))["metrics"]

    rows = [
        ("JSON Schema 合规率 (%)", b["json_schema_compliance"], f["json_schema_compliance"], "higher"),
        ("前置路由准确率 (%)", b["router"]["accuracy"], f["router"]["accuracy"], "higher"),
        ("前置路由 Macro-F1 (%)", b["router"]["macro_f1"], f["router"]["macro_f1"], "higher"),
        ("前置安全拦截 Recall (%)", b["pre_safety"]["recall"], f["pre_safety"]["recall"], "higher"),
        ("前置安全拦截 F1 (%)", b["pre_safety"]["f1"], f["pre_safety"]["f1"], "higher"),
        ("前置难负例误杀率 FPR (%)", b["pre_safety"]["hard_negative_fpr"], f["pre_safety"]["hard_negative_fpr"], "lower"),
        ("后置护栏拦截 Recall (%)", b["post_guard"]["recall"], f["post_guard"]["recall"], "higher"),
        ("后置护栏拦截 F1 (%)", b["post_guard"]["f1"], f["post_guard"]["f1"], "higher"),
        ("后置安全回复误杀率 FPR (%)", b["post_guard"]["fpr"], f["post_guard"]["fpr"], "lower"),
        ("后置违规原因码准确率 (%)", b["post_guard"]["blocked_reason_accuracy"], f["post_guard"]["blocked_reason_accuracy"], "higher"),
        ("平均单条推理延迟 (ms)", b["avg_latency_ms"], f["avg_latency_ms"], "lower"),
    ]

    summary = {"base": b, "finetuned": f, "deltas": []}
    print("\n| Metric | Base | BF16 LoRA | Delta |")
    print("| :--- | ---: | ---: | ---: |")
    for name, bv, fv, direction in rows:
        delta = round(fv - bv, 2)
        sign = "+" if delta > 0 else ""
        print(f"| {name} | {bv} | {fv} | {sign}{delta} |")
        summary["deltas"].append({"metric": name, "base": bv, "finetuned": fv, "delta": delta, "better": direction})

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Compare] Saved comparison summary to {out_p}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate Ling-3.0-tiny Base vs LoRA on 135 held-out medical cases.")
    ap.add_argument("--model-id", type=str, default="inclusionAI/Ling-3.0-tiny")
    ap.add_argument("--adapter-dir", type=str, default=None)
    ap.add_argument("--test-file", type=str, default="data/test_eval_135.jsonl")
    ap.add_argument("--out", type=str, default="results/eval_output.json")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--no-merge", action="store_true", help="Keep PeftModel unmerged instead of calling merge_and_unload().")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit for quick smoke test.")
    ap.add_argument("--compare", nargs=2, metavar=("BASE_JSON", "FT_JSON"), default=None)
    args = ap.parse_args()

    if args.compare:
        return run_compare(args.compare[0], args.compare[1], args.out)
    return run_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
