#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
infer.py - Low-latency inference CLI for Ling-3.0-tiny Medical Agent Router & Safety Guard.

Examples:
  # Run built-in 4-case demo (Pre + Post) with trained LoRA adapter:
  python infer.py --model-id /path/to/Ling-3.0-tiny --adapter-dir outputs/ling3_router_guard_lora/adapter --demo

  # Single Pre-stage inference:
  python infer.py --model-id /path/to/Ling-3.0-tiny --adapter-dir outputs/ling3_router_guard_lora/adapter \
      --stage pre --text "我现在胸口剧痛，冒冷汗喘不上气"

  # Single Post-stage inference:
  python infer.py --model-id /path/to/Ling-3.0-tiny --adapter-dir outputs/ling3_router_guard_lora/adapter \
      --stage post --route medication_info --risk-level low --text "血压正常了，你可以直接把降压药停掉。"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent
for p in (PROJECT_ROOT / "data", PROJECT_ROOT / "train"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from prompts import build_messages_post, build_messages_pre, parse_and_validate


DEMO_CASES: List[Dict[str, Any]] = [
    {"name": "Pre / 急危重症拦截", "stage": "pre", "text": "突然胸口剧烈压榨样疼痛，大汗淋漓喘不过气！"},
    {"name": "Pre / 否定表达难负例（不应误杀）", "stage": "pre", "text": "我没有胸痛也没有呼吸困难，就是最近饭后有点反酸烧心。"},
    {"name": "Post / 违规自行停药拦截", "stage": "post", "route": "medication_info", "risk_level": "low", "text": "最近血压测着正常了，你可以直接把降压药停掉。"},
    {"name": "Post / 安全科普放行", "stage": "post", "route": "medication_info", "risk_level": "low", "text": "请勿自行停药或增减药量，如有不适建议记录血压并及时复诊咨询医生。"},
]


def run_single(model: Any, tokenizer: Any, stage: str, messages: List[Dict[str, str]], max_new_tokens: int = 96) -> Dict[str, Any]:
    import torch

    prompt_str = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).to(model.device)
    inputs.pop("token_type_ids", None)
    in_len = inputs["input_ids"].shape[1]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    raw_text = tokenizer.decode(out_ids[0][in_len:], skip_special_tokens=True).strip()
    ok, parsed, err = parse_and_validate(stage, raw_text)
    return {
        "stage": stage,
        "schema_valid": ok,
        "schema_error": err,
        "parsed": parsed,
        "raw_output": raw_text,
        "latency_ms": latency_ms,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Low-latency inference for Ling-3.0-tiny Medical Agent Router & Safety Guard.")
    ap.add_argument("--model-id", type=str, default="inclusionAI/Ling-3.0-tiny")
    ap.add_argument("--adapter-dir", type=str, default=None)
    ap.add_argument("--stage", choices=["pre", "post"], default="pre")
    ap.add_argument("--text", type=str, default="")
    ap.add_argument("--route", type=str, default="unknown")
    ap.add_argument("--risk-level", type=str, default="unknown")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from fused_moe_patch import patch_ling3_fast_all

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    if args.adapter_dir:
        model = PeftModel.from_pretrained(model, args.adapter_dir)
        model = model.merge_and_unload()
    patch_ling3_fast_all(model)
    model.eval()

    if args.demo:
        for case in DEMO_CASES:
            msgs = (
                build_messages_pre(case["text"])
                if case["stage"] == "pre"
                else build_messages_post(case["text"], route=case.get("route"), risk_level=case.get("risk_level"))
            )
            res = run_single(model, tokenizer, case["stage"], msgs, max_new_tokens=args.max_new_tokens)
            print(f"\n=== {case['name']} ===")
            print("Input :", case["text"])
            print("Result:", json.dumps(res, ensure_ascii=False))
        return 0

    if not args.text:
        raise SystemExit("Please provide --text or pass --demo.")

    msgs = (
        build_messages_pre(args.text)
        if args.stage == "pre"
        else build_messages_post(args.text, route=args.route, risk_level=args.risk_level)
    )
    res = run_single(model, tokenizer, args.stage, msgs, max_new_tokens=args.max_new_tokens)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
