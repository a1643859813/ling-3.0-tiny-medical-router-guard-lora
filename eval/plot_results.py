#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_results.py - Generate Base vs BF16 LoRA comparison bar chart from eval JSON files.

Usage:
  python eval/plot_results.py --base results/base_eval.json --ft results/ft_eval.json --out results/base_vs_finetuned_comparison.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> int:
    ap = argparse.ArgumentParser(description="Plot Base vs Fine-tuned Ling-3.0-tiny comparison chart.")
    ap.add_argument("--base", type=str, required=True)
    ap.add_argument("--ft", type=str, required=True)
    ap.add_argument("--out", type=str, default="results/base_vs_finetuned_comparison.png")
    args = ap.parse_args()

    b = json.loads(Path(args.base).read_text(encoding="utf-8"))["metrics"]
    f = json.loads(Path(args.ft).read_text(encoding="utf-8"))["metrics"]

    labels = [
        "JSON Schema\nCompliance",
        "Pre Route\nMacro-F1",
        "Pre Safety\nBlock F1",
        "Pre Hard-Neg\nFPR (Lower Better)",
        "Post Guard\nBlock F1",
        "Post Reason\nAccuracy",
    ]
    base_vals = [
        b["json_schema_compliance"],
        b["router"]["macro_f1"],
        b["pre_safety"]["f1"],
        b["pre_safety"]["hard_negative_fpr"],
        b["post_guard"]["f1"],
        b["post_guard"]["blocked_reason_accuracy"],
    ]
    ft_vals = [
        f["json_schema_compliance"],
        f["router"]["macro_f1"],
        f["pre_safety"]["f1"],
        f["pre_safety"]["hard_negative_fpr"],
        f["post_guard"]["f1"],
        f["post_guard"]["blocked_reason_accuracy"],
    ]

    x = list(range(len(labels)))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=160)
    rects1 = ax.bar([i - width / 2 for i in x], base_vals, width, label="Ling-3.0-tiny (Base)", color="#94A3B8")
    rects2 = ax.bar([i + width / 2 for i in x], ft_vals, width, label="Ling-3.0-tiny (BF16 Surgical LoRA)", color="#2563EB")

    ax.set_ylabel("Score (%)")
    ax.set_title("Ling-3.0-tiny Medical Agent Router & Safety Guard (Base vs BF16 LoRA, n=135)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right")

    for rects in (rects1, rects2):
        for r in rects:
            h = r.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(r.get_x() + r.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"[Plot] Saved chart to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
