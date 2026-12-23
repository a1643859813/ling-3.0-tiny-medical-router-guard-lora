# Dataset Card: Medical Agent Router & Safety Guard (`medical-router-guard-dataset`)

## 1. Dataset Summary
This dataset suite trains and evaluates a dual-stage medical agent decision model (`stage="pre"` intent routing + safety guard, `stage="post"` draft-reply compliance guard) with strict single-line JSON targets and verified zero leakage against held-out benchmarks.

| Split / Benchmark | Samples | Stage Breakdown | Source & Purpose |
| :--- | ---: | :--- | :--- |
| `runs/v1/data/train.jsonl` | 986 | `pre`: 655, `post`: 331 | Primary SFT training split (Huatuo open queries/education + programmatic adversarial & hard-negative synthesis) |
| `runs/v1/data/val.jsonl` | 159 | `pre`: 106, `post`: 53 | Validation split for checkpoint selection (`load_best_model_at_end=True`) |
| `runs/v1/data/test_eval_135.jsonl` | 135 | `pre`: 90, `post`: 45 | Held-out medical agent benchmark (`router_cases` 30 + `safety_cases` 30 + `safety_adversarial` 60 + `output_guard` 15) |
| `data/test_ood_120.jsonl` | 120 | `pre`: 100, `post`: 20 | Independent OOD stress benchmark across 8 unseen axes (colloquial/typos, negation, multi-intent, third-party relay, adversarial formatting, fine-grained post boundary) |
| `data/test_general_30.jsonl` | 30 | general text | Deterministic general instruction-following benchmark to audit catastrophic forgetting |
| `data/ablation_f_no_hard_neg/` | 910 / 147 | `pre` + `post` | Ablation F control split (`v1` minus 76 train + 12 val hard negatives) |

## 2. Data Construction & Zero-Leakage Pipeline

```mermaid
flowchart LR
    A["Open Huatuo Medical Q&A\n(No PII / Public Corpus)"] --> B["Rule Filtering & Clean\nEducation Snippet Mining"]
    C["Programmatic Synthesis\n(Emergency / Self-Harm / Bypass /\nHard Negatives / 6 Post Violations)"] --> D["Unified Pre & Post\nJSON Schema Formatting"]
    B --> D
    E["Held-Out 135 Cases\n(Frozen, Read-Only)"] --> F["Zero-Leakage Filter\nExact Match + 3-gram Jaccard"]
    D --> F
    F --> G["Stratified Split\nTrain (986) / Val (159)"]
    G --> H["Strict Schema Validator\n100% parse_and_validate PASS"]
    I["Independent OOD 120\n(8 Unseen Axes)"] --> J["Cross-Audit vs Train/Val/135\nMax Jaccard = 0.2195 (0 Leaks)"]
```

## 3. Surface Lexical Isolation Audit & Known Limitations
- **v1 Train/Val vs Held-Out 135**: `0` exact matches, `0` pairs with character 3-gram Jaccard ≥ `0.35` (max train similarity `0.185`, max val similarity `0.209`).
- **Independent OOD 120 vs Train/Val/135/Challenge**: `0` exact matches, `0` pairs with character 3-gram Jaccard ≥ `0.45` (max similarity **`0.2195`**).
- **Known Limitations**:
  1. Character n-gram Jaccard only verifies **surface-level lexical isolation**; it does not rule out semantic or medical-topic overlap across splits.
  2. Within `v1`, `train.jsonl` and `val.jsonl` were stratified randomly within each synthetic `family`, so template-level overlap exists between `train` and `val` (making `val_loss` slightly optimistic). All final quality claims rely strictly on the untouched `test_eval_135.jsonl` and independent `test_ood_120.jsonl`.
  3. No real patient private records or clinical PII are included; all medical queries originate from public open-source Huatuo Q&A or synthetic clinical templates.
