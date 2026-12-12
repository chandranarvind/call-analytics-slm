---
license: cc-by-4.0
language:
- en
task_categories:
- text-classification
- text-generation
tags:
- synthetic
- call-center
- conversational-analytics
- customer-support
- intent-classification
- sentiment-analysis
- llm-labelled
pretty_name: Synthetic Support Calls (8-field analytics)
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: test
    path: test.jsonl
---

![Call analytics at a glance](https://raw.githubusercontent.com/chandranarvind/call-analytics-slm/main/figures/at-a-glance.svg)

**1,500 synthetic support calls for training and testing call scoring without real customer data, with a 100-call gold set where the 21% of fields disputed between two label sources were resolved by a judge model.**

---

# Synthetic Support Calls: 8-field call analytics

1,500 **synthetic** customer-support call transcripts (about 515 words each), each labelled with 8 analytics fields: intent, sentiment at the start and end of the call, whether the issue was resolved, and four agent QA checks. The 100-call test set carries adjudicated gold labels. The dataset trains and evaluates [`chandranarvind/qwen3-1.7b-call-analyst`](https://huggingface.co/chandranarvind/qwen3-1.7b-call-analyst), which reaches 0.90 average accuracy across the 8 fields on the test split.

- **Generation and labelling pipeline:** [github.com/chandranarvind/call-analytics-slm](https://github.com/chandranarvind/call-analytics-slm)

## Purpose

Real contact-centre transcripts are sensitive and rarely shareable. This dataset provides a realistic, fully fictional stand-in for developing and comparing call analytics models, with a test set whose labels were checked from two independent directions rather than taken from a single labeller.

| Split | Rows | Label source |
|---|---|---|
| `train` | 1,400 | Claude Haiku 5.5, plus a short `rationale` for each call |
| `test` | 100 | Adjudicated: Haiku's labels compared with the scenario's intended labels, with Claude Sonnet 5.5 judging every disagreement |

## Fields
- `id`: row id
- `transcript`: the full agent and customer conversation
- `labels` (train) / `gold` (test): a dict with these keys:
  - `intent`: one of `billing_dispute`, `cancel_service`, `refund_request`, `technical_issue`, `plan_upgrade`, `address_change`, `payment_failed`, `delivery_status`, `account_locked`, `general_inquiry`
  - `sentiment_start`, `sentiment_end`: `positive` | `neutral` | `negative`
  - `resolved`, `greeting`, `verification`, `empathy`, `compliance_disclosure`: true / false
- `rationale` (train only): Haiku's 2–3 sentence explanation of the less obvious labels

## How it was made
1. **Schema and rubric.** 10 intents, sentiment at start and end, resolution, and four QA checks, each with a written labelling rubric.
2. **Scenario grid.** Combinations of intent, customer mood, outcome and agent behaviour produced 1,500 recipes, each with intended ("planted") labels.
3. **Generation.** Claude Haiku 5.5 wrote one transcript per recipe.
4. **Test split first.** 100 calls were split off before any labelling, stratified by *intended* intent. Adjudication changed some gold intents, so the final per-intent counts in the test set vary slightly.
5. **Adjudicated gold labels.** Haiku labelled the 100 test calls, and its labels were compared with the planted labels. They disagreed on 134 fields, 21% of the 640 fields compared (80 calls x 8 fields; compliance disclosure was hardest, with 47). Claude Sonnet 5.5 judged each disagreement: it sided with Haiku 68 times, with the recipe 23 times, and with neither 43 times. The generator did not always write what the scenario asked for, which is why planted labels alone were not used as ground truth.
6. **Training labels.** Haiku labelled the 1,400 training calls, each with a short rationale, to support both label-only and rationale distillation.

## Benchmark results on the test split

From the [call analyst model card](https://huggingface.co/chandranarvind/qwen3-1.7b-call-analyst):

| Model | Avg of 8 fields | Intent macro-F1 |
|---|---|---|
| Qwen3-1.7B, no training | 0.40 | 0.595 |
| Qwen3-1.7B, SFT on the `train` labels | 0.90 | 0.87 |
| Qwen3-1.7B, SFT on rationale + labels | 0.88 | 0.779 |
| Qwen3-4B, SFT on the `train` labels | 0.89 | 0.878 |

## Intended use

- Training and comparing small models for intent, sentiment, resolution and QA-check tagging of support calls.
- Prototyping call analytics pipelines before real (anonymised) transcripts are available.

## Caveats
- **Synthetic:** real calls are messier (ASR errors, crosstalk, holds). Treat results on this set as a development signal and validate on real transcripts; it is not a benchmark for real-world performance.
- **Skewed training intents:** 394 billing disputes against 25 general inquiries.
- **LLM labels:** the test labels come from Claude models, so evaluating Claude models on this set is circular.
- **Small test set:** 100 calls, so differences under ~3 points are within noise.
- Email addresses in transcripts were rewritten to `@example.com`. All names and account details are fictional.
