---
license: apache-2.0
base_model: unsloth/Qwen3-1.7B
datasets:
- chandranarvind/synthetic-support-calls
language:
- en
pipeline_tag: text-generation
tags:
- conversational-analytics
- call-center
- lora
- unsloth
- distillation
- customer-support
- text-classification
- structured-output
- json
- qwen3
---

![Call analytics at a glance](https://raw.githubusercontent.com/chandranarvind/call-analytics-slm/main/figures/at-a-glance.svg)

**Scores a support call on 8 fields, including intent, sentiment, resolution and compliance disclosure. Average accuracy rises from 0.40 untrained to 0.90 after fine-tuning, at 0.82 s per call with 100% valid output.**

---

# Qwen3-1.7B call analyst

A LoRA adapter for Qwen3-1.7B that reads a customer-support call transcript and returns 8 analytics fields as JSON in a single pass. Fine-tuning on LLM-generated labels took the average accuracy across the 8 fields from **0.40 to 0.90** on 100 adjudicated test calls, at 0.82 s per call on a T4, with 100% valid JSON.

| Field | Values |
|---|---|
| `intent` | one of 10: billing_dispute, cancel_service, refund_request, technical_issue, plan_upgrade, address_change, payment_failed, delivery_status, account_locked, general_inquiry |
| `sentiment_start`, `sentiment_end` | positive / neutral / negative |
| `resolved` | true / false |
| `greeting`, `verification`, `empathy`, `compliance_disclosure` (QA checks) | true / false |

- **Code, data pipeline and evaluation harness:** [github.com/chandranarvind/call-analytics-slm](https://github.com/chandranarvind/call-analytics-slm)
- **Training and test data:** [chandranarvind/synthetic-support-calls](https://huggingface.co/datasets/chandranarvind/synthetic-support-calls)
- **Same recipe on a different task:** [qwen3-1.7b-receipt-extractor](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor)

## Goal

Contact centres need every call tagged for routing, reporting and QA, which is a high-volume, repetitive workload that mixes objective checks (was a disclosure read?) with judgement calls (did sentiment improve?). The goal was to test whether the small-model recipe that worked for document extraction transfers to this harder task (long inputs, judgement fields, skewed classes), producing a private, fast analyst that runs on modest hardware.

## Results on 100 held-out, adjudicated test calls

The test set was stratified by *intended* intent before adjudication, so the final per-intent counts vary slightly. Gold labels were built from Claude Haiku 5.5's labels and the scenario's intended labels, with Claude Sonnet 5.5 judging every disagreement (see the [dataset card](https://huggingface.co/datasets/chandranarvind/synthetic-support-calls)).

| Model | Avg of 8 fields | Intent | Intent macro-F1 | Verification | Empathy | Compliance | s/call (T4) |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B, no training | 0.40 | 0.61 | 0.595 | 0.47 | 0.44 | 0.12 | 0.91 |
| **This model (labels only)** | **0.90** | **0.89** | **0.87** | **0.82** | **0.92** | **0.89** | **0.82** |
| 1.7B trained on rationale + labels | 0.88 | 0.84 | 0.779 | 0.77 | 0.90 | 0.87 | 2.22 |
| Qwen3-4B, same recipe | 0.89 | 0.90 | 0.878 | 0.79 | 0.87 | 0.90 | 1.69 |

Other fields for this model: sentiment_start 0.86, sentiment_end 0.91, resolved 0.94, greeting 0.98; JSON valid 100%.

**What the comparisons show.**
- **Rationale distillation did not help at 1.7B.** Training the model to write Haiku's short rationale before the labels scored slightly lower and nearly tripled the time per call, because the extra generated text adds chances to go wrong.
- **A larger model added nothing.** Qwen3-4B with the same recipe tied this model (0.89 vs 0.90, within noise) at about twice the latency, after 63 minutes of training versus 27.
- Identity verification remains the hardest field (0.82).

## How it was built

**Data.** 1,400 synthetic support calls (about 515 words each) from [synthetic-support-calls](https://huggingface.co/datasets/chandranarvind/synthetic-support-calls), labelled by Claude Haiku 5.5 (black-box distillation). Transcripts were generated from a scenario grid of intent, customer mood, outcome and agent behaviour.

**Method.** QLoRA supervised fine-tuning with Unsloth:

| Setting | Value |
|---|---|
| Base model | `unsloth/Qwen3-1.7B`, loaded in 4-bit |
| LoRA rank / alpha / dropout | 16 / 16 / 0 |
| Target modules | all attention and MLP projections (q, k, v, o, gate, up, down) |
| Epochs | 2 |
| Learning rate | 2e-4, 10 warmup steps |
| Effective batch size | 8 (2 per device x 4 gradient accumulation) |
| Max sequence length | 2,048 |
| Loss | on the assistant answer only |
| Hardware | one T4 GPU, 27 minutes |

## Prompt used in training (use it exactly)
```
Analyse this customer-support call. Return JSON with keys: intent (one of: billing_dispute, cancel_service, refund_request, technical_issue, plan_upgrade, address_change, payment_failed, delivery_status, account_locked, general_inquiry), sentiment_start and sentiment_end (positive|neutral|negative), resolved, greeting, verification, empathy, compliance_disclosure (true|false). Return only the JSON.

Transcript:
{t}
```
Use the chat template with thinking off (`enable_thinking=False`) and greedy decoding.

## Usage
```python
from unsloth import FastLanguageModel
model, tok = FastLanguageModel.from_pretrained("chandranarvind/qwen3-1.7b-call-analyst", load_in_4bit=True)
```

## Intended use

- Tagging support-call transcripts with intent, sentiment, resolution and QA-check fields, as a prototype for an in-house call analytics model.
- A reference recipe for distilling a frontier model's labelling into a small, fast model for conversational analytics.

Validate on your own transcripts before any production use (see limitations).

## Limitations

- Trained and tested on **synthetic** calls generated by Claude Haiku; real calls are messier (crosstalk, ASR errors, long holds), so accuracy on production audio transcripts will be lower. Test on your own data before use.
- Test labels were built from Haiku's labels, with Claude Sonnet judging disagreements, so this card makes no claim against Claude models (that comparison would be circular).
- The training data is skewed (394 billing disputes vs 25 general inquiries); rare intents are less reliable.
- Some fields are heavily imbalanced: a constant majority-class predictor scores 0.68 on average, and compliance disclosure (0.89 vs 0.88 for that baseline) and greeting (0.98 vs 0.87) sit close to it. Measure per-class recall before relying on those fields.
- 100 test calls: differences under ~3 points are within noise.

## Links

- GitHub: [chandranarvind/call-analytics-slm](https://github.com/chandranarvind/call-analytics-slm)
- Dataset: [chandranarvind/synthetic-support-calls](https://huggingface.co/datasets/chandranarvind/synthetic-support-calls)
