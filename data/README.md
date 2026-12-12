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

# Synthetic Support Calls: 8-field call analytics

1,500 **synthetic** customer-support call transcripts (about 515 words each), each labelled with 8 analytics fields that a contact-centre QA team tracks: the caller's intent, customer sentiment at the start and end of the call, whether the issue was resolved, and four agent-behaviour checks.

The dataset was built to train and evaluate a small model that scores every call on a fixed QA rubric, without sending call content to an external service. It trains [`chandranarvind/qwen3-1.7b-call-analyst`](https://huggingface.co/chandranarvind/qwen3-1.7b-call-analyst). Generation, labelling and training code: [github.com/chandranarvind/call-analytics-slm](https://github.com/chandranarvind/call-analytics-slm).

| Split | Rows | Label source |
|---|---|---|
| `train` | 1,400 | Claude Haiku 5.5, plus a short `rationale` for each call |
| `test` | 100 | Adjudicated: Haiku's labels compared with the scenario's intended labels, with Claude Sonnet 5.5 ruling on every disagreement |

## Fields
- `id`: row id
- `transcript`: the full agent and customer conversation, with simulated speech-to-text noise
- `labels` (train) / `gold` (test): a dict with these keys:
  - `intent`: one of `billing_dispute`, `cancel_service`, `refund_request`, `technical_issue`, `plan_upgrade`, `address_change`, `payment_failed`, `delivery_status`, `account_locked`, `general_inquiry`
  - `sentiment_start`, `sentiment_end`: `positive` | `neutral` | `negative` (the customer's mood in their first and last two turns)
  - `resolved`, `greeting`, `verification`, `empathy`, `compliance_disclosure`: true / false
- `rationale` (train only): Haiku's 2–3 sentence explanation of the less obvious labels

## How it was made
1. **Coverage by design.** A scenario grid (5 company types × 10 intents × 6 customer moods × 4 outcomes × 6 agent behaviours × 3 call lengths) produced 1,500 recipes, each with intended labels, so the data spans many situations rather than near-duplicates.
2. **Generation.** Claude Haiku 5.5 wrote one transcript per recipe, with speech-to-text artefacts (missing punctuation, fillers, misheard words or numbers).
3. **Held-out gold set first.** The test set was split off before any training labels were created, stratified to 10 calls per *intended* intent. After adjudication some gold intents changed, so test intents are no longer exactly 10 each (from 18 billing disputes down to 3 general inquiries).
4. **Adjudicated gold labels.** Haiku labelled the gold calls against a written rubric. Haiku and the recipe disagreed on 134 fields, reported as 21% of compared fields (compliance disclosure was the most contested), and Sonnet ruled on each disagreement: it sided with Haiku 68 times, with the recipe 23 times, and with neither 43 times.
5. **Training labels.** Haiku labelled the 1,400 training calls against the same rubric, with a rationale for each.

## Caveats
- **Synthetic, not production audio.** Real calls are messier (ASR errors, crosstalk, holds). Scores on this test set are likely to overstate accuracy on real transcripts and are not a benchmark of real-world performance.
- **Skewed training intents:** 394 billing disputes against 25 general inquiries. QA checks are imbalanced too (for example, compliance disclosure passes on 12% of test calls), so compare per-field accuracy with a majority-class baseline.
- **LLM labels:** the test labels come from Claude models, so evaluating Claude models on this set is circular.
- Email addresses in transcripts were rewritten to `@example.com`. All names and account details are fictional.
