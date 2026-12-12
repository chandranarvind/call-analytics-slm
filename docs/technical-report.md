# Technical report: 8-field support-call analytics with a 1.7B model

## Summary

A LoRA fine-tune of Qwen3-1.7B, trained on 1,400 synthetic support calls labelled by Claude Haiku 5.5, scores 0.901 average accuracy across eight call-analytics fields on a 100-call adjudicated gold set (untrained: 0.40; constant majority-class predictor: 0.68), with 100% valid JSON and 0.82 seconds per call on a T4. Training the same model to reproduce Haiku's rationale first (0.879) and moving to Qwen3-4B (0.891) did not improve on it. The main caveats are that the calls are synthetic, the gold labels were produced by Claude models, and the test set is 100 calls.

## 1. Task definition

Input: one support-call transcript, formatted as alternating `Agent:` and `Customer:` lines. Output: one JSON object with eight fields, each with a closed value set so it can be scored exactly.

| Field | Values | Rubric definition (abridged) |
|---|---|---|
| `intent` | 10 classes: `billing_dispute`, `cancel_service`, `refund_request`, `technical_issue`, `plan_upgrade`, `address_change`, `payment_failed`, `delivery_status`, `account_locked`, `general_inquiry` | The customer's main reason for calling; if several, the one that takes up most of the call |
| `sentiment_start` | positive / neutral / negative | Customer's mood in their first two turns |
| `sentiment_end` | positive / neutral / negative | Customer's mood in their last two turns |
| `resolved` | true / false | Issue fixed, or a concrete fix confirmed, during the call; escalations, callbacks and "we'll look into it" are false |
| `greeting` | true / false | Agent greets and gives their name or the company name in the first agent turn |
| `verification` | true / false | Agent checks identity (account number, date of birth, registered phone or email, OTP) before discussing or changing account details; asking only for a name fails |
| `empathy` | true / false | Agent explicitly acknowledges the customer's feelings or inconvenience at least once |
| `compliance_disclosure` | true / false | Agent states the call is recorded or monitored, or clearly states terms or charges before making a change |

The full rubric is in `notebooks/01_synthetic_data_and_gold_set.ipynb` (section 3). During data generation and gold labelling, the four QA checks also carried a short evidence quote and the analysis included a summary; the trained model outputs only the eight scored fields.

**Scoring** (`src/call_scoring.py`). The reply is parsed for the first JSON object (after any `</reasoning>` block). Each field is normalised; a missing, malformed or out-of-vocabulary value counts as wrong. Reported metrics: share of replies with valid JSON, accuracy per field, macro-F1 over intent classes, and the unweighted mean of the eight field accuracies.

## 2. Synthetic data design

**Why synthetic.** Real support calls contain account details, identity checks and personal complaints, and no suitable labelled dataset was available for this schema. Synthetic generation gives full control over coverage, including deliberate agent lapses that are rare in any random sample of real calls.

**Scenario grid.** Each of 1,500 recipes draws one value from each dimension (random seed 42):

| Dimension | Values |
|---|---|
| Company type | mobile telecom, retail bank, e-commerce marketplace, electricity utility, broadband ISP |
| Intent | the 10 intents above |
| Customer mood at start | calm, frustrated, angry, confused, anxious, friendly |
| Outcome | resolved, escalated, callback promised, customer gives up |
| Agent behaviour | excellent, skips identity verification, shows no empathy, forgets the recording or terms disclosure, rushed (no greeting or name), average (one small lapse) |
| Length | 8–14, 15–25 or 26–40 turns |

**Generation.** Claude Haiku 5.5 wrote one transcript per recipe. The prompt asked for speech-to-text artefacts (missing punctuation, fillers, one or two misheard words or numbers), realistic invented names and account numbers, and forbade any mention of the scenario or labels. Haiku was chosen because it matched Claude Sonnet 5.5 on structured output in the receipt-extraction baselines. A 20-call pilot was reviewed before the full run; generation ran four requests in parallel with a checkpoint file, so an interrupted session resumed without regenerating. The resulting transcripts average about 515 words.

**Recipe labels.** Each recipe implies intended labels (for example, "skips identity verification" implies `verification = false`; mood "angry" implies `sentiment_start = negative`). Some fields have no recipe label (`sentiment_end`, sentiment for "confused", all QA checks for "average" agents). Recipe labels are used as a consistency check, not as ground truth, because the generator does not always follow the recipe.

## 3. Gold-set construction and adjudication

**Split first.** The 100 gold calls were split off before any training labels existed, stratified to 10 calls per intended intent. The remaining 1,400 calls form the training pool.

**Adjudication protocol.** Haiku labelled all 100 gold calls with the rubric. For each field:

| Situation | Gold label |
|---|---|
| Haiku and recipe agree | Accepted |
| Recipe silent on the field | Haiku's label |
| Haiku and recipe disagree | Claude Sonnet 5.5 rules, given the rubric, the transcript and both candidate labels |
| No usable ruling | Recipe label (fallback rule in the merge step) |

**Outcome.** Haiku and the recipe disagreed on 134 fields, reported as 21% of compared fields. Compliance disclosure was the most contested field (47 of the 134). Sonnet sided with Haiku 68 times, with the recipe 23 times, and with neither 43 times. The provenance of the final 800 gold field labels (100 calls × 8 fields) is: 410 where Haiku and the recipe agreed, 211 from Haiku alone where the recipe was silent, 101 from a Sonnet ruling, and 78 from the fallback rule.

![Gold label provenance](../figures/gold_label_provenance.png)

**Notes on the record.** The source records do not fully reconcile the 134 rulings with the 101 fields attributed to Sonnet in the provenance count (for example, how "neither" verdicts on true/false fields were resolved), so the provenance split should be read as approximate. The 21% figure matches 134 disagreements over the 640 fields of 80 calls, which is the comparison set the notebook's disagreement step uses; over all 800 gold fields the share is lower. The adjudication call itself is not included in the notebook; the notebook's merge step consumes the rulings in CSV form. After adjudication some gold intents changed, so the test set ranges from 18 billing disputes to 3 general inquiries rather than 10 per intent.

**What the disagreement rate shows.** Roughly one in five compared fields differed between what the scenario asked for and what an LLM read in the transcript. Synthetic data drifts from its recipe, and using recipe labels directly as gold would have built that drift into the benchmark.

## 4. Training-set labelling

Haiku labelled the 1,400 training calls with the same rubric (simplified to booleans for the QA checks) and wrote a 2–3 sentence rationale for the less obvious labels, returned as one validated JSON object per call. Output failing schema validation was dropped; the published training set has 1,400 rows. Labels are written to Drive incrementally so reruns skip finished calls.

**Training label distribution** (`data/train.jsonl`):

| Field | Distribution |
|---|---|
| Intent | billing_dispute 394, technical_issue 149, plan_upgrade 143, payment_failed 132, delivery_status 121, address_change 120, cancel_service 114, account_locked 103, refund_request 99, general_inquiry 25 |
| sentiment_start | negative 859, neutral 507, positive 34 |
| sentiment_end | negative 754, positive 337, neutral 309 |
| Pass rate | resolved 17.8%, greeting 84.5%, verification 65.9%, empathy 52.4%, compliance_disclosure 14.5% |

Intended intents were drawn uniformly (about 140 per intent in 1,400 calls), so the billing-dispute excess (394) reflects the teacher's labelling rather than the grid.

## 5. Training recipe

All runs use the same recipe (notebook 03, section 4), on one Kaggle T4:

| Setting | Value |
|---|---|
| Method | QLoRA via Unsloth: 4-bit base model, LoRA adapters |
| LoRA | rank 16, alpha 16, dropout 0, on q, k, v, o, gate, up and down projections |
| Optimisation | 2 epochs, learning rate 2e-4, linear schedule, 10 warm-up steps, AdamW 8-bit, weight decay 0.01 |
| Batch | 2 per device × 4 gradient accumulation = effective 8 |
| Sequence length | 2,048 max; training examples over 2,000 tokens dropped |
| Loss | on the assistant response only (`train_on_responses_only`) |
| Prompt | fixed instruction listing the 8 keys and allowed values, then the transcript; chat template with thinking disabled |
| Decoding | greedy, batches of 8, up to 200 new tokens (400 for the rationale variant) |
| Seed | 3407 |

| Run | Base | Target |
|---|---|---|
| Floor | Qwen3-1.7B, no training | none |
| A | Qwen3-1.7B | the 8-field JSON |
| B | Qwen3-1.7B | `<reasoning>` + Haiku's rationale, then the JSON |
| C | Qwen3-4B | the 8-field JSON (Run A's recipe) |

Run A's recipe was retrained and published as `chandranarvind/qwen3-1.7b-call-analyst`.

## 6. Results

| Field | Majority baseline | Floor (untrained 1.7B) | **A: labels (1.7B)** | B: rationale + labels (1.7B) | C: labels (4B) |
|---|---|---|---|---|---|
| Intent | 0.18 | 0.61 | **0.89** | 0.84 | 0.90 |
| Intent macro-F1 | 0.031 | 0.595 | **0.87** | 0.779 | 0.878 |
| Sentiment at start | 0.58 | 0.62 | **0.86** | 0.82 | 0.84 |
| Sentiment at end | 0.61 | 0.46 | **0.91** | 0.92 | 0.91 |
| Resolved | 0.82 | 0.48 | **0.94** | 0.93 | 0.93 |
| Greeting | 0.87 | 0.00 | **0.98** | 0.98 | 0.99 |
| Verification | 0.75 | 0.47 | **0.82** | 0.77 | 0.79 |
| Empathy | 0.75 | 0.44 | **0.92** | 0.90 | 0.87 |
| Compliance disclosure | 0.88 | 0.12 | **0.89** | 0.87 | 0.90 |
| **Average of 8 fields** | 0.68 | 0.40 | **0.901** | 0.879 | 0.891 |
| Valid JSON | 1.00 | not recorded | **1.00** | not recorded | not recorded |
| Seconds per call (T4) | n/a | 0.91 | **0.82** | 2.22 | 1.69 |
| Training time | n/a | n/a | 27 min | 31 min | 63 min |

Scores are from the evaluation run as recorded in the project write-up and the model card (`results/call_model_comparison.csv`). The majority baseline (always predict the most frequent training value per field) was computed for this repo with `src/majority_baseline.py`.

![Per-field accuracy](../figures/per_field_accuracy.png)

**The untrained floor sits below the majority baseline** (0.40 vs 0.68). It is not a meaningful lower bound on its own. Greeting at 0.00 despite 87% of test calls passing points to a format failure (for example, a non-boolean value) rather than a judgement error. Compliance at 0.12, exactly the share of test calls that pass, is consistent with the untrained model marking compliance as passed on nearly every call. Training fixed both the format and the decisions.

## 7. Rationale distillation and the 4B model

**Rationale distillation (Run B).** The hypothesis was that writing the teacher's reasoning before the labels would help the judgement fields (empathy, compliance, resolution). It did not: Run B was equal or lower on seven of eight fields (sentiment at end 0.92 vs 0.91 is the exception, within noise), lost most on intent (0.84 vs 0.89) and verification (0.77 vs 0.82), and took 2.22 s per call instead of 0.82 s. The likely reason is that the free-text reasoning adds more generated tokens, and more chances to go wrong, before the model commits to its labels. Run B's training loss was much higher than Run A's; that is expected for free-form text targets and is not a quality comparison, because loss is only comparable for identical targets.

**Qwen3-4B (Run C).** Run C scored 0.891, within noise of the 1.7B model, slightly ahead on intent, greeting and compliance and behind on empathy and verification, at 1.69 s per call and 63 minutes of training against 27. The same pattern appeared in the receipt work: once the small model has learned the task format and the rubric, a larger model has little headroom left on a 100-example test set whose labels themselves carry noise.

## 8. Latency

Measured on a Kaggle T4 with the 4-bit base and LoRA adapter loaded through Unsloth, greedy decoding, batches of 8, averaged over the 100 gold calls: 0.82 s per call for the published model. The trained model is slightly faster than the untrained one (0.91 s), likely because it emits only the compact JSON. Generating the rationale first nearly triples time per call (2.22 s). The call analyst was not exported to GGUF or benchmarked on a laptop; the receipt model's export path lost accuracy (0.97 on GPU, 0.91 as a 4-bit GGUF), so any quantized call-analyst build would need to be re-scored before use.

## 9. Error analysis

Raw replies from the evaluation run were not retained, so this analysis rests on per-field scores and the label data.

- **Verification is the hardest field** (0.82, and lowest for every trained model). The rubric requires the identity check to happen *before* account details are discussed, so the model must track order across a long transcript, and partial checks (a name only, or verification after a change) are easy to misjudge.
- **Compliance disclosure** was the most contested field during gold construction (47 of 134 disagreements) and its trained accuracy (0.89) is barely above the majority baseline (0.88), because only 12% of test calls pass. Accuracy cannot show whether the model detects the rare passing case; per-class recall and precision are required before this field is used for compliance reporting.
- **Greeting** (0.98 vs 0.87 baseline) is a near-deterministic convention once learned.
- **Intent.** The teacher labelled 394 training calls as billing disputes where a uniform grid implies about 140 per intent, which suggests calls with a billing component are often labelled `billing_dispute` whatever the intended intent; the student is likely to inherit that tendency. Macro-F1 (0.87) is close to accuracy (0.89), so rare intents are not collapsing entirely, but with 3 general inquiries in the test set their per-class estimate is unreliable.
- **Sentiment at start** (0.86) is lower than sentiment at end (0.91). One plausible reason is that opening turns are short and give less evidence of mood.

The error-analysis cell in notebook 03 (section 11) lists the calls a run got wrong on a chosen field, to separate model errors from debatable gold labels.

## 10. Class skew

Training intents range from 394 to 25 examples; QA pass rates range from 14.5% (compliance) to 84.5% (greeting). Consequences: (1) per-field accuracy must be read against the majority baseline, not against zero; (2) rare intents and rare outcomes (passing compliance, `positive` start sentiment with 34 training examples) are the least reliable predictions; (3) the gold set inherits skew after adjudication (18 billing disputes, 3 general inquiries). Rebalancing the grid for rare intents and outcomes, or reweighting, is the obvious next step.

## 11. Limitations

- **Circularity for Claude.** Gold labels come from Haiku with Sonnet rulings, and the training labels come from Haiku. This test set therefore cannot fairly compare the student with Claude models, and no such comparison is claimed. The student's scores measure agreement with the Claude-defined gold standard, not with human QA reviewers.
- **Synthetic text versus real ASR audio.** Simulated speech-to-text noise is not the same as real ASR output: real transcripts carry speaker-diarisation errors, crosstalk, holds, transfers, domain vocabulary and much longer calls. Expect lower accuracy on production transcripts.
- **Test-set size.** 100 calls; differences under about 3 points are within noise. Per-class estimates for rare intents rest on a handful of examples.
- **Single generator and labeller family.** Transcripts and training labels both come from Haiku, so the student may learn Haiku's phrasing patterns and judgement biases.
- **No human agreement measurement.** The notebook supports a 20-call blind human review to measure human-versus-model agreement per field; it was not used for the published gold set.
- **Results transcribed.** The evaluation run's raw replies were not retained; scores are transcribed from the recorded results.

## 12. Reproducibility

| Step | Artefact | Notes |
|---|---|---|
| Data generation and gold set | `notebooks/01_synthetic_data_and_gold_set.ipynb` | Colab CPU, `ANTHROPIC_API_KEY`. Grid seed 42. LLM generation is not bit-for-bit reproducible; use `data/` for exact replication |
| Training labels | `notebooks/02_teacher_labelling.ipynb` | Colab CPU, `ANTHROPIC_API_KEY` |
| Training and evaluation | `notebooks/03_train_and_compare_models.ipynb` | Kaggle T4; pinned `transformers==4.57.6`, `trl==0.22.2`; training seed 3407; greedy decoding. Accepts `data/train.jsonl` and `data/test.jsonl` directly |
| Scorer | `src/call_scoring.py` | Identical to the scorer cell in notebook 03 |
| Majority baseline | `src/majority_baseline.py` | Standard library only |
| Published data | `data/train.jsonl`, `data/test.jsonl` | Same as the notebook outputs except email addresses rewritten to `@example.com` |
| Model | [`chandranarvind/qwen3-1.7b-call-analyst`](https://huggingface.co/chandranarvind/qwen3-1.7b-call-analyst) | Card published by `src/publish_model_card.py` |

GPU training is not bit-for-bit deterministic, so a rerun should land within noise of the reported scores rather than match them exactly.
