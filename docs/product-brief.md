# Product brief: automated QA scoring for support calls

**Author:** Arvind Chandran, Staff Product Manager
**Status:** prototype complete on synthetic data; not yet validated on production calls
**Related:** [technical report](technical-report.md), [README](../README.md)

## 1. Problem

Support organisations need to know, for every customer call, what the customer wanted, whether it was resolved, how the customer felt, and whether the agent followed the required script: greeting, identity verification, empathy and compliance disclosures. Today that knowledge comes mostly from manual QA, where reviewers listen to or read a small sample of calls and score them against a checklist.

Sampling creates three gaps:

- **Compliance blind spots.** A skipped identity check or a missing recording or terms disclosure is a regulatory and fraud risk on every call where it happens, not only on the sampled ones.
- **Slow, noisy coaching signal.** Agent-level QA scores built from a handful of calls per agent per period are dominated by which calls happened to be picked.
- **Weak operational metrics.** Contact reasons, resolution rates and sentiment shifts are usually inferred from disposition codes that agents select under time pressure, rather than from what was said.

Scoring every call automatically closes these gaps. The question this work answers is whether that can be done with a model small enough to run inside the company's own environment, at accuracy close enough to a careful reviewer to be useful.

## 2. Users and jobs to be done

| User | Job | What they need from the model |
|---|---|---|
| **QA lead** | Find calls that failed the QA checklist and coach agents | Per-call pass/fail on each QA check, with full coverage instead of a sample, and a way to review flagged calls quickly |
| **Support manager** | Track contact reasons, resolution and customer sentiment by team, queue and period | Reliable intent, resolution and start/end sentiment on every call, aggregated into trends |
| **Compliance officer** | Show that verification and disclosure rules are followed, and catch breaches | High recall on verification and disclosure failures, an audit trail, and a clear statement of accuracy limits |

## 3. Why a small, private model

- **Call content is sensitive.** Transcripts contain account numbers, identity checks, addresses and complaints. A model that runs inside the company's environment keeps that data where it already lives and avoids a new external processor for every call.
- **Full coverage instead of sampling.** A 1.7B model scored a call in 0.82 seconds on a single T4 GPU in testing. That throughput makes scoring every call practical on modest, self-managed hardware rather than rationing analysis to a sample.
- **Predictable behaviour.** A pinned, versioned model does not change unless the team retrains it, so QA scores stay comparable over time and every change can be re-validated against the gold set first.
- **Narrow task.** The output is eight fields against a fixed rubric. The companion receipt-extraction work showed that on narrow, well-defined tasks a fine-tuned 1.7B model can outscore prompted frontier models (0.97 vs 0.91), so the size of the model is not the constraint.

## 4. Success criteria (set before training)

| Criterion | Target | Why |
|---|---|---|
| Measurement in place first | Frozen 100-call gold set, adjudicated separately from training labels, and a field-level scorer, before any training | No result can be tuned to the test |
| Model size | Under 2B parameters | Deployable on a single modest GPU inside the company environment |
| Quality | Large gain over the untrained model, using the training recipe already validated on receipt extraction | Shows the recipe transfers to a second, different task |

## 5. Key decisions and trade-offs

| Decision | Alternatives considered | Rationale | Trade-off accepted |
|---|---|---|---|
| **Synthetic transcripts from a scenario grid** | Real call recordings; public datasets | Real calls are sensitive and no labelled dataset matched the schema. A grid guarantees coverage of rare situations (skipped verification, no empathy, missing disclosure) | Synthetic text is cleaner than real ASR output; production accuracy must be re-measured |
| **Eight fields with closed value sets and a written rubric** | Free-text summaries; numeric QA scores | Closed values can be scored exactly and aggregated; the rubric makes labels auditable | Nuance (partial verification, mixed sentiment) is forced into discrete values |
| **Adjudicated gold set: LLM labels vs recipe, with a stronger model ruling on disagreements** | Hand-label all 100 calls; trust the recipe | Surfaced where generated calls drifted from their recipe (134 disagreements) and gave a defensible gold set without weeks of labelling | Gold labels are Claude-defined, so the test cannot fairly compare against Claude |
| **Teacher labels for training (distillation)** | Human labels | Removes the labelling bottleneck that stalls most call-analytics projects | The student inherits the teacher's biases |
| **Plain labels over reasoning traces** | Train the model to explain first | Tested: reasoning did not improve accuracy (0.88 vs 0.90) and nearly tripled time per call | No built-in explanation per call; evidence must come from other means (section 7) |
| **1.7B over 4B** | Qwen3-4B | Tested: 4B scored 0.89, within noise, at twice the time per call and more than twice the training time | None observed at this test-set size |

## 6. Results against criteria

| Criterion | Result | Status |
|---|---|---|
| Measurement in place first | 100-call adjudicated gold set and scorer frozen before training | Met |
| Model size | Qwen3-1.7B | Met |
| Large gain over untrained | Average 0.40 → 0.90; every field improved (for example greeting 0.00 → 0.98, compliance 0.12 → 0.89, empathy 0.44 → 0.92) | Met |
| Output reliability (observed, not a pre-set target) | 100% valid JSON on the gold set | Observed |

**Field readiness.** Against a trivial baseline that always predicts the most common value, the model is clearly ahead on intent (0.89 vs 0.18), sentiment (0.86 and 0.91 vs 0.58 and 0.61), empathy (0.92 vs 0.75), resolution (0.94 vs 0.82) and verification (0.82 vs 0.75). It is only marginally ahead on compliance disclosure (0.89 vs 0.88), because only 12% of test calls pass that check. Compliance is the field compliance officers care most about, so it needs recall and precision measured on real calls before any reporting relies on it.

## 7. Deployment and rollout plan (proposed)

**Architecture.** Transcripts from the existing speech-to-text pipeline are scored in batch by the model running on a GPU inside the company environment. Scores land in the QA data store next to the call record, with the model version.

**Phase 1: shadow mode.** Run the model on all calls while human QA continues unchanged. Compare the model with human reviewers on every call that humans score. Nothing the model produces is shown to agents or used in evaluations.

**Phase 2: assisted QA.** Use the model to choose which calls reviewers look at (calls flagged for verification or disclosure failures, unresolved calls, negative end sentiment) instead of random sampling. Humans still make every QA decision.

**Phase 3: automated scoring with human review.** Publish model scores for fields that met their thresholds in shadow mode; keep fields that did not under human review.

**Thresholds (proposed, per field, set from shadow-mode data).** Agreement with human reviewers at or above the human inter-reviewer agreement rate on the same field, plus a minimum recall on failure cases for verification and compliance disclosure, because a missed breach matters more than a false alarm. A field graduates only when it meets its threshold on a held-out month of real calls.

**Low-confidence handling (proposed).** The model emits labels, not calibrated probabilities. Confidence per field can be derived from the token probabilities of each field value; calls where any compliance-critical field falls below a confidence cut-off go to a human reviewer. The cut-off is tuned in shadow mode to hit the recall target.

## 8. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Accuracy drops on real transcripts (ASR errors, crosstalk, holds, long calls) | Wrong QA scores at scale | Shadow mode on real calls before any use; retrain on real, human-labelled transcripts |
| Missed compliance breaches on a rare-positive field | Regulatory exposure | Recall thresholds for verification and disclosure; low-confidence calls routed to humans; humans retain final say on compliance |
| Gold standard defined by Claude, not by the QA team | Model agrees with an LLM's reading of the rubric rather than the organisation's | Rebuild the gold set with human QA reviewers adjudicating; measure inter-reviewer agreement |
| Class skew (rare intents and outcomes) | Poor accuracy on rare contact reasons | Rebalance training data for rare intents; report per-class metrics, not only averages |
| Agents perceive automated scoring as surveillance | Low trust, gaming of scripts | Phase 2 uses the model to prioritise human review, not to score agents; transparent rubric; appeal process |
| Model or rubric drift as products, scripts and regulations change | Silent quality decay | Monthly re-scoring against a refreshed gold set; alerts on shifts in predicted label distributions; versioned rubric and model |

## 9. What productionising needs

1. **Real transcripts with real ASR noise.** A representative sample of anonymised production transcripts from the actual speech-to-text pipeline, across queues, languages and call lengths.
2. **A human-adjudicated gold set.** Several hundred real calls labelled independently by two QA reviewers with a third adjudicating, so the benchmark reflects the organisation's own reading of the rubric and gives per-field human agreement as the accuracy ceiling.
3. **Retraining on real data.** Teacher labels on real transcripts, reviewed where the teacher and human labels disagree, and rebalanced for rare intents and outcomes.
4. **Per-class evaluation.** Recall and precision for failure cases on each QA check, and per-intent F1, alongside accuracy.
5. **Drift monitoring.** Predicted label distributions per field and per queue tracked over time, with periodic re-scoring on fresh human-labelled calls.
6. **Operational plumbing.** Batch scoring integrated with the call-record store, model versioning, audit logs of every score, and a review queue for low-confidence and flagged calls.
7. **Re-scoring the deployed artifact.** Any quantized or exported build must be re-evaluated on the gold set; in the receipt work, the export path alone moved accuracy from 0.97 to 0.91.

## 10. Open questions

- What agreement do the organisation's own QA reviewers reach with each other on each field? That sets the realistic ceiling and the graduation thresholds.
- Should compliance disclosure be split into two checks (recording notice, terms before change)? It was the most contested field, and the current definition accepts either.
- Is evidence per check (a short transcript quote, as captured during gold labelling) required for audit, and can the model produce it without the slowdown seen with free-text reasoning?
- How should multi-intent calls be represented, given the single-intent rubric?
- Which languages and code-mixed speech patterns must be supported in production?
- Who owns the rubric, and how are rubric changes versioned and propagated to retraining?
