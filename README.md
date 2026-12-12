# Support-Call Analytics with a Small Private Language Model

![Call analytics at a glance: average accuracy rises from 0.40 to 0.90 after fine-tuning a 1.7B model](figures/at-a-glance.svg)

**In plain English:** a small AI model reads a support call and scores it on 8 fields, from customer intent to whether the compliance disclosure was given.

**Why it matters**
- **Accurate:** average accuracy rose from 0.40 untrained to 0.90 after fine-tuning, on 100 adjudicated gold calls.
- **Ready to plug in:** 0.82 s per call with 100% valid output.
- **Right-sized:** a 4B model scored 0.89, so the smaller model is the better choice.

---


A 1.7B-parameter model, fine-tuned for one job, reads a customer-support call transcript and returns **eight QA and analytics fields** (intent, start and end sentiment, resolution, and four agent-behaviour checks) at **0.90 average accuracy** on an adjudicated gold set, up from 0.40 untrained, at **0.82 seconds per call** on a single T4 GPU. A larger 4B model and training on the teacher's reasoning were both tested and neither beat it.

## The goal, and why

Contact centres typically review only a sample of calls for quality and compliance, because manual QA does not scale to every call. Sending every transcript to a frontier LLM would scale, but it moves sensitive customer conversations (account details, identity checks, complaints) outside the company's environment, ties throughput to an external API, and lets the model change underneath the QA programme.

The goal was to test whether a **small, specialised model that can run inside a private environment** can score every call on a fixed QA rubric, with accuracy measured on a held-out set whose labels were adjudicated before any training:

| Input | Output | Why this task |
|---|---|---|
| Support-call transcript (about 515 words, with simulated speech-to-text noise) | JSON with 8 fields: `intent` (10 classes), `sentiment_start`, `sentiment_end`, `resolved`, `greeting`, `verification`, `empathy`, `compliance_disclosure` | Mixes objective checks (did the agent verify identity?) with judgement calls (did the agent show empathy?) on long, noisy inputs with skewed classes |

**Success criteria, set before training:** a frozen, separately adjudicated 100-call gold set and a field-level scorer in place before any model was trained; a model under 2B parameters; and a large gain over the untrained model. The wider project criterion of beating a prompted frontier model cannot be tested fairly on this task, because Claude models produced the gold labels. The training recipe was first validated on receipt extraction, where a fine-tuned 1.7B model scored 0.97 total accuracy against 0.91 for prompted Claude Haiku and Claude Sonnet ([receipt-extraction-slm](https://github.com/chandranarvind/receipt-extraction-slm)). This repo tests whether that recipe transfers to a task of a different kind.

## Workflow

```mermaid
flowchart LR
    A[Schema + rubric<br/>8 fields, written definitions] --> B[Scenario grid<br/>1,500 recipes]
    B --> C[Generate transcripts<br/>Claude Haiku 5.5]
    C --> D[Split first<br/>100 gold / 1,400 train]
    D --> E[Adjudicate gold<br/>Haiku vs recipe, Sonnet rules]
    D --> F[Teacher labels<br/>Haiku labels + rationale]
    E --> G[Train and compare<br/>1.7B labels, 1.7B rationale, 4B]
    F --> G
    G --> H[Publish<br/>model, dataset, cards]
```

| Phase | What was done | Outcome |
|---|---|---|
| **1. Define the task** | Fixed an 8-field schema with closed value sets and a written rubric for every label | One contract shared by the generator, labellers, adjudicator and scorer |
| **2. Synthetic data** | Generated 1,500 transcripts from a grid of company type, intent, customer mood, outcome, agent behaviour and call length | About 515 words per call, with simulated ASR noise |
| **3. Gold set** | Split 100 calls off first; Haiku labelled them; every disagreement with the scenario recipe went to Claude Sonnet 5.5 | Disagreement on 134 fields (21% of compared fields); Sonnet sided with Haiku 68, recipe 23, neither 43 |
| **4. Training labels** | Haiku labelled the 1,400 training calls with the same rubric, plus a short rationale | No human annotation needed for the training set |
| **5. Train and compare** | LoRA SFT of Qwen3-1.7B on labels only, on rationale + labels, and Qwen3-4B on labels | **0.40 → 0.90** average accuracy; neither variant beat plain labels |
| **6. Publish** | Released the model and dataset on Hugging Face with cards documenting results and limits | See [Models and data](#models-and-data) |

![Data pipeline](figures/data_pipeline.png)

## Key design decisions

**Synthetic data from a scenario grid.** Real support calls are sensitive and no suitable labelled set existed for this schema. A grid over intent, mood, outcome and agent behaviour gives controlled coverage (including deliberate agent lapses such as skipped verification) instead of 1,500 near-duplicates, and every transcript carries intended labels that can be checked.

**Recipe labels are a check, not ground truth.** The generator does not always write what the recipe asks for. Treating the recipe and an LLM labeller as two independent opinions, and adjudicating only where they disagree, surfaced where the data drifted (compliance disclosure was the most contested field, 47 of the 134 disagreements).

**Gold set split before any training labels existed.** The 100 test calls were held out first and labelled through a separate adjudication path, so no training decision could be tuned to them.

**Distillation for the training set.** Haiku labelled 1,400 calls against the rubric. This removes the human-labelling bottleneck that usually blocks call analytics projects; the receipt work had already shown a student trained on Haiku's labels can exceed Haiku on a narrow format.

**Testing harder options before settling.** Training the model to write the teacher's rationale first, and moving to a 4B model, were both run to confirm plain SFT was not leaving accuracy on the table. Neither helped, and the rationale variant nearly tripled time per call.

**One scorer for every model.** All runs are scored by `src/call_scoring.py`, which treats malformed or out-of-vocabulary output as wrong, so format discipline is part of the score.

## Results

100 adjudicated gold calls, accuracy per field. Full table: [`results/call_model_comparison.csv`](results/call_model_comparison.csv).

| Model | Avg (8 fields) | Intent | Intent macro-F1 | Seconds per call (T4) | Training time |
|---|---|---|---|---|---|
| Always predict the most common training value | 0.68 | 0.18 | 0.031 | n/a | n/a |
| Qwen3-1.7B, untrained | 0.40 | 0.61 | 0.595 | 0.91 | n/a |
| **Qwen3-1.7B, SFT on Haiku labels (published)** | **0.90** | **0.89** | **0.87** | **0.82** | 27 min |
| Qwen3-1.7B, SFT on rationale + labels | 0.88 | 0.84 | 0.779 | 2.22 | 31 min |
| Qwen3-4B, SFT on Haiku labels | 0.89 | 0.90 | 0.878 | 1.69 | 63 min |

| Field | Majority baseline | Untrained 1.7B | **SFT 1.7B** | Rationale 1.7B | SFT 4B |
|---|---|---|---|---|---|
| Intent | 0.18 | 0.61 | **0.89** | 0.84 | 0.90 |
| Sentiment at start | 0.58 | 0.62 | **0.86** | 0.82 | 0.84 |
| Sentiment at end | 0.61 | 0.46 | **0.91** | 0.92 | 0.91 |
| Resolved | 0.82 | 0.48 | **0.94** | 0.93 | 0.93 |
| Greeting | 0.87 | 0.00 | **0.98** | 0.98 | 0.99 |
| Verification | 0.75 | 0.47 | **0.82** | 0.77 | 0.79 |
| Empathy | 0.75 | 0.44 | **0.92** | 0.90 | 0.87 |
| Compliance disclosure | 0.88 | 0.12 | **0.89** | 0.87 | 0.90 |

The published model returned valid JSON on 100% of gold calls. The majority baseline was computed for this repo from the published data (`src/majority_baseline.py`).

![Per-field accuracy](figures/per_field_accuracy.png)

## What the results show

1. **The recipe transfers.** The same LoRA SFT recipe that worked for receipt extraction lifted every call field, from 0.40 to 0.90 on average, on a task with long inputs, judgement fields and skewed classes.
2. **Plain labels beat reasoning traces at this size.** Training on Haiku's rationale did not improve the judgement fields it was meant to help and nearly tripled time per call (2.22 s vs 0.82 s).
3. **A bigger model bought nothing.** Qwen3-4B scored 0.89, within noise of the 1.7B model, at twice the time per call and more than twice the training time.
4. **Gains are uneven against a trivial baseline.** Intent, sentiment, empathy and resolution are far above the majority-class baseline. Compliance disclosure (0.89 vs 0.88) and greeting (0.98 vs 0.87) are close to it because most calls share one value; their accuracy alone does not prove the model detects the rare case, and per-class recall needs to be measured before relying on them.
5. **Verification is the hardest field** (0.82). Deciding whether identity was checked *before* account details were discussed requires tracking order across the whole call.

## Limitations

- **Synthetic calls.** Transcripts were generated by Claude with simulated speech-to-text noise. Real calls carry genuine ASR errors, crosstalk, holds and transfers, so accuracy on production transcripts will be lower and must be re-measured.
- **Claude-adjudicated gold labels.** The test labels come from Haiku with Sonnet rulings, so this test set is not a fair benchmark for Claude models (circular), and no claim is made against them.
- **Small test set.** 100 calls: differences of about 3 points or less (for example 0.90 vs 0.89) are within noise.
- **Class skew.** Training intents range from 394 billing disputes to 25 general inquiries; rare intents and rare QA outcomes are less reliable.
- **Scores were transcribed, not re-run.** Raw replies from the evaluation run were not retained; see [`results/README.md`](results/README.md).
- **On-device performance not measured.** Latency is on a T4 GPU; unlike the receipt model, the call analyst was not benchmarked as a quantized laptop build.

## Repo layout

```
docs/        Technical report and product brief
notebooks/   The three pipeline stages (Colab / Kaggle)
src/         Scorer, majority baseline, model-card publisher
data/        1,500 synthetic calls (1,400 train / 100 test) with a dataset card
results/     Score tables for every evaluated model
figures/     Figures and the script that builds them
```

| Notebook | Runtime | What it does |
|---|---|---|
| `01_synthetic_data_and_gold_set.ipynb` | Colab, CPU | Schema, rubric, scenario grid, 1,500 transcripts, gold-set split and adjudication |
| `02_teacher_labelling.ipynb` | Colab, CPU | Haiku labels and rationales for the 1,400 training calls |
| `03_train_and_compare_models.ipynb` | Kaggle, T4 | Untrained floor, SFT on labels, SFT on rationale + labels, Qwen3-4B; publishes the winner |

Documentation:
- [`docs/technical-report.md`](docs/technical-report.md): task definition, data design, adjudication, training recipe, results, error analysis, limitations.
- [`docs/product-brief.md`](docs/product-brief.md): business problem, users, success criteria, decisions, rollout plan, risks.

## Reproducing

- **Data generation and labelling (notebooks 01, 02):** Colab with the secret `ANTHROPIC_API_KEY`. Outputs are checkpointed to Google Drive. To skip this step, use the published files in `data/`.
- **Training and evaluation (notebook 03):** Kaggle with a T4 GPU and the secret `HF_TOKEN` (only needed to push models). Attach a dataset containing `data/train.jsonl` and `data/test.jsonl`. Keys are never stored in code.
- **Majority baseline:** `python src/majority_baseline.py` (standard library only).
- **Model card:** `pip install huggingface_hub`, `hf auth login`, then `python src/publish_model_card.py` (or `--dry-run` to print it).
- **Figures:** `python figures/make_figures.py` (needs matplotlib).

## Models and data

On Hugging Face, under [chandranarvind](https://huggingface.co/chandranarvind):
- Model: [`qwen3-1.7b-call-analyst`](https://huggingface.co/chandranarvind/qwen3-1.7b-call-analyst), 8-field call analytics (0.90 average)
- Dataset: [`synthetic-support-calls`](https://huggingface.co/datasets/chandranarvind/synthetic-support-calls), the same 1,500 calls as `data/`

Licences: model Apache-2.0; dataset CC-BY-4.0. Call transcripts are synthetic and fictional, generated with Claude; email addresses were rewritten to `@example.com`.

## Related

- [chandranarvind/receipt-extraction-slm](https://github.com/chandranarvind/receipt-extraction-slm): the document-extraction work where this training recipe was first validated (fine-tuned 1.7B at 0.97 vs 0.91 for prompted Claude models), including distillation, ablations and on-device deployment.
- [chandranarvind/itinerary-evals](https://github.com/chandranarvind/itinerary-evals): companion repository on LLM evaluation.
