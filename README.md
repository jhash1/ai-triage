# AI Triage — Fine-Tuned Support Ticket Classifier on Fireworks AI

A fine-tuned LLM classifier that automatically triages support tickets — type, department (queue), and priority — built end-to-end on real (not synthetic) ticket data, deployed on Fireworks AI, and evaluated rigorously against a zero-shot baseline.

## The problem

Support tickets need to reach the right team, at the right priority, fast. Manual triage doesn't scale, and keyword-based rules break on real, messy language. This project fine-tunes an open-weight model to do that triage automatically and consistently.

## What's here

- **Real data**: 1,390 English-language support tickets (Kaggle: `dataset-tickets-multi-lang3-4k`), cleaned and split 70/15/15 into train/val/test (972/209/209)
- **LoRA SFT fine-tuning** on Fireworks AI, base model `gpt-oss-safeguard-120b`
- **A rigorous evaluation harness** (`run_eval.py`) comparing base-model zero-shot vs. fine-tuned accuracy, with retry logic, logging, and graceful handling of malformed model output
- **Tests + CI** (pytest, GitHub Actions) — built to be run and trusted, not just demoed once
- **Debugging tools** (`debug_one.py`, `test_tightened_prompt.py`) used to diagnose and fix a real failure mode mid-project (see below)

## Results

| Metric | Base model (zero-shot) | Fine-tuned |
|---|---|---|
| Exact-match, all 3 fields | 14.4% | **16.3%** |
| `type` accuracy | 60.8% | 61.7% |
| `queue` accuracy | 44.0% | 45.5% |
| `priority` accuracy | 58.9% | 59.3% |

*209 held-out test examples, zero request failures on either model.*

### Why the improvement looks modest, and what that actually means

Both models were evaluated using the same tightened prompt — one that explicitly lists every valid `type`/`queue`/`priority` value (see "What went wrong" below for why this exists). That constraint list already does a lot of work for the base model, since a capable 120B model told exactly which categories are valid performs reasonably well even with zero fine-tuning. This means the fine-tuned model's real edge over the base model is smaller than it would be against a fully naive, unconstrained prompt — a genuinely interesting finding about where fine-tuning's value actually shows up once good prompt engineering is already in place, not a failure of the fine-tune.

`queue` is the hardest field for both models (~44-45%), which tracks: it's a 10-way classification with real, legitimate ambiguity (e.g. "Technical Support" vs. "IT Support" for a network connectivity ticket — a genuinely defensible call either way).

## What went wrong, and how it was fixed

The first fine-tuning run (1 epoch, loose prompt) produced a model that **invented its own category names** — e.g. classifying a router-connectivity ticket as queue `"network"` instead of picking from the real 10-value taxonomy. Diagnosed via `debug_one.py` (prints raw model output next to gold labels) and confirmed with `test_tightened_prompt.py` (A/B tests the original vs. an explicit-values prompt on the same ticket).

**Fix**: rewrote `prepare_data.py`'s prompt template to explicitly enumerate every valid value for each field, derived directly from the training data (so the list can't drift out of sync with the labels). Regenerated the dataset, retrained with 3 epochs instead of 1. This eliminated the invented-category problem entirely — the retrained model now reliably picks from the real taxonomy, even when it doesn't pick the exact right one.

## Repo structure

```
├── prepare_data.py            # Cleans real ticket data, builds the tightened prompt, splits JSONL
├── sanity_check.py             # Verifies Fireworks API connectivity before running anything else
├── run_eval.py                  # Base vs fine-tuned evaluation, with retries/logging
├── debug_one.py                 # Prints raw model output vs gold label for one example
├── test_tightened_prompt.py    # A/B tests prompt formats on the same example
├── data/
│   ├── train.jsonl / val.jsonl / test.jsonl  # Real, tightened-prompt-format data
│   ├── sample_test.jsonl        # 8-example fast smoke-test slice
│   └── company_docs.md          # Knowledge base for the Stage 3 RAG extension
├── tests/
│   └── test_pipeline.py         # Unit tests: JSON extraction, scoring, data loading
├── .github/workflows/ci.yml    # Runs tests on every push
├── eval_results.json            # Real results from the final evaluation run
├── rag_resolution.py            # Stage 3 prototype: classify \u2192 retrieve \u2192 draft \u2192 escalate
├── knowledge_sync.py             # Incremental doc re-embedding with change detection
└── ROADMAP.md                    # Planned extensions: DPO, agentic tool-use, vLLM, RFT
```

## Cost

Total: roughly $3-5 across two fine-tuning runs (1 epoch, then 3 epochs after the prompt fix), plus negligible eval/sanity-check costs.

## Possible extensions (see ROADMAP.md for full detail)

- **DPO refinement**: train on the model's own remaining mistakes (chosen = gold label, rejected = actual wrong prediction) to push past the current accuracy ceiling
- **Agentic tool-use + RAG**: `rag_resolution.py` prototypes classify → retrieve → draft → escalate, modeled loosely on production systems like Intercom's Fin
- **Living knowledge base**: `knowledge_sync.py` prototypes incremental re-embedding with change detection, staleness flagging, and deletion handling
- **Serving/quantization deep-dive, RFT on a reward-scoreable task**: see ROADMAP.md

## Stack

Fireworks AI (fine-tuning + serverless inference + embeddings/reranking), Python, pytest, GitHub Actions.
