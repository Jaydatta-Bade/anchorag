# Evaluation harness

Golden-dataset generation and benchmarking for all three retrieval modes.
See CLAUDE.md Phase 7 for the design rationale; `metrics.py` documents each
metric's exact definition.

## Status (2026-07-06)

The harness itself is built and unit-tested (pure metric functions, retry
logic, crash resilience). **The live run — generating the 50-query golden
dataset and executing all 150 mode x query combinations — has not
completed yet.** Both available LLM providers were unreliable in the same
session: Gemini's free tier hard-caps at ~20 requests/day (exhausted
immediately), and Moonshot's Kimi API failed roughly 60-75% of individual
calls for reasons that didn't resolve within the session (not a
concurrency-limit artifact — verified with fully sequential calls, one at
a time, still failing at that rate). Retry/skip logic handles this
correctly, it's just slow when the provider itself is this unreliable.

**To resume**: re-run when the provider is more stable, or add a
different provider (OpenAI/Anthropic) to `anchorag/llm/client.py` — the
`build_llm()` precedence chain in that file exists for exactly this kind
of provider swap.

## Running

```bash
# 1. Generate the golden dataset (only needs to run once; committed after)
uv run python -m eval.golden_dataset.generate_dataset \
    --n-simple 25 --n-complex 15 --n-multi-hop 10 --concurrency 1

# 2. Run all three modes against it, score, and write eval/results/*.json
uv run python -m eval.run_benchmarks --k 5 --concurrency 1
```

`--concurrency` bounds simultaneous LLM calls — keep it low (1-2) for
Moonshot/Kimi, since the account's org-level concurrency cap is 3.
