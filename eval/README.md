# Evaluation harness

Golden-dataset generation and benchmarking for all three retrieval modes.
See CLAUDE.md Phase 7 for the design rationale; `metrics.py` documents each
metric's exact definition.

## Status (2026-07-07): complete

Golden dataset (50 queries: 25 simple, 15 complex, 10 multi-hop, synthesized
by GPT from real corpus chunks) generated, and all three modes benchmarked
against it — 149/150 mode x query combinations completed (one transient
`RemoteProtocolError` from the OpenAI API, logged and skipped per the
fail-loud/skip-one-query policy in `run_benchmarks.py`).

Getting a reliable provider took two attempts: an earlier run with Gemini
and Moonshot/Kimi stalled indefinitely (Gemini's free tier hard-caps at
~20 requests/day; Moonshot's Kimi failed 60-75% of individual calls for
reasons that didn't resolve in-session). Adding OpenAI (`gpt-5.4-mini`) as
the top-priority provider in `anchorag/llm/client.py`'s `build_llm()`
precedence chain resolved it. A first pass at `--concurrency 5` still lost
33/150 combinations to connection drops under load (agentic mode issues
several LLM calls per query, so 5 concurrent agentic queries meant far more
than 5 simultaneous connections); dropping to `--concurrency 2` brought
completion to 149/150.

### Results — Stage 1 corpus (`benchmark-20260706T210420Z.json`)

| Mode    | n  | Precision | Recall | Faithfulness | Citation Acc | Retrieval | Rerank | Generation |
|---------|----|-----------|--------|--------------|---------------|-----------|--------|------------|
| Naive   | 50 | 0.756     | 0.920  | 0.750        | 0.982         | 3.3s      | —      | 6.9s       |
| Hybrid  | 50 | 0.840     | 0.930  | 0.720        | 0.977         | 3.4s      | 11.9s  | 5.5s       |
| Agentic | 49 | 0.752     | 0.980  | 0.768        | 1.000         | 24.1s     | 0.7s   | 6.5s       |

Read alongside the design intent: Hybrid's RRF+rerank narrows to the most
precise chunks (highest precision) at the cost of ~12s of reranking latency.
Agentic's query decomposition finds more of the right source material across
multiple papers (highest recall, perfect citation accuracy) at the cost of
~24s retrieval latency from its multi-hop sub-question round-trips. Naive is
fastest but weakest on precision, as expected for a single dense pass.

Faithfulness sits in the 0.72-0.77 range across all three modes — this is a
real finding, not a target to hand-wave past. The eval log shows grounding
correctly flagging many multi-hop answers as `unsupported`/`uncited` rather
than letting the LLM silently stitch together claims from two unrelated
source papers — exactly the failure mode CLAUDE.md's grounding layer exists
to catch. This is good README "failure modes considered" material for
Phase 11.

## Running

```bash
# 1. Generate the golden dataset (only needs to run once; committed after)
uv run python -m eval.golden_dataset.generate_dataset \
    --n-simple 25 --n-complex 15 --n-multi-hop 10 --concurrency 5

# 2. Run all three modes against it, score, and write eval/results/*.json
uv run python -m eval.run_benchmarks --k 5 --concurrency 2
```

`--concurrency` bounds simultaneous LLM calls. OpenAI tolerates more than
Moonshot/Kimi (whose org-level cap is 3), but keep it at 2 for
`run_benchmarks` specifically — agentic-mode queries issue several LLM calls
each, so concurrency multiplies fast and a value of 5 measurably increased
dropped connections in practice (see above).
