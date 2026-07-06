"use client";

import { useState } from "react";
import { ApiError, postQuery, type Mode, type QueryResponse } from "@/lib/api";
import { QueryBox } from "@/components/QueryBox";
import { ModeBadge } from "@/components/ModeBadge";
import { AnswerView } from "@/components/AnswerView";
import { LatencyReadout } from "@/components/LatencyReadout";

export default function Home() {
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(query: string, mode: Mode | null) {
    setLoading(true);
    setError(null);
    try {
      const response = await postQuery({ query, mode });
      setResult(response);
    } catch (err) {
      setResult(null);
      setError(err instanceof ApiError ? err.message : "Request failed. Is the backend running?");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="mx-auto flex min-h-full w-full max-w-2xl flex-1 flex-col gap-8 px-6 py-12">
      <header>
        <h1 className="text-2xl font-semibold text-zinc-900 dark:text-zinc-100">AnchorAG</h1>
        <p className="mt-1 text-sm text-zinc-500">
          Naive, hybrid, and agentic retrieval behind one interface — every claim traced back to
          a real source chunk.
        </p>
      </header>

      <QueryBox onSubmit={handleSubmit} loading={loading} />

      {error && (
        <div className="rounded-lg border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-800">
          {error}
        </div>
      )}

      {result && (
        <section className="space-y-5 rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <ModeBadge
              mode={result.mode}
              routed={result.routed_mode !== null}
              reasoning={result.routing_reasoning}
            />
            <LatencyReadout
              retrievalMs={result.retrieval_ms}
              rerankMs={result.rerank_ms}
              generationMs={result.generation_ms}
            />
          </div>

          {result.sub_questions && result.sub_questions.length > 0 && (
            <div className="rounded-lg bg-zinc-50 px-3 py-2 text-sm dark:bg-zinc-800/50">
              <div className="mb-1 font-medium text-zinc-600 dark:text-zinc-400">
                Decomposed into {result.sub_questions.length} sub-question
                {result.sub_questions.length > 1 ? "s" : ""}:
              </div>
              <ol className="list-inside list-decimal space-y-0.5 text-zinc-600 dark:text-zinc-400">
                {result.sub_questions.map((q, i) => (
                  <li key={i}>{q}</li>
                ))}
              </ol>
            </div>
          )}

          <AnswerView answer={result.answer} chunks={result.chunks} grounding={result.grounding} />
        </section>
      )}
    </div>
  );
}
