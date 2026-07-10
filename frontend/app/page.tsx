"use client";

import { useEffect, useRef, useState } from "react";
import type { Mode, QueryResponse } from "@/lib/api";
import { streamQuery, type Stage } from "@/lib/stream";
import { AnswerView } from "@/components/AnswerView";
import { Composer } from "@/components/Composer";
import { ModeBadge } from "@/components/ModeBadge";
import { PipelineTrace, type TraceTimings } from "@/components/PipelineTrace";

interface Exchange {
  id: number;
  query: string;
  requestedMode: Mode | null;
  stage: Stage | null;
  routedMode: Mode | null;
  routingReasoning: string | null;
  subQuestions: string[] | null;
  timings: TraceTimings;
  streamed: string;
  response: QueryResponse | null;
  error: string | null;
}

const EXAMPLES = [
  "What is entanglement entropy?",
  "How does the Rényi divergence generalize relative entropy?",
  "Compare how different papers approach quantum phase transitions",
];

export default function Home() {
  const [exchanges, setExchanges] = useState<Exchange[]>([]);
  const [busy, setBusy] = useState(false);
  const nextId = useRef(0);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [exchanges]);

  function patch(id: number, update: Partial<Exchange> | ((e: Exchange) => Partial<Exchange>)) {
    setExchanges((prev) =>
      prev.map((e) => (e.id === id ? { ...e, ...(typeof update === "function" ? update(e) : update) } : e)),
    );
  }

  async function ask(query: string, mode: Mode | null) {
    const id = nextId.current++;
    setExchanges((prev) => [
      ...prev,
      {
        id,
        query,
        requestedMode: mode,
        stage: mode === null ? "routing" : "retrieving",
        routedMode: null,
        routingReasoning: null,
        subQuestions: null,
        timings: {},
        streamed: "",
        response: null,
        error: null,
      },
    ]);
    setBusy(true);
    try {
      await streamQuery(
        { query, mode },
        {
          onStage: (stage) => patch(id, { stage }),
          onRouted: (routedMode, routingReasoning) => patch(id, { routedMode, routingReasoning }),
          onRetrieved: (info) =>
            patch(id, {
              subQuestions: info.sub_questions,
              timings: { retrieval_ms: info.retrieval_ms, rerank_ms: info.rerank_ms },
            }),
          onToken: (text) => patch(id, (e) => ({ streamed: e.streamed + text })),
          onFinal: (response) =>
            patch(id, {
              response,
              stage: null,
              timings: {
                retrieval_ms: response.retrieval_ms,
                rerank_ms: response.rerank_ms,
                generation_ms: response.generation_ms,
              },
            }),
          onError: (detail) => patch(id, { error: detail, stage: null }),
        },
      );
    } catch {
      patch(id, { error: "Connection failed. Is the backend running?", stage: null });
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mx-auto flex min-h-dvh w-full max-w-3xl flex-1 flex-col px-5">
      <header className="flex items-baseline justify-between pb-6 pt-8">
        <h1 className="font-serif text-2xl tracking-tight text-paper">
          Anchor<span className="text-amber">AG</span>
        </h1>
        <span className="font-mono text-[0.62rem] tracking-widest text-faint">
          GROUNDED RETRIEVAL · 3 MODES · CITED OR FLAGGED
        </span>
      </header>

      <main className="flex flex-1 flex-col gap-8 pb-44">
        {exchanges.length === 0 && (
          <div className="rise-in mt-16 space-y-8 text-center">
            <p className="mx-auto max-w-md font-serif text-xl leading-relaxed text-muted">
              Ask a question against 400 arXiv papers. Watch the pipeline route, retrieve,
              generate, and <span className="text-paper">verify every claim</span> against its
              source.
            </p>
            <div className="flex flex-col items-center gap-2">
              {EXAMPLES.map((q) => (
                <button
                  key={q}
                  onClick={() => ask(q, null)}
                  className="rounded-sm border border-line px-3 py-1.5 font-serif text-sm text-muted transition-colors hover:border-amber-dim hover:text-amber"
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        )}

        {exchanges.map((e) => (
          <article key={e.id} className="rise-in space-y-4">
            <div className="flex items-baseline gap-3">
              <span className="shrink-0 font-mono text-[0.62rem] tracking-widest text-faint">
                QUERY
              </span>
              <p className="font-serif text-lg italic text-paper/90">{e.query}</p>
            </div>

            <div className="space-y-4 border-l border-line pl-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <PipelineTrace
                  stage={e.stage}
                  done={e.response !== null}
                  skippedRouting={e.requestedMode !== null}
                  timings={e.timings}
                  cached={e.response?.cached}
                />
                {(e.response || e.routedMode) && (
                  <ModeBadge
                    mode={(e.response?.mode ?? e.routedMode) as Mode}
                    routed={e.requestedMode === null}
                    reasoning={e.response?.routing_reasoning ?? e.routingReasoning}
                  />
                )}
              </div>

              {e.subQuestions && e.subQuestions.length > 0 && (
                <ol className="space-y-1 font-mono text-xs text-muted">
                  {e.subQuestions.map((q, i) => (
                    <li key={i}>
                      <span className="text-faint">↳ {i + 1}.</span> {q}
                    </li>
                  ))}
                </ol>
              )}

              {e.error && (
                <p className="border-l-2 border-unsupported pl-3 font-mono text-sm text-unsupported">
                  {e.error}
                </p>
              )}

              {e.response ? (
                <AnswerView
                  answer={e.response.answer}
                  chunks={e.response.chunks}
                  grounding={e.response.grounding}
                />
              ) : (
                e.streamed && (
                  <p className="stream-caret text-[1.05rem] leading-[1.75] text-paper/85">
                    {e.streamed.replace(/\[chunks?:[^\]]*\]/g, "")}
                  </p>
                )
              )}
            </div>
          </article>
        ))}
        <div ref={endRef} />
      </main>

      <div className="fixed inset-x-0 bottom-0 bg-gradient-to-t from-ink via-ink/95 to-transparent pb-5 pt-8">
        <div className="mx-auto w-full max-w-3xl px-5">
          <Composer onSubmit={ask} busy={busy} />
        </div>
      </div>
    </div>
  );
}
