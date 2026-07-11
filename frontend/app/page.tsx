"use client";

import { useEffect, useRef, useState } from "react";
import {
  fetchStats,
  type ChatTurn,
  type CorpusStats,
  type Mode,
  type QueryResponse,
} from "@/lib/api";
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
  condensedQuery: string | null;
  routedMode: Mode | null;
  routingReasoning: string | null;
  subQuestions: string[] | null;
  timings: TraceTimings;
  streamed: string;
  response: QueryResponse | null;
  error: string | null;
}

/** The thread so far, as the backend expects it — completed turns only. */
function buildHistory(exchanges: Exchange[]): ChatTurn[] {
  return exchanges
    .filter((e) => e.response !== null)
    .flatMap((e): ChatTurn[] => [
      { role: "user", content: e.query },
      { role: "assistant", content: e.response!.answer },
    ]);
}

const EXAMPLES = [
  "What is entanglement entropy?",
  "How does the Rényi divergence generalize relative entropy?",
  "What is community detection in networks?",
  "How are black hole perturbations described mathematically?",
  "Compare how different papers approach quantum phase transitions",
];

export default function Home() {
  const [exchanges, setExchanges] = useState<Exchange[]>([]);
  const [busy, setBusy] = useState(false);
  const [stats, setStats] = useState<CorpusStats | null>(null);
  const nextId = useRef(0);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    fetchStats().then(setStats);
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [exchanges]);

  function patch(id: number, update: Partial<Exchange> | ((e: Exchange) => Partial<Exchange>)) {
    setExchanges((prev) =>
      prev.map((e) =>
        e.id === id ? { ...e, ...(typeof update === "function" ? update(e) : update) } : e,
      ),
    );
  }

  async function ask(query: string, mode: Mode | null) {
    const id = nextId.current++;
    const history = buildHistory(exchanges);
    setExchanges((prev) => [
      ...prev,
      {
        id,
        query,
        requestedMode: mode,
        stage: history.length > 0 ? "condensing" : mode === null ? "routing" : "retrieving",
        condensedQuery: null,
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
        { query, mode, history },
        {
          onStage: (stage) => patch(id, { stage }),
          onCondensed: (condensedQuery) => patch(id, { condensedQuery }),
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

  const corpusLine = stats
    ? `${stats.papers.toLocaleString()} arXiv papers · ${stats.chunks.toLocaleString()} chunks`
    : "arXiv corpus";
  const placeholder = stats ? `Ask the corpus — ${corpusLine}…` : "Ask the corpus…";

  return (
    <div className="mx-auto flex min-h-dvh w-full max-w-2xl flex-1 flex-col px-4">
      <header className="flex items-baseline justify-between pb-4 pt-6">
        <h1 className="font-serif text-xl tracking-tight text-paper">
          Anchor<span className="text-amber">AG</span>
        </h1>
        <span className="font-mono text-[0.6rem] tracking-widest text-faint">{corpusLine}</span>
      </header>

      <main className="flex flex-1 flex-col gap-5 pb-44">
        {exchanges.length === 0 && (
          <div className="rise-in mt-12 space-y-7 text-center">
            <div className="mx-auto max-w-md space-y-3">
              <p className="font-serif text-lg leading-relaxed text-muted">
                Ask anything about the corpus. Every claim in every answer is{" "}
                <span className="text-paper">verified against its source</span> — or flagged.
              </p>
              <p className="font-serif text-sm leading-relaxed text-faint">
                The corpus is full-text arXiv research papers — quantum physics and entanglement,
                condensed matter and superconductivity, black holes, high-energy physics, and
                complex networks. Simple questions route to fast retrieval; comparative,
                multi-paper questions escalate to agentic multi-hop.
              </p>
            </div>
            <div className="flex flex-col items-center gap-2">
              <span className="font-mono text-[0.6rem] tracking-widest text-faint">
                TRY ONE OF THESE
              </span>
              {EXAMPLES.map((q) => (
                <button
                  key={q}
                  onClick={() => ask(q, null)}
                  className="rounded-full border border-line px-4 py-1.5 font-serif text-sm text-muted transition-colors hover:border-amber-dim hover:text-amber"
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        )}

        {exchanges.map((e) => (
          <div key={e.id} className="rise-in space-y-3">
            {/* user bubble */}
            <div className="flex justify-end">
              <p className="max-w-[85%] rounded-2xl rounded-br-sm bg-amber/10 px-4 py-2.5 font-serif text-[1.02rem] leading-relaxed text-paper">
                {e.query}
              </p>
            </div>

            {/* assistant bubble */}
            <div className="flex justify-start">
              <div className="w-full max-w-[95%] space-y-3 rounded-2xl rounded-bl-sm border border-line bg-surface px-4 py-3.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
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

                {e.condensedQuery && (
                  <p className="font-mono text-[0.7rem] text-muted">
                    <span className="text-faint">interpreted as:</span> {e.condensedQuery}
                  </p>
                )}

                {e.subQuestions && e.subQuestions.length > 0 && (
                  <ol className="space-y-1 font-mono text-[0.7rem] text-muted">
                    {e.subQuestions.map((q, i) => (
                      <li key={i}>
                        <span className="text-faint">↳</span> {q}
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
                ) : e.streamed ? (
                  <p className="stream-caret text-[1.02rem] leading-[1.7] text-paper/85">
                    {e.streamed.replace(/\[chunks?:[^\]]*\]/g, "")}
                  </p>
                ) : (
                  !e.error && (
                    <p className="font-mono text-xs text-faint">
                      {e.stage === "condensing" && "reading the conversation…"}
                      {e.stage === "routing" && "choosing a retrieval strategy…"}
                      {e.stage === "retrieving" && "searching the corpus…"}
                      {e.stage === "generating" && "writing…"}
                      {e.stage === "verifying" && "verifying claims against sources…"}
                    </p>
                  )
                )}
              </div>
            </div>
          </div>
        ))}
        <div ref={endRef} />
      </main>

      <div className="fixed inset-x-0 bottom-0 bg-gradient-to-t from-ink via-ink/95 to-transparent pb-4 pt-8">
        <div className="mx-auto w-full max-w-2xl px-4">
          <Composer onSubmit={ask} busy={busy} placeholder={placeholder} />
        </div>
      </div>
    </div>
  );
}
