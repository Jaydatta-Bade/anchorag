import type { Stage } from "@/lib/stream";

const STAGES: { key: Stage; label: string }[] = [
  { key: "routing", label: "ROUTE" },
  { key: "retrieving", label: "RETRIEVE" },
  { key: "generating", label: "GENERATE" },
  { key: "verifying", label: "VERIFY" },
];

export interface TraceTimings {
  retrieval_ms?: number;
  rerank_ms?: number;
  generation_ms?: number;
}

/** The live instrument readout: which pipeline stage is running, which are
 * done, and the measured cost of each once it lands. */
export function PipelineTrace({
  stage,
  done,
  skippedRouting,
  timings,
  cached,
}: {
  stage: Stage | null;
  done: boolean;
  skippedRouting: boolean;
  timings: TraceTimings;
  cached?: boolean;
}) {
  const activeIndex = stage ? STAGES.findIndex((s) => s.key === stage) : done ? STAGES.length : -1;

  const timingFor = (key: Stage): string | null => {
    if (key === "retrieving" && timings.retrieval_ms !== undefined) {
      const total = timings.retrieval_ms + (timings.rerank_ms ?? 0);
      return `${total.toFixed(0)}ms`;
    }
    if (key === "generating" && timings.generation_ms !== undefined) {
      return `${timings.generation_ms.toFixed(0)}ms`;
    }
    return null;
  };

  return (
    <div className="flex flex-wrap items-center gap-x-1 gap-y-2 font-mono text-[0.65rem] tracking-wider">
      {cached && (
        <span className="mr-2 rounded-sm border border-amber-dim px-1.5 py-0.5 text-amber">
          CACHE HIT
        </span>
      )}
      {STAGES.map(({ key, label }, i) => {
        const isSkipped = key === "routing" && skippedRouting;
        const isDone = done || i < activeIndex || (isSkipped && activeIndex > 0);
        const isActive = !done && i === activeIndex && !isSkipped;
        const ms = timingFor(key);
        return (
          <span key={key} className="flex items-center gap-x-1">
            {i > 0 && <span className="mx-1 text-faint">──</span>}
            <span
              className={`inline-block h-1.5 w-1.5 rounded-full ${
                isActive
                  ? "stage-active bg-amber"
                  : isDone
                    ? "bg-grounded"
                    : isSkipped
                      ? "bg-faint"
                      : "bg-line-strong"
              }`}
            />
            <span
              className={
                isActive
                  ? "text-amber"
                  : isDone
                    ? "text-muted"
                    : isSkipped
                      ? "text-faint line-through"
                      : "text-faint"
              }
            >
              {label}
            </span>
            {ms && <span className="text-faint">{ms}</span>}
          </span>
        );
      })}
    </div>
  );
}
