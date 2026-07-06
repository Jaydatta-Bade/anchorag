export function LatencyReadout({
  retrievalMs,
  rerankMs,
  generationMs,
}: {
  retrievalMs: number;
  rerankMs: number;
  generationMs: number;
}) {
  const total = retrievalMs + rerankMs + generationMs;
  const stages: [string, number][] = [
    ["retrieval", retrievalMs],
    ["rerank", rerankMs],
    ["generation", generationMs],
  ];

  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-zinc-500">
      <span className="font-medium text-zinc-600 dark:text-zinc-400">
        {total.toFixed(0)}ms total
      </span>
      {stages
        .filter(([, ms]) => ms > 0)
        .map(([label, ms]) => (
          <span key={label}>
            {label} {ms.toFixed(0)}ms
          </span>
        ))}
    </div>
  );
}
