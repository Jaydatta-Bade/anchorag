import type { Mode } from "@/lib/api";

const MODE_STYLES: Record<Mode, string> = {
  naive: "bg-blue-100 text-blue-800 border-blue-300",
  hybrid: "bg-purple-100 text-purple-800 border-purple-300",
  agentic: "bg-amber-100 text-amber-800 border-amber-300",
};

const MODE_LABELS: Record<Mode, string> = {
  naive: "Naive",
  hybrid: "Hybrid + Rerank",
  agentic: "Agentic Multi-Hop",
};

export function ModeBadge({
  mode,
  routed,
  reasoning,
}: {
  mode: Mode;
  routed: boolean;
  reasoning?: string | null;
}) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <span
        className={`inline-flex items-center rounded-full border px-3 py-1 text-sm font-medium ${MODE_STYLES[mode]}`}
      >
        {MODE_LABELS[mode]}
      </span>
      {routed && (
        <span className="text-xs text-zinc-500">
          auto-routed{reasoning ? ` — ${reasoning}` : ""}
        </span>
      )}
    </div>
  );
}
