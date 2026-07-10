import type { Mode } from "@/lib/api";

const MODE_STYLES: Record<Mode, { label: string; className: string }> = {
  naive: { label: "NAIVE", className: "border-naive/40 text-naive" },
  hybrid: { label: "HYBRID+RERANK", className: "border-hybrid/40 text-hybrid" },
  agentic: { label: "AGENTIC MULTI-HOP", className: "border-agentic/40 text-agentic" },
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
  const { label, className } = MODE_STYLES[mode];
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-sm border px-2 py-0.5 font-mono text-[0.65rem] tracking-widest ${className}`}
      title={reasoning ?? undefined}
    >
      {label}
      {routed && <span className="tracking-normal text-faint">· routed</span>}
    </span>
  );
}
