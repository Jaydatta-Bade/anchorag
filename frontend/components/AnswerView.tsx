"use client";

import { useState } from "react";
import type { ChunkResult, ClaimResult } from "@/lib/api";
import { parseAnswer } from "@/lib/citations";

const VERDICT_STYLES: Record<ClaimResult["verdict"], string> = {
  grounded: "border-emerald-300 bg-emerald-50 text-emerald-800",
  synthesized: "border-amber-300 bg-amber-50 text-amber-800",
  unsupported: "border-red-300 bg-red-50 text-red-800",
  uncited: "border-red-300 bg-red-50 text-red-800",
  unknown_chunk: "border-red-300 bg-red-50 text-red-800",
};

function CitationChip({ chunkIds, chunks }: { chunkIds: number[]; chunks: ChunkResult[] }) {
  const [open, setOpen] = useState(false);
  const cited = chunkIds
    .map((id) => chunks.find((c) => c.chunk_id === id))
    .filter((c): c is ChunkResult => c !== undefined);

  return (
    <span className="relative inline-block">
      <button
        onClick={() => setOpen((o) => !o)}
        className="mx-0.5 rounded bg-zinc-200 px-1.5 py-0.5 align-super text-[0.65rem] font-semibold text-zinc-700 hover:bg-zinc-300 dark:bg-zinc-700 dark:text-zinc-200 dark:hover:bg-zinc-600"
        aria-expanded={open}
      >
        {chunkIds.map((id) => `#${id}`).join(",")}
      </button>
      {open && (
        <span className="absolute left-0 top-full z-10 mt-1 block w-80 rounded-lg border border-zinc-200 bg-white p-3 text-sm normal-case shadow-lg dark:border-zinc-700 dark:bg-zinc-900">
          {cited.length === 0 && (
            <span className="text-red-600">Chunk not found in retrieved context.</span>
          )}
          {cited.map((chunk) => (
            <div key={chunk.chunk_id} className="mb-2 last:mb-0">
              <div className="mb-1 text-xs font-medium text-zinc-500">
                chunk #{chunk.chunk_id} · paper #{chunk.paper_id} · score{" "}
                {chunk.score.toFixed(3)}
              </div>
              <p className="text-zinc-700 dark:text-zinc-300">{chunk.text}</p>
            </div>
          ))}
        </span>
      )}
    </span>
  );
}

export function AnswerView({
  answer,
  chunks,
  grounding,
}: {
  answer: string;
  chunks: ChunkResult[];
  grounding: { all_grounded: boolean; claims: ClaimResult[] };
}) {
  const segments = parseAnswer(answer);
  const flagged = grounding.claims.filter((c) => c.verdict !== "grounded");

  return (
    <div className="space-y-4">
      {/* div, not p: the citation popover below renders block-level
          content (div/p), which HTML forbids nesting inside a <p>. */}
      <div className="leading-relaxed text-zinc-800 dark:text-zinc-200">
        {segments.map((segment, i) =>
          segment.type === "text" ? (
            <span key={i}>{segment.text}</span>
          ) : (
            <CitationChip key={i} chunkIds={segment.chunkIds} chunks={chunks} />
          ),
        )}
      </div>

      <div
        className={`rounded-lg border px-3 py-2 text-sm ${
          grounding.all_grounded
            ? "border-emerald-300 bg-emerald-50 text-emerald-800"
            : "border-amber-300 bg-amber-50 text-amber-800"
        }`}
      >
        {grounding.all_grounded
          ? "✓ Every claim in this answer is grounded in a cited source chunk."
          : `⚠ ${flagged.length} of ${grounding.claims.length} claim(s) could not be fully verified against the cited sources.`}
      </div>

      {flagged.length > 0 && (
        <details className="text-sm">
          <summary className="cursor-pointer font-medium text-zinc-600 dark:text-zinc-400">
            Show flagged claims
          </summary>
          <ul className="mt-2 space-y-2">
            {flagged.map((claim, i) => (
              <li
                key={i}
                className={`rounded border px-2 py-1.5 ${VERDICT_STYLES[claim.verdict]}`}
              >
                <span className="mr-2 rounded bg-white/60 px-1.5 py-0.5 text-xs font-semibold uppercase tracking-wide dark:bg-black/20">
                  {claim.verdict.replace("_", " ")}
                </span>
                {claim.text}
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}
