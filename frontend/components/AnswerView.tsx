"use client";

import { useState } from "react";
import type { ChunkResult, ClaimResult } from "@/lib/api";
import { parseAnswer } from "@/lib/citations";

const VERDICT_STYLES: Record<ClaimResult["verdict"], string> = {
  grounded: "border-grounded-dim text-grounded",
  synthesized: "border-flagged/40 text-flagged",
  unsupported: "border-unsupported/40 text-unsupported",
  uncited: "border-unsupported/40 text-unsupported",
  unknown_chunk: "border-unsupported/40 text-unsupported",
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
        className={`mx-0.5 rounded-sm border px-1 py-px align-super font-mono text-[0.6rem] tracking-wide transition-colors ${
          open
            ? "border-amber bg-amber/10 text-amber"
            : "border-line-strong text-muted hover:border-amber-dim hover:text-amber"
        }`}
        aria-expanded={open}
      >
        {chunkIds.map((id) => `#${id}`).join(",")}
      </button>
      {open && (
        <span className="absolute left-1/2 top-full z-10 mt-1.5 block w-96 max-w-[80vw] -translate-x-1/2 rounded-md border border-line-strong bg-surface-2 p-3 shadow-2xl shadow-black/60">
          {cited.length === 0 && (
            <span className="font-mono text-xs text-unsupported">
              Chunk not found in retrieved context.
            </span>
          )}
          {cited.map((chunk) => (
            <span key={chunk.chunk_id} className="mb-3 block last:mb-0">
              <span className="mb-1.5 block font-mono text-[0.65rem] tracking-wider text-amber">
                CHUNK #{chunk.chunk_id}
                <span className="text-faint">
                  {" "}
                  · paper {chunk.paper_id} · score {chunk.score.toFixed(3)}
                </span>
              </span>
              <span className="block max-h-48 overflow-y-auto pr-1 text-sm leading-relaxed text-paper/80">
                {chunk.text}
              </span>
            </span>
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
      {/* div, not p: the citation popover renders block-level content,
          which HTML forbids nesting inside a <p>. */}
      <div className="text-[1.05rem] leading-[1.75] text-paper">
        {segments.map((segment, i) =>
          segment.type === "text" ? (
            <span key={i}>{segment.text}</span>
          ) : (
            <CitationChip key={i} chunkIds={segment.chunkIds} chunks={chunks} />
          ),
        )}
      </div>

      <div
        className={`flex items-baseline gap-2 border-l-2 py-0.5 pl-3 font-mono text-xs ${
          grounding.all_grounded ? "border-grounded text-grounded" : "border-flagged text-flagged"
        }`}
      >
        <span className="tracking-widest">
          {grounding.all_grounded ? "✓ VERIFIED" : "⚠ PARTIAL"}
        </span>
        <span className="text-muted">
          {grounding.all_grounded
            ? `every claim anchored to a cited source chunk (${grounding.claims.length} checked)`
            : `${flagged.length} of ${grounding.claims.length} claims could not be verified against the cited sources`}
        </span>
      </div>

      {flagged.length > 0 && (
        <details className="text-sm">
          <summary className="cursor-pointer font-mono text-xs tracking-wider text-muted hover:text-paper">
            SHOW FLAGGED CLAIMS
          </summary>
          <ul className="mt-2 space-y-1.5">
            {flagged.map((claim, i) => (
              <li
                key={i}
                className={`rounded-sm border-l-2 bg-surface-2 py-1.5 pl-3 pr-2 ${VERDICT_STYLES[claim.verdict]}`}
              >
                <span className="mr-2 font-mono text-[0.6rem] uppercase tracking-widest">
                  {claim.verdict.replace("_", " ")}
                </span>
                <span className="text-paper/70">{claim.text}</span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}
