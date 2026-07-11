"use client";

import { useState } from "react";
import type { Mode } from "@/lib/api";

const MODES: { value: Mode | null; label: string }[] = [
  { value: null, label: "AUTO" },
  { value: "naive", label: "NAIVE" },
  { value: "hybrid", label: "HYBRID" },
  { value: "agentic", label: "AGENTIC" },
];

export function Composer({
  onSubmit,
  busy,
  placeholder = "Ask the corpus…",
}: {
  onSubmit: (query: string, mode: Mode | null) => void;
  busy: boolean;
  placeholder?: string;
}) {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<Mode | null>(null);

  function submit() {
    const trimmed = query.trim();
    if (!trimmed || busy) return;
    onSubmit(trimmed, mode);
    setQuery("");
  }

  return (
    <div className="rounded-lg border border-line bg-surface shadow-2xl shadow-black/40">
      <textarea
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            submit();
          }
        }}
        rows={2}
        placeholder={placeholder}
        className="w-full resize-none bg-transparent px-4 pt-3.5 font-serif text-[1.02rem] leading-relaxed text-paper placeholder:text-faint focus:outline-none"
      />
      <div className="flex items-center justify-between gap-3 px-3 pb-2.5">
        <div className="flex items-center gap-1 font-mono text-[0.62rem] tracking-widest">
          {MODES.map(({ value, label }) => (
            <button
              key={label}
              onClick={() => setMode(value)}
              className={`rounded-sm px-2 py-1 transition-colors ${
                mode === value
                  ? "bg-amber/15 text-amber"
                  : "text-faint hover:bg-surface-2 hover:text-muted"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
        <button
          onClick={submit}
          disabled={busy || !query.trim()}
          className="rounded-sm bg-amber px-4 py-1.5 font-mono text-xs font-semibold tracking-widest text-ink transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-30"
        >
          {busy ? "WORKING" : "ASK ↵"}
        </button>
      </div>
    </div>
  );
}
