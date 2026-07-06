"use client";

import { useState } from "react";
import type { Mode } from "@/lib/api";

const MODE_OPTIONS: { value: Mode | ""; label: string }[] = [
  { value: "", label: "Auto (router decides)" },
  { value: "naive", label: "Naive" },
  { value: "hybrid", label: "Hybrid + Rerank" },
  { value: "agentic", label: "Agentic Multi-Hop" },
];

export function QueryBox({
  onSubmit,
  loading,
}: {
  onSubmit: (query: string, mode: Mode | null) => void;
  loading: boolean;
}) {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<Mode | "">("");

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!query.trim() || loading) return;
    onSubmit(query.trim(), mode || null);
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-3">
      <textarea
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        placeholder="Ask something about the ingested arXiv papers…"
        rows={3}
        className="w-full resize-none rounded-lg border border-zinc-300 bg-white p-3 text-sm text-zinc-800 focus:border-zinc-500 focus:outline-none dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200"
      />
      <div className="flex items-center justify-between gap-3">
        <select
          value={mode}
          onChange={(e) => setMode(e.target.value as Mode | "")}
          className="rounded-lg border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-700 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-300"
        >
          {MODE_OPTIONS.map((opt) => (
            <option key={opt.value} value={opt.value}>
              {opt.label}
            </option>
          ))}
        </select>
        <button
          type="submit"
          disabled={loading || !query.trim()}
          className="rounded-lg bg-zinc-900 px-5 py-2 text-sm font-medium text-white hover:bg-zinc-700 disabled:cursor-not-allowed disabled:opacity-40 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-zinc-300"
        >
          {loading ? "Thinking…" : "Ask"}
        </button>
      </div>
    </form>
  );
}
