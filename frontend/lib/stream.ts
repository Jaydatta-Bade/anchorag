import type { Mode, QueryRequest, QueryResponse } from "@/lib/api";

export type Stage = "condensing" | "routing" | "retrieving" | "generating" | "verifying";

export interface StreamCallbacks {
  onStage: (stage: Stage) => void;
  onCondensed?: (query: string) => void;
  onRouted: (mode: Mode, reasoning: string) => void;
  onRetrieved: (info: {
    n_chunks: number;
    retrieval_ms: number;
    rerank_ms: number;
    sub_questions: string[] | null;
  }) => void;
  onToken: (text: string) => void;
  onFinal: (response: QueryResponse) => void;
  onError: (detail: string) => void;
}

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

/** POST /query/stream and dispatch its server-sent events. */
export async function streamQuery(request: QueryRequest, callbacks: StreamCallbacks) {
  const response = await fetch(`${API_URL}/query/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
  if (!response.ok || !response.body) {
    const body = await response.json().catch(() => null);
    callbacks.onError(body?.detail ?? `Request failed (${response.status})`);
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const dispatch = (block: string) => {
    let event = "";
    let data = "";
    for (const line of block.split("\n")) {
      if (line.startsWith("event: ")) event = line.slice(7).trim();
      else if (line.startsWith("data: ")) data += line.slice(6);
    }
    if (!event || !data) return;
    const payload = JSON.parse(data);
    switch (event) {
      case "stage":
        callbacks.onStage(payload.stage);
        break;
      case "condensed":
        callbacks.onCondensed?.(payload.query);
        break;
      case "routed":
        callbacks.onRouted(payload.mode, payload.reasoning);
        break;
      case "retrieved":
        callbacks.onRetrieved(payload);
        break;
      case "token":
        callbacks.onToken(payload.text);
        break;
      case "final":
        callbacks.onFinal(payload);
        break;
      case "error":
        callbacks.onError(payload.detail);
        break;
    }
  };

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    // SSE frames are separated by a blank line.
    for (;;) {
      const split = buffer.indexOf("\n\n");
      if (split === -1) break;
      dispatch(buffer.slice(0, split));
      buffer = buffer.slice(split + 2);
    }
  }
}
