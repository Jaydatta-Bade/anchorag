export type Mode = "naive" | "hybrid" | "agentic";

export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
}

export interface QueryRequest {
  query: string;
  k?: number;
  mode?: Mode | null;
  history?: ChatTurn[];
}

export interface ChunkResult {
  chunk_id: number;
  paper_id: number;
  chunk_index: number;
  text: string;
  score: number;
}

export interface ClaimResult {
  text: string;
  cited_ids: number[];
  verdict: "grounded" | "synthesized" | "unsupported" | "uncited" | "unknown_chunk";
  support_score: number;
}

export interface GroundingResult {
  all_grounded: boolean;
  claims: ClaimResult[];
}

export interface QueryResponse {
  answer: string;
  mode: Mode;
  routed_mode: Mode | null;
  routing_reasoning: string | null;
  sub_questions: string[] | null;
  chunks: ChunkResult[];
  grounding: GroundingResult;
  retrieval_ms: number;
  rerank_ms: number;
  generation_ms: number;
  cached: boolean;
}

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export interface CorpusStats {
  papers: number;
  chunks: number;
}

/** Live corpus size; null when the backend is unreachable. */
export async function fetchStats(): Promise<CorpusStats | null> {
  try {
    const response = await fetch(`${API_URL}/stats`);
    if (!response.ok) return null;
    return response.json();
  } catch {
    return null;
  }
}

export async function postQuery(request: QueryRequest): Promise<QueryResponse> {
  const response = await fetch(`${API_URL}/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });

  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new ApiError(body?.detail ?? `Request failed (${response.status})`, response.status);
  }

  return response.json();
}
