// Mirrors the citation-block pattern the backend's grounding verifier
// parses (anchorag/grounding/verifier.py): one bracket, comma-separated
// chunk ids, "chunk" or "chunks" label — e.g. "[chunk:4]", "[chunk:4, chunk:5]".
const CITATION_BLOCK = /\[chunks?:\s*\d+(?:\s*,\s*(?:chunks?:\s*)?\d+)*\]/g;
const INT = /\d+/g;

export type AnswerSegment = { type: "text"; text: string } | { type: "citation"; chunkIds: number[] };

export function parseAnswer(answer: string): AnswerSegment[] {
  const segments: AnswerSegment[] = [];
  let lastIndex = 0;

  for (const match of answer.matchAll(CITATION_BLOCK)) {
    const start = match.index ?? 0;
    if (start > lastIndex) {
      segments.push({ type: "text", text: answer.slice(lastIndex, start) });
    }
    const chunkIds = [...match[0].matchAll(INT)].map((m) => Number(m[0]));
    segments.push({ type: "citation", chunkIds });
    lastIndex = start + match[0].length;
  }

  if (lastIndex < answer.length) {
    segments.push({ type: "text", text: answer.slice(lastIndex) });
  }

  return segments;
}
