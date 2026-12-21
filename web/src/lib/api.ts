/**
 * Client for the FinSight API's SSE query endpoint.
 *
 * Requests go to /api/v1/query on the Next.js origin; next.config.ts rewrites
 * /api/* to the FastAPI backend (BACKEND_URL), so no CORS setup is needed.
 */

export interface Citation {
  ticker: string;
  section: string;
  filing_date: string;
  accession_number: string;
  excerpt: string;
}

export interface QueryMeta {
  citations: Citation[];
  grounded: boolean;
  route: string;
  cached: boolean;
}

export type StreamEvent =
  | { type: "progress"; node: string; label: string }
  | { type: "token"; token: string }
  | ({ type: "done" } & QueryMeta);

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status?: number,
    public readonly code?: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

const QUERY_URL = "/api/v1/query";

async function errorFromResponse(res: Response): Promise<ApiError> {
  let message = `Request failed (${res.status})`;
  let code: string | undefined;
  try {
    const body = await res.json();
    if (typeof body?.message === "string") message = body.message;
    else if (typeof body?.detail === "string") message = body.detail;
    else if (Array.isArray(body?.detail) && body.detail[0]?.msg) message = body.detail[0].msg;
    code = body?.error;
  } catch {
    /* non-JSON error body */
  }
  if (res.status === 429) message = "Too many requests — please wait a moment and retry.";
  return new ApiError(message, res.status, code);
}

/** Parse one SSE `data:` payload into a StreamEvent (or null for [DONE]/unknown). */
export function parseEvent(data: string): StreamEvent | null {
  if (data === "[DONE]") return null;
  const payload = JSON.parse(data);
  if (payload.error) throw new ApiError(payload.error, undefined, payload.code);
  if (payload.progress) return { type: "progress", ...payload.progress };
  if (typeof payload.token === "string") return { type: "token", token: payload.token };
  if (payload.done) {
    return {
      type: "done",
      citations: payload.citations ?? [],
      grounded: Boolean(payload.grounded),
      route: payload.route ?? "",
      cached: Boolean(payload.cached),
    };
  }
  return null;
}

/** POST a question and yield parsed SSE events until the stream ends. */
export async function* streamQuery(
  question: string,
  sessionId?: string,
  signal?: AbortSignal,
): AsyncGenerator<StreamEvent> {
  const res = await fetch(QUERY_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ question, session_id: sessionId, stream: true }),
    signal,
  });
  if (!res.ok) throw await errorFromResponse(res);
  if (!res.body) throw new ApiError("Empty response from server");

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    // SSE events are separated by a blank line; keep any partial event buffered.
    let sep: number;
    while ((sep = buffer.indexOf("\n\n")) !== -1) {
      const rawEvent = buffer.slice(0, sep);
      buffer = buffer.slice(sep + 2);
      const data = rawEvent
        .split("\n")
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).trimStart())
        .join("\n");
      if (!data) continue;
      if (data === "[DONE]") return;
      const event = parseEvent(data);
      if (event) yield event;
    }
  }
}
