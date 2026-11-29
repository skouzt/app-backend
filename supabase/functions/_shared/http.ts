// Errors, logging and helpers shared by every function.
//
// Error bodies keep FastAPI's shape — {"detail": ...} — because installed builds
// read `errorData.detail` and nobody can update them over the air.

export type Ctx = { requestId: string; fn: string; userId?: string };

/** Structured log line. Never pass message text, tokens, emails or prompts. */
export function log(ctx: Ctx, event: string, fields: Record<string, unknown> = {}) {
  console.log(JSON.stringify({ t: new Date().toISOString(), fn: ctx.fn, rid: ctx.requestId, uid: ctx.userId, event, ...fields }));
}

export function json(body: unknown, status = 200, headers: Record<string, string> = {}): Response {
  return new Response(status === 204 ? null : JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json", "cache-control": "no-store", "x-content-type-options": "nosniff", ...headers },
  });
}

/** A client-facing error. `detail` is shown to the app; `log` stays server-side. */
export class HttpError extends Error {
  constructor(public status: number, public detail: unknown, public logDetail?: string, public headers: Record<string, string> = {}) {
    super(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
}

/** Constant-time string comparison. */
export function safeEqual(a: string, b: string): boolean {
  const x = new TextEncoder().encode(a), y = new TextEncoder().encode(b);
  let diff = x.length ^ y.length;
  for (let i = 0; i < Math.max(x.length, y.length); i++) diff |= (x[i] ?? 0) ^ (y[i] ?? 0);
  return diff === 0;
}

export async function readText(req: Request, maxBytes: number): Promise<string> {
  const len = Number(req.headers.get("content-length") ?? 0);
  if (len > maxBytes) throw new HttpError(413, "Request too large");
  const buf = new Uint8Array(await req.arrayBuffer());
  if (buf.byteLength > maxBytes) throw new HttpError(413, "Request too large");
  return new TextDecoder().decode(buf);
}

/** Parse a body against a schema, answering 422 the way FastAPI's validation did. */
export function parse<T>(schema: { safeParse: (v: unknown) => { success: boolean; data?: T; error?: unknown } }, raw: unknown): T {
  const r = schema.safeParse(raw);
  if (!r.success) throw new HttpError(422, "Invalid request", JSON.stringify(r.error).slice(0, 500));
  return r.data as T;
}

export const nowIso = () => new Date().toISOString();
