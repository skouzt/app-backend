// The API: one function, one router, every existing path kept exactly.
//
// Installed builds call https://aletheia-backend.site/api/v1/... and OTA is off,
// so paths and JSON shapes cannot change. A Cloudflare proxy maps that domain onto
// /functions/v1/api/..., and because this function is named "api" the path it
// receives is the same /api/v1/... the FastAPI app served.
import { Hono } from "../_shared/deps.ts";
import { requireUser } from "../_shared/auth.ts";
import { HttpError, json, type Ctx } from "../_shared/http.ts";
import { enforce, type Limit } from "../_shared/ratelimit.ts";

export type Env = { Variables: { ctx: Ctx; userId: string } };

export const app = new Hono<Env>();

app.use("*", async (c, next) => {
  c.set("ctx", { requestId: crypto.randomUUID(), fn: "api" });
  await next();
});

app.onError((e, c) => {
  const ctx = c.get("ctx");
  if (e instanceof HttpError) {
    if (e.status >= 500 || e.logDetail) {
      console.log(JSON.stringify({ fn: "api", rid: ctx?.requestId, uid: ctx?.userId, path: c.req.path, status: e.status, detail: e.logDetail }));
    }
    return json({ detail: e.detail }, e.status, e.headers);
  }
  console.error(JSON.stringify({ fn: "api", rid: ctx?.requestId, uid: ctx?.userId, path: c.req.path, event: "error", message: e instanceof Error ? e.message : String(e) }));
  return json({ detail: "Internal server error" }, 500);
});

app.notFound(() => json({ detail: "Not Found" }, 404));

/** Authenticate the caller, optionally rate-limit, and return their Clerk id. */
// deno-lint-ignore no-explicit-any
export async function user(c: any, bucket?: string, limit?: Limit): Promise<string> {
  const id = await requireUser(c.req.raw, c.get("ctx"));
  if (bucket && limit) await enforce(id, bucket, limit);
  return id;
}

/** JSON body, or 422 as FastAPI answered a malformed one. */
// deno-lint-ignore no-explicit-any
export async function body(c: any): Promise<unknown> {
  try {
    return await c.req.json();
  } catch {
    throw new HttpError(422, "Invalid JSON body");
  }
}
