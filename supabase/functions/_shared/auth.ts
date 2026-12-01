// Session verification. New builds sign in with Supabase Auth and send its access
// token; builds already installed still send a Clerk token from the "backend-api"
// template. Both are accepted until the Supabase build has shipped, then the Clerk
// branch goes (ponytail: delete it and the CLERK_* secrets once old builds are gone).
// Identity comes from the verified token's `sub`, never from the request body.
// Every function runs with verify_jwt = false, so this check is the gate.
import { db } from "./db.ts";
import { createRemoteJWKSet, jwtVerify } from "./deps.ts";
import { HttpError, type Ctx } from "./http.ts";

let jwks: ReturnType<typeof createRemoteJWKSet> | null = null;

function clerkIssuer(): string | null {
  return Deno.env.get("CLERK_JWT_ISSUER")?.replace(/\/$/, "") || null;
}

/** The token's unverified `iss`, used only to pick which verifier to run. */
export function issuerOf(token: string): string | null {
  try {
    const part = token.split(".")[1];
    const json = atob(part.replace(/-/g, "+").replace(/_/g, "/"));
    const iss = JSON.parse(json).iss;
    return typeof iss === "string" ? iss.replace(/\/$/, "") : null;
  } catch {
    return null;
  }
}

/** Returns the user id (Supabase auth uuid, or a Clerk id for old builds), or throws 401. */
export async function requireUser(req: Request, ctx: Ctx): Promise<string> {
  const header = req.headers.get("authorization") ?? "";
  if (!header.startsWith("Bearer ")) throw new HttpError(401, "Invalid auth header");
  const token = header.slice(7);

  try {
    const clerk = clerkIssuer();
    const sub = clerk && issuerOf(token) === clerk ? await verifyClerk(token, clerk) : await verifySupabase(token);
    ctx.userId = sub;
    return sub;
  } catch (e) {
    // The reason goes to the log only: telling a caller which part of a forged
    // token failed tells them what to fix next.
    throw new HttpError(401, "Invalid token", e instanceof Error ? e.message : String(e));
  }
}

/** Asks Supabase Auth itself, so it works whatever signing keys the project uses. */
async function verifySupabase(token: string): Promise<string> {
  const { data, error } = await db().auth.getUser(token);
  if (error || !data.user) throw new Error(`supabase: ${error?.message ?? "no user"}`);
  return data.user.id;
}

async function verifyClerk(token: string, issuer: string): Promise<string> {
  jwks ??= createRemoteJWKSet(new URL(`${issuer}/.well-known/jwks.json`));
  const audience = Deno.env.get("CLERK_JWT_AUDIENCE");
  if (!audience) throw new Error("CLERK_JWT_AUDIENCE is not set");
  // Audience checked separately: the "backend-api" template issues tokens with no
  // aud claim, which jose would reject outright when given an audience.
  const { payload } = await jwtVerify(token, jwks, { issuer, algorithms: ["RS256"], clockTolerance: 5 });
  if (!audienceOk(payload.aud, audience)) throw new Error(`aud mismatch: ${JSON.stringify(payload.aud)}`);
  if (typeof payload.sub !== "string" || !payload.sub) throw new Error("no sub");
  return payload.sub;
}

/**
 * python-jose semantics: a token without an aud claim passes; a token with one
 * must name the configured audience (string or array form).
 */
export function audienceOk(aud: unknown, expected: string): boolean {
  if (aud === undefined || aud === null) return true;
  if (typeof aud === "string") return aud === expected;
  if (Array.isArray(aud)) return aud.includes(expected);
  return false;
}
