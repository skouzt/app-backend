// Clerk session verification. The app sends getToken({ template: "backend-api" });
// identity comes from the verified token's `sub`, never from the request body.
// Every function runs with verify_jwt = false because these are Clerk tokens, not
// Supabase ones — this check replaces the gateway's.
import { createRemoteJWKSet, jwtVerify } from "./deps.ts";
import { HttpError, type Ctx } from "./http.ts";

let jwks: ReturnType<typeof createRemoteJWKSet> | null = null;

function issuer(): string {
  const iss = Deno.env.get("CLERK_JWT_ISSUER");
  if (!iss) throw new Error("CLERK_JWT_ISSUER is not set");
  return iss.replace(/\/$/, "");
}

/** Returns the Clerk user id, or throws 401. */
export async function requireUser(req: Request, ctx: Ctx): Promise<string> {
  const header = req.headers.get("authorization") ?? "";
  if (!header.startsWith("Bearer ")) throw new HttpError(401, "Invalid auth header");
  const token = header.slice(7);

  jwks ??= createRemoteJWKSet(new URL(`${issuer()}/.well-known/jwks.json`));
  const audience = Deno.env.get("CLERK_JWT_AUDIENCE");
  if (!audience) throw new Error("CLERK_JWT_AUDIENCE is not set");

  try {
    const { payload } = await jwtVerify(token, jwks, {
      issuer: issuer(),
      audience,
      algorithms: ["RS256"],
      clockTolerance: 5,
    });
    if (typeof payload.sub !== "string" || !payload.sub) throw new Error("no sub");
    ctx.userId = payload.sub;
    return payload.sub;
  } catch (e) {
    // The reason goes to the log only: telling a caller which part of a forged
    // token failed tells them what to fix next.
    throw new HttpError(401, "Invalid token", e instanceof Error ? e.message : String(e));
  }
}
