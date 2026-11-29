// The service-role client. The key exists only inside Edge Functions (Supabase
// injects it); it never ships in the app, never goes to logs, never lives in git.
import { createClient, type SupabaseClient } from "./deps.ts";

let client: SupabaseClient | null = null;

export function db(): SupabaseClient {
  client ??= createClient(Deno.env.get("SUPABASE_URL")!, Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!, {
    auth: { persistSession: false, autoRefreshToken: false },
  });
  return client;
}

/** Calls a SECURITY DEFINER function, throwing on database errors. */
export async function rpc<T = unknown>(name: string, args: Record<string, unknown>): Promise<T> {
  const { data, error } = await db().rpc(name, args);
  if (error) throw new Error(`rpc ${name} failed: ${error.message}`);
  return data as T;
}

/** Unwraps a PostgREST result, throwing on error so handlers can't ignore one. */
export function must<T>(res: { data: T | null; error: { message: string } | null }, what: string): T {
  if (res.error) throw new Error(`${what}: ${res.error.message}`);
  return res.data as T;
}
