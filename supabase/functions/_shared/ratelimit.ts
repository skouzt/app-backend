// Per-user limits, counted in Postgres.
//
// Two layers, as before: a burst window, and a daily cap that bounds what one
// account can *cost*. The daily cap is the one that matters — trialing grants full
// access, so without it a scripted trial account is an unbounded LLM bill. The
// Python kept these counters in process memory; Edge isolates are short-lived and
// many run at once, so in-memory counters would silently enforce nothing.
//
// One round-trip per request: rate_limit_check() applies both layers atomically.
import { rpc } from "./db.ts";
import { HttpError } from "./http.ts";

export type Limit = { burst: number; window: number; daily: number };

// Same numbers as core/rate_limit.py.
export const CHAT: Limit = { burst: 20, window: 60, daily: 300 };
export const TRANSCRIBE: Limit = { burst: 6, window: 60, daily: 30 };
export const CLOSE: Limit = { burst: 10, window: 60, daily: 40 };
export const READ: Limit = { burst: 60, window: 60, daily: 5000 };
export const THERAPY_READ: Limit = { burst: 10, window: 60, daily: 2000 };
export const PURCHASE: Limit = { burst: 10, window: 60, daily: 100 };
/** Off-topic requests the classifier redirected. Past 10 a day, chat pauses until midnight UTC. */
export const OFFTOPIC: Limit = { burst: 10, window: 300, daily: 10 };

export async function enforce(userId: string, bucket: string, l: Limit): Promise<void> {
  const verdict = await rpc<string>("rate_limit_check", {
    p_key: `${bucket}:${userId}`,
    p_burst: l.burst,
    p_window_seconds: l.window,
    p_daily: l.daily,
  });
  if (verdict === "daily") {
    throw new HttpError(429, "Daily limit reached. This resets at midnight UTC.", undefined, { "retry-after": "3600" });
  }
  if (verdict === "burst") {
    throw new HttpError(429, "Too many requests. Slow down a moment.", undefined, { "retry-after": String(l.window) });
  }
}
