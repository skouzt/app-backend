// /api/v1/therapy/* — port of api/v1/therapy/sessions.py.
import { app, user } from "../app.ts";
import { HttpError, json } from "../../_shared/http.ts";
import { db, must } from "../../_shared/db.ts";
import { THERAPY_READ } from "../../_shared/ratelimit.ts";

const T = "/api/v1/therapy";
const COLS = "id, user_id, created_at, start_time, end_time, duration_minutes, session_intensity, title, summary";

/** Query integer, 422 if malformed or out of range (FastAPI Query ge/le). */
function intQuery(raw: string | undefined, def: number, min: number, max: number): number {
  if (raw === undefined) return def;
  const n = Number(raw);
  if (!/^[+-]?\d+$/.test(raw.trim()) || n < min || n > max) throw new HttpError(422, "Invalid query parameter");
  return n;
}

const intensity = (v: unknown) => Math.trunc(Number(v) || 1);

app.get(`${T}/sessions`, async (c) => {
  const userId = await user(c, "therapy_read", THERAPY_READ);
  const page = intQuery(c.req.query("page"), 0, 0, Number.MAX_SAFE_INTEGER);
  const pageSize = intQuery(c.req.query("page_size"), 5, 1, 50);

  try {
    const from = page * pageSize;
    const rows = (must(
      await db().from("therapy_sessions").select(COLS).eq("user_id", userId)
        .order("created_at", { ascending: false }).range(from, from + pageSize - 1),
      "sessions",
    ) ?? []) as Record<string, unknown>[];

    const sessions = rows.map((s) => ({
      id: String(s.id),
      user_id: s.user_id,
      created_at: s.created_at,
      start_time: s.start_time ?? null,
      end_time: s.end_time ?? null,
      duration_minutes: s.duration_minutes ?? null,
      session_intensity: intensity(s.session_intensity),
      title: s.title ?? null,
      summary: s.summary ?? null,
    }));
    return json({ sessions, has_more: sessions.length === pageSize, page });
  } catch (e) {
    throw new HttpError(500, "Failed to fetch sessions", e instanceof Error ? e.message : String(e));
  }
});

app.get(`${T}/journey`, async (c) => {
  const userId = await user(c, "therapy_read", THERAPY_READ);
  try {
    const rows = (must(
      await db().from("therapy_sessions").select("session_intensity, created_at").eq("user_id", userId)
        .order("created_at", { ascending: true }),
      "journey",
    ) ?? []) as { session_intensity: unknown; created_at: string }[];
    return json({ journey: rows.map((d) => ({ date: d.created_at, intensity: intensity(d.session_intensity) })) });
  } catch (e) {
    throw new HttpError(500, "Failed to fetch journey", e instanceof Error ? e.message : String(e));
  }
});

// Deletes sessions only; whether it should also clear user_memory is an open
// product question, so it is ported as-is.
app.post(`${T}/sessions/clear`, async (c) => {
  const userId = await user(c);
  try {
    const rows = must(await db().from("therapy_sessions").delete().eq("user_id", userId).select("id"), "clear sessions") as unknown[] | null;
    return json({ status: "success", deleted: rows?.length ?? 0 });
  } catch (e) {
    throw new HttpError(500, "Failed to clear sessions", e instanceof Error ? e.message : String(e));
  }
});
