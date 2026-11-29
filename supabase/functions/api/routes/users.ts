// /api/v1/users/* — port of api/v1/users/{onboarding,onboarding_submit,profile,personalization}.py.
import { app, body, user } from "../app.ts";
import { HttpError, json, nowIso } from "../../_shared/http.ts";
import { db, must } from "../../_shared/db.ts";
import { READ } from "../../_shared/ratelimit.ts";
import { DEFAULT_PREFS, NOTE_MAX_CHARS, normalisePrefs } from "../../_shared/prompt.ts";
import { fetchPrefs } from "../../_shared/chat.ts";

const U = "/api/v1/users";

const fail = (e: unknown, detail: string) => {
  throw new HttpError(500, detail, e instanceof Error ? e.message : String(e));
};

/** Required string fields, 422 when absent or not a string (as Pydantic did). */
function strings(raw: unknown, keys: string[]): Record<string, string> {
  const r = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  const out: Record<string, string> = {};
  for (const k of keys) {
    if (typeof r[k] !== "string") throw new HttpError(422, `Invalid request: ${k}`);
    out[k] = r[k] as string;
  }
  return out;
}

app.get(`${U}/onboarding-status`, async (c) => {
  const userId = await user(c);
  try {
    const rows = must(await db().from("user_info").select("id").eq("user_id", userId).limit(1), "onboarding-status") as unknown[];
    return json({ completed: rows.length > 0 });
  } catch (e) {
    return fail(e, "Failed to check onboarding status");
  }
});

app.post(`${U}/onboarding-submit`, async (c) => {
  const userId = await user(c);
  const raw = (await body(c)) as Record<string, unknown>;
  const form = strings(raw, [
    "name", "age", "gender", "support_style", "Current_Difficulty", "Duration",
    "Daily_Impact", "Coping_Style", "Support_Network", "Safety_Check",
  ]);
  if (raw.email != null && typeof raw.email !== "string") throw new HttpError(422, "Invalid request: email");

  // Trim here, not just in the app: this is the trust boundary every installed
  // client version routes through, and OTA is off so old builds never update.
  const row: Record<string, unknown> = { user_id: userId, ...form, email: raw.email ?? null };
  for (const k of Object.keys(row)) if (typeof row[k] === "string") row[k] = (row[k] as string).trim();

  // Upsert, not insert: onboarding is re-run (failed status check, reinstall,
  // double tap) and a second row made fetchUserInfo's limit(1) read stale answers.
  // Columns absent here (timezone) are left untouched.
  try {
    must(await db().from("user_info").upsert(row, { onConflict: "user_id" }), "onboarding-submit");
    return json({ ok: true });
  } catch (e) {
    return fail(e, "Could not save your answers");
  }
});

app.get(`${U}/profile`, async (c) => {
  const userId = await user(c);
  try {
    const rows = must(
      await db().from("user_info").select("name, age, gender").eq("user_id", userId).limit(1),
      "profile",
    ) as { name: string | null; age: string | null; gender: string | null }[];
    const r = rows[0];
    return json({ name: r?.name ?? null, age: r?.age ?? null, gender: r?.gender ?? null });
  } catch (e) {
    return fail(e, "Failed to fetch profile");
  }
});

app.post(`${U}/profile`, async (c) => {
  const userId = await user(c);
  const p = strings(await body(c), ["name", "age", "gender"]);
  const fields = { name: p.name.trim(), age: p.age, gender: p.gender };
  try {
    const existing = must(await db().from("user_info").select("user_id").eq("user_id", userId).limit(1), "profile") as unknown[];
    if (existing.length) must(await db().from("user_info").update(fields).eq("user_id", userId), "profile update");
    else must(await db().from("user_info").insert({ user_id: userId, ...fields }), "profile insert");
    return json({ status: "success" });
  } catch (e) {
    return fail(e, "Failed to save profile");
  }
});

// Stored, not read from a header: the session reaper closes a day once its
// local date has passed, while nobody is online to ask.
app.put(`${U}/timezone`, async (c) => {
  const userId = await user(c);
  const { timezone } = strings(await body(c), ["timezone"]);
  if (timezone.length < 1 || Array.from(timezone).length > 64) throw new HttpError(422, "Invalid timezone");
  try {
    must(await db().from("user_info").update({ timezone }).eq("user_id", userId), "timezone");
    return json(null, 204);
  } catch (e) {
    return fail(e, "Failed to save timezone");
  }
});

app.get(`${U}/personalization`, async (c) => {
  const userId = await user(c, "prefs_read", READ);
  try {
    return json(await fetchPrefs(userId)); // never throws; falls back to defaults
  } catch (e) {
    return fail(e, "Could not load your preferences");
  }
});

app.put(`${U}/personalization`, async (c) => {
  const userId = await user(c, "prefs_write", READ);
  const raw = (await body(c)) as Record<string, unknown>;
  const r = raw && typeof raw === "object" ? raw : {};
  if (typeof r.tone !== "string") throw new HttpError(422, "Invalid request: tone");
  if (r.traits != null && (typeof r.traits !== "object" || Array.isArray(r.traits) ||
      Object.values(r.traits as object).some((v) => typeof v !== "string"))) throw new HttpError(422, "Invalid request: traits");
  if (r.check_ins != null && typeof r.check_ins !== "boolean") throw new HttpError(422, "Invalid request: check_ins");
  if (r.note != null && (typeof r.note !== "string" || Array.from(r.note).length > NOTE_MAX_CHARS)) {
    throw new HttpError(422, "Invalid request: note");
  }

  const clean = normalisePrefs({ ...DEFAULT_PREFS, ...r, check_ins: r.check_ins ?? true, note: r.note ?? "" });
  try {
    // on_conflict so the first save inserts and later ones update, with no
    // read-then-write race between two devices.
    must(await db().from("user_personalization").upsert({ user_id: userId, ...clean, updated_at: nowIso() }, { onConflict: "user_id" }), "personalization save");
    return json(clean);
  } catch (e) {
    return fail(e, "Could not save your preferences");
  }
});
