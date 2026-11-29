// /api/v1/notifications/* — port of api/v1/notifications.py and the registry
// functions of services/push_service.py (the send path is not part of the API).
//
// Registration is separate from the preference on purpose: a token is a fact
// about a device and changes on reinstall; the preference is the person's
// answer and should survive that.
import { app, body, user } from "../app.ts";
import { HttpError, json, nowIso } from "../../_shared/http.ts";
import { db, must } from "../../_shared/db.ts";

const N = "/api/v1/notifications";
const TABLE = "push_tokens";

// Only the Expo form is accepted: that is what the send path addresses, and
// anything else is an address nothing can deliver to.
const EXPO_TOKEN = /^Expo(nent)?PushToken\[[A-Za-z0-9_-]+\]$/;

const fail = (e: unknown, detail: string) => {
  throw new HttpError(500, detail, e instanceof Error ? e.message : String(e));
};

async function getState(userId: string) {
  const rows = (must(await db().from(TABLE).select("token, enabled").eq("user_id", userId), "push state") ?? []) as { enabled: boolean }[];
  // Off when nothing is registered, so a fresh install shows the toggle off
  // rather than promising notifications it cannot deliver.
  return { enabled: rows.some((r) => r.enabled), devices: rows.length };
}

app.post(`${N}/token`, async (c) => {
  const userId = await user(c);
  const raw = (await body(c)) as { token?: unknown; platform?: unknown };
  const token = raw?.token, platform = raw?.platform;
  if (typeof token !== "string" || token.length < 1 || Array.from(token).length > 255) throw new HttpError(422, "Invalid token");
  if (platform !== "ios" && platform !== "android") throw new HttpError(422, "Invalid platform");
  if (!EXPO_TOKEN.test(token)) throw new HttpError(422, "Not an Expo push token");

  try {
    // Upsert on the token: reinstalling, signing out and in, or handing the
    // phone to someone else converge on one row instead of leaving a stale one
    // that keeps notifying the previous owner. Registering follows a granted
    // permission prompt, so it also clears any earlier opt-out on this device.
    must(await db().from(TABLE).upsert({ token, user_id: userId, platform, enabled: true, updated_at: nowIso() }, { onConflict: "token" }), "register token");
    return json(null, 204);
  } catch (e) {
    return fail(e, "Failed to register device");
  }
});

// The token is a query parameter, not a body: bodies on DELETE are widely
// dropped by proxies and CDNs, which would make sign-out fail only sometimes.
app.delete(`${N}/token`, async (c) => {
  const userId = await user(c);
  const token = c.req.query("token");
  if (token === undefined || token.length < 1 || Array.from(token).length > 255) throw new HttpError(422, "Invalid token");
  try {
    // Scoped by user_id too, so a stale client cannot delete a registration
    // that has since moved to somebody else's account.
    must(await db().from(TABLE).delete().eq("token", token).eq("user_id", userId), "remove token");
    return json(null, 204);
  } catch (e) {
    return fail(e, "Failed to remove device");
  }
});

app.get(`${N}/preferences`, async (c) => {
  const userId = await user(c);
  try {
    return json(await getState(userId));
  } catch (e) {
    return fail(e, "Failed to read preferences");
  }
});

app.put(`${N}/preferences`, async (c) => {
  const userId = await user(c);
  const raw = (await body(c)) as { enabled?: unknown };
  if (typeof raw?.enabled !== "boolean") throw new HttpError(422, "Invalid request: enabled");
  try {
    // The preference is the person's, not the phone's: off on a tablet must
    // not leave notifications arriving on a handset, so apply to every device.
    must(await db().from(TABLE).update({ enabled: raw.enabled, updated_at: nowIso() }).eq("user_id", userId), "set enabled");
    return json(await getState(userId));
  } catch (e) {
    return fail(e, "Failed to update preferences");
  }
});
