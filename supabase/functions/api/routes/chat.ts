// /api/v1/chat/* — port of api/v1/chat/messages.py. Shapes are unchanged.
import { app, body, user } from "../app.ts";
import { HttpError, json } from "../../_shared/http.ts";
import { CHAT, CLOSE, enforce, OFFTOPIC, READ, TRANSCRIBE } from "../../_shared/ratelimit.ts";
import { classify, REDIRECT_REPLY } from "../../_shared/classifier.ts";
import { accessFor } from "../../_shared/entitlement.ts";
import { activeSessionId, closeActiveSession, fetchMessages, sendMessage } from "../../_shared/chat.ts";

const MAX_MESSAGE_CHARS = 4000;
const MAX_AUDIO_BYTES = 10 * 1024 * 1024;

app.post("/api/v1/chat/message", async (c) => {
  const userId = await user(c, "chat", CHAT);
  const raw = (await body(c)) as { content?: unknown };
  if (typeof raw?.content !== "string" || raw.content.length < 1 || Array.from(raw.content).length > MAX_MESSAGE_CHARS) {
    throw new HttpError(422, "Invalid message");
  }
  const content = raw.content.trim();
  if (!content) throw new HttpError(422, "Message is empty");

  const access = await accessFor(userId);
  if (!access.allowed) throw new HttpError(402, { reason: access.reason, plan: access.plan });

  // Off-topic requests get Lily's redirect instead of a paid reply. Repeated
  // attempts are capped: past the daily allowance, chat pauses until midnight UTC.
  const verdict = await classify(content);
  let preset: string | undefined;
  if (verdict.kind === "task") {
    await enforce(userId, "offtopic", OFFTOPIC);
    console.log(JSON.stringify({ fn: "api", uid: userId, event: "offtopic_redirected" }));
    preset = REDIRECT_REPLY;
  }

  try {
    return json(await sendMessage(userId, content, preset));
  } catch (e) {
    throw new HttpError(503, "Lily could not reply just now", e instanceof Error ? e.message : String(e));
  }
});

/**
 * Fallback dictation, used only when on-device recognition produced nothing.
 * Gated on the subscription because Deepgram bills per minute. Audio is
 * forwarded and never stored.
 */
app.post("/api/v1/chat/transcribe", async (c) => {
  const userId = await user(c, "transcribe", TRANSCRIBE);
  const key = Deno.env.get("DEEPGRAM_API_KEY");
  if (!key) throw new HttpError(503, "Dictation fallback not available");
  if (!(await accessFor(userId)).allowed) throw new HttpError(402, "Subscription required");

  const len = Number(c.req.header("content-length") ?? 0);
  if (len > MAX_AUDIO_BYTES + 64 * 1024) throw new HttpError(413, "Audio too large");

  let audio: File;
  try {
    const form = await c.req.formData();
    const f = form.get("audio");
    if (!(f instanceof File)) throw new Error("no audio part");
    audio = f;
  } catch {
    throw new HttpError(422, "Expected multipart field 'audio'");
  }
  if (audio.size > MAX_AUDIO_BYTES) throw new HttpError(413, "Audio too large");
  if (audio.size === 0) return json({ text: "" });

  const params = new URLSearchParams({ model: "nova-3", language: "en", smart_format: "true", punctuate: "true" });
  let data: unknown;
  try {
    const res = await fetch(`https://api.deepgram.com/v1/listen?${params}`, {
      method: "POST",
      headers: { authorization: `Token ${key}`, "content-type": audio.type || "audio/m4a" },
      body: audio,
      signal: AbortSignal.timeout(30_000),
    });
    if (!res.ok) throw new Error(`deepgram ${res.status}`);
    data = await res.json();
  } catch (e) {
    throw new HttpError(503, "Could not transcribe just now", e instanceof Error ? e.message : String(e));
  }
  // deno-lint-ignore no-explicit-any
  const alt = (data as any)?.results?.channels?.[0]?.alternatives?.[0];
  return json({ text: String(alt?.transcript ?? "").trim() });
});

/**
 * "New chat". Only flips the session to closing; the reaper (every two minutes)
 * writes the summary, so the response is immediate and a failed summary is
 * retried rather than lost.
 */
app.post("/api/v1/chat/session/close", async (c) => {
  const userId = await user(c, "chat_close", CLOSE);
  try {
    const sessionId = await closeActiveSession(userId);
    return json({ closed: Boolean(sessionId), session_id: sessionId });
  } catch (e) {
    throw new HttpError(500, "Could not end the conversation", e instanceof Error ? e.message : String(e));
  }
});

app.get("/api/v1/chat/messages", async (c) => {
  const userId = await user(c, "chat_read", READ);
  const limitRaw = c.req.query("limit");
  const limit = limitRaw === undefined ? 50 : Number(limitRaw);
  if (!Number.isInteger(limit) || limit < 1 || limit > 100) throw new HttpError(422, "limit must be 1-100");
  const before = c.req.query("before") ?? null;
  const allSessions = ["true", "1", "yes", "on"].includes((c.req.query("all_sessions") ?? "").toLowerCase());

  try {
    // The chat screen shows the conversation in progress; once a session closes
    // its thread belongs to Summaries, not here.
    const sessionId = allSessions ? null : await activeSessionId(userId);
    if (!allSessions && sessionId === null) return json({ messages: [], has_more: false, next_cursor: null });
    const page = await fetchMessages(userId, limit, before, sessionId);
    return json({
      messages: page.messages.map((m) => ({ id: String(m.id), role: m.role, content: m.content, created_at: String(m.created_at) })),
      has_more: page.has_more,
      next_cursor: page.next_cursor,
    });
  } catch (e) {
    throw new HttpError(500, "Failed to load conversation", e instanceof Error ? e.message : String(e));
  }
});
