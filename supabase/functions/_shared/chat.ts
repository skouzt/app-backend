// Chat: sessions, messages, Lily's replies. Port of services/chat_service.py and
// the fetching half of prompts/lily_chat.py.
//
// Sessions stay invisible to the client. One session covers one local day; the
// reaper summarises it so the next conversation opens with context.
import { db, must, rpc } from "./db.ts";
import { type ChatMessage, complete } from "./llm.ts";
import {
  assembleSystemPrompt,
  cleanMemory,
  DEFAULT_PREFS,
  FALLBACK_PROMPT,
  formatSessionDate,
  normalisePrefs,
  type Prefs,
  type RecentSession,
  type UserInfo,
} from "./prompt.ts";
import { nowIso } from "./http.ts";

/** How much of the day's thread is replayed to the model; older turns live in summaries. */
export const HISTORY_TURNS = 40;
const RECENT_SESSION_LIMIT = 3;

// ── Time ─────────────────────────────────────────────────────────────────────

/**
 * The calendar date it currently is for this user, YYYY-MM-DD. An unknown or
 * missing zone falls back to UTC rather than failing the send.
 */
export function localToday(tz: unknown, now = new Date()): string {
  const fmt = (zone: string) =>
    new Intl.DateTimeFormat("en-CA", { timeZone: zone, year: "numeric", month: "2-digit", day: "2-digit" }).format(now);
  if (typeof tz === "string" && tz) {
    try {
      return fmt(tz);
    } catch {
      // RangeError: unknown zone
    }
  }
  return fmt("UTC");
}

// ── Reads ────────────────────────────────────────────────────────────────────

export async function fetchUserInfo(userId: string): Promise<Record<string, unknown> | null> {
  // Newest first: limit(1) without an order once greeted a re-onboarded user by
  // the name they had replaced.
  const rows = must(
    await db().from("user_info").select("*").eq("user_id", userId).order("created_at", { ascending: false }).limit(1),
    "user_info",
  ) as Record<string, unknown>[];
  return rows[0] ?? null;
}

/** Never throws — a failure here would otherwise take the whole prompt to the fallback. */
async function fetchRecentSessions(userId: string): Promise<RecentSession[]> {
  try {
    const rows = must(
      await db().from("therapy_sessions").select("date, summary, title")
        .eq("user_id", userId).order("date", { ascending: false }).limit(RECENT_SESSION_LIMIT),
      "recent sessions",
    ) as { date: unknown; summary: unknown; title: unknown }[];
    return rows.map((r) => ({
      date: formatSessionDate(r.date),
      title: String(r.title ?? "").trim(),
      summary: String(r.summary ?? "").trim(),
    }));
  } catch {
    return [];
  }
}

/** Never throws — a preferences lookup must not be able to break the chat. */
export async function fetchPrefs(userId: string): Promise<Prefs> {
  try {
    const rows = must(
      await db().from("user_personalization").select("tone, traits, check_ins, note").eq("user_id", userId).limit(1),
      "personalization",
    ) as unknown[];
    return rows.length ? normalisePrefs(rows[0]) : structuredClone(DEFAULT_PREFS);
  } catch {
    return structuredClone(DEFAULT_PREFS);
  }
}

export async function fetchMemory(userId: string) {
  const rows = must(
    await db().from("user_memory").select("facts").eq("user_id", userId).limit(1),
    "user_memory",
  ) as { facts: unknown }[];
  return cleanMemory(rows[0]?.facts);
}

/**
 * The system turn. Any failure falls back to the short prompt: a prompt failure
 * must never take the conversation down. `userInfo` is passed in because the send
 * path already fetched it to resolve the user's day.
 */
export async function buildSystemPrompt(userId: string, userInfo: UserInfo): Promise<string> {
  try {
    const [recent, prefs, memory] = await Promise.all([fetchRecentSessions(userId), fetchPrefs(userId), fetchMemory(userId)]);
    return assembleSystemPrompt({ userInfo, recent, prefs, memory });
  } catch (e) {
    console.error(JSON.stringify({ event: "prompt_build_failed", message: e instanceof Error ? e.message : String(e) }));
    return FALLBACK_PROMPT;
  }
}

// ── Sessions ─────────────────────────────────────────────────────────────────

type Session = { id: string; date: string; message_count: number | null };

async function fetchActive(userId: string): Promise<Session | null> {
  const rows = must(
    await db().from("therapy_sessions").select("id, date, message_count").eq("user_id", userId).eq("status", "active").limit(1),
    "active session",
  ) as Session[];
  return rows[0] ?? null;
}

export async function activeSessionId(userId: string): Promise<string | null> {
  return (await fetchActive(userId))?.id ?? null;
}

/** Hand a session to the reaper. Never summarises inline — sends stay fast. */
async function markClosing(sessionId: string) {
  must(
    await db().from("therapy_sessions").update({ status: "closing", updated_at: nowIso() }).eq("id", sessionId).eq("status", "active"),
    "mark closing",
  );
}

/**
 * The session this message belongs to: today's, in the user's own zone. A new
 * local day closes yesterday's and opens a fresh one.
 */
async function resolveSession(userId: string, tz: unknown): Promise<Session> {
  const today = localToday(tz);
  const active = await fetchActive(userId);
  if (active) {
    if (String(active.date) === today) return active;
    await markClosing(active.id);
  }

  const now = nowIso();
  const row = {
    id: crypto.randomUUID(),
    user_id: userId,
    date: today,
    status: "active",
    start_time: now,
    last_message_at: now,
    message_count: 0,
    created_at: now,
    updated_at: now,
  };
  const { error } = await db().from("therapy_sessions").insert(row);
  if (!error) return { id: row.id, date: today, message_count: 0 };

  // The partial unique index (one active session per user) means a concurrent
  // send may have just created it.
  const existing = await fetchActive(userId);
  if (existing) return existing;
  throw new Error(`session create failed: ${error.message}`);
}

/** End the conversation now ("New chat"). The reaper writes the summary. */
export async function closeActiveSession(userId: string): Promise<string | null> {
  const id = await activeSessionId(userId);
  if (id) await markClosing(id);
  return id;
}

// ── Messages ─────────────────────────────────────────────────────────────────

export type MessageRow = { id: string; role: string; content: string; created_at: string };

async function insertMessage(sessionId: string, userId: string, role: "user" | "lily", content: string): Promise<MessageRow> {
  const row = { id: crypto.randomUUID(), session_id: sessionId, user_id: userId, role, content, created_at: nowIso() };
  must(await db().from("messages").insert(row), "insert message");
  return { id: row.id, role, content, created_at: row.created_at };
}

/**
 * The most recent `limit` messages of a session, oldest first.
 *
 * Fixed in the port: the Python ordered ascending and then limited, which
 * returned the FIRST 40 messages. Past 40 messages in a day, Lily was replayed
 * the morning's conversation and never saw what had just been said to her.
 */
export async function loadThread(sessionId: string, limit = HISTORY_TURNS): Promise<{ role: string; content: string }[]> {
  const rows = must(
    await db().from("messages").select("role, content, created_at").eq("session_id", sessionId)
      .order("created_at", { ascending: false }).limit(limit),
    "thread",
  ) as { role: string; content: string }[];
  return rows.reverse();
}

/** Newest-first page of the user's messages, returned oldest-first for rendering. */
export async function fetchMessages(userId: string, limit: number, before: string | null, sessionId: string | null) {
  let q = db().from("messages").select("id, session_id, role, content, created_at")
    .eq("user_id", userId).order("created_at", { ascending: false }).limit(limit + 1);
  if (sessionId) q = q.eq("session_id", sessionId);
  if (before) q = q.lt("created_at", before);
  const rows = must(await q, "messages") as (MessageRow & { session_id: string })[];
  const hasMore = rows.length > limit;
  const page = rows.slice(0, limit); // newest first
  const oldest = page[page.length - 1];
  return {
    messages: [...page].reverse(),
    has_more: hasMore,
    // The cursor is the oldest message shown; the next page is everything before it.
    next_cursor: hasMore && oldest ? oldest.created_at : null,
  };
}

// ── The send path ────────────────────────────────────────────────────────────

/**
 * Persist the user's turn, get Lily's reply, persist that too.
 *
 * `presetReply` skips the model: the classifier uses it for off-topic requests, so
 * the exchange still appears in the thread but costs no main LLM call.
 */
export async function sendMessage(userId: string, content: string, presetReply?: string) {
  const userInfo = await fetchUserInfo(userId);
  const session = await resolveSession(userId, userInfo?.timezone);
  const userMsg = await insertMessage(session.id, userId, "user", content);

  if (presetReply) {
    const reply = await insertMessage(session.id, userId, "lily", presetReply);
    await rpc("touch_session", { p_id: session.id, p_added: 2 });
    return { session_id: session.id, user_message: userMsg, reply };
  }

  const [history, system] = await Promise.all([loadThread(session.id), buildSystemPrompt(userId, userInfo)]);
  const messages: ChatMessage[] = [
    { role: "system", content: system },
    ...history.map((m): ChatMessage => ({ role: m.role === "lily" ? "assistant" : "user", content: m.content })),
  ];

  let replyText: string;
  try {
    replyText = await complete(messages);
  } catch (e) {
    // The user's turn is saved; a fake apology is not, or an outage would fill
    // the thread with them.
    await rpc("touch_session", { p_id: session.id, p_added: 1 });
    throw e;
  }

  const reply = await insertMessage(session.id, userId, "lily", replyText);
  await rpc("touch_session", { p_id: session.id, p_added: 2 });
  return { session_id: session.id, user_message: userMsg, reply };
}
