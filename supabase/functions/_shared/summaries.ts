// Session summaries and durable memory. Port of services/session_reaper.py and
// the extraction half of services/memory_service.py.
//
// Two phases, as before:
//   active  → closing   cheap flag (the send path, "New chat", or a day ending)
//   closing → ended     LLM summary, then memory extraction
// What changed: rows are claimed with a lease (claim_sessions) before any paid
// call, so overlapping runs can't both summarise one session, and a run killed
// mid-way leaves rows that the next run reclaims.
import { db, must, rpc } from "./db.ts";
import { completeJson } from "./llm.ts";
import { cleanMemory, type Memory } from "./prompt.ts";
import { INTENSITY_GUIDE, MEMORY_EXTRACT_PROMPT } from "./prompt_text.ts";
import { loadThread } from "./chat.ts";
import { nowIso } from "./http.ts";

const BATCH = 20;
const FALLBACK = { title: "A brief check-in", summary: "You stopped by but didn't get far into it.", intensity: 7 };

type Turn = { role: string; content: string };
type SessionRow = {
  id: string;
  user_id: string | null;
  start_time: string | null;
  last_message_at: string | null;
  message_count: number | null;
  summarised_message_count: number | null;
  summary: string | null;
};

const len = (s: string) => Array.from(s ?? "").length;

/** Fewer than 15 characters from them is not a conversation worth describing. */
function saidEnough(thread: Turn[], min: number): boolean {
  const theirs = thread.filter((m) => m.role === "user");
  return theirs.length > 0 && theirs.reduce((n, m) => n + len(m.content), 0) >= min;
}

function minutes(s: SessionRow): number {
  const started = s.start_time ? Date.parse(s.start_time) : NaN;
  const last = s.last_message_at ? Date.parse(s.last_message_at) : Date.now();
  if (!Number.isFinite(started)) return 1;
  return Math.max(1, Math.floor((last - started) / 60_000));
}

/** A title, a summary written to the user, and an intensity score. */
export async function summarise(thread: Turn[]) {
  const transcript = thread.map((m) => `${m.role === "lily" ? "Lily" : "Them"}: ${m.content}`).join("\n");
  const system = `Summarise this conversation for the person who had it. They will read this later as a
record of their own day, so write it to them, as "you".

Return JSON only:
{"title": "...", "summary": "...", "session_intensity": <1-10>}

title    3-6 words, plain and neutral. No advice, no diagnosis.
summary  2-3 sentences. What they talked about and how it seemed to sit with them.
         Warm, specific, never clinical. Do not invent anything not in the text.
session_intensity  the overall emotional tone, on this scale:
${INTENSITY_GUIDE}`;

  const r = await completeJson([{ role: "system", content: system }, { role: "user", content: transcript }]);
  const title = String(r.title ?? "").trim() || FALLBACK.title;
  const summary = String(r.summary ?? "").trim();
  if (!summary) throw new Error("summary missing");
  let intensity = parseInt(String(r.session_intensity ?? 7), 10);
  if (!Number.isFinite(intensity)) intensity = 7;
  return { title, summary, intensity: Math.max(1, Math.min(10, intensity)) };
}

/** Rewrite the summary of a day still in progress. Leaves the session open. */
async function refreshOne(s: SessionRow) {
  const thread = await loadThread(s.id, 200);
  const release = { claimed_at: null };

  if (!saidEnough(thread, 15)) {
    must(await db().from("therapy_sessions").update(release).eq("id", s.id), "release");
    return "skipped";
  }
  let out;
  try {
    out = await summarise(thread);
  } catch (e) {
    // Leave the watermark alone so the next run tries again.
    must(await db().from("therapy_sessions").update(release).eq("id", s.id), "release");
    throw e;
  }
  must(
    await db().from("therapy_sessions").update({
      title: out.title,
      summary: out.summary,
      session_intensity: out.intensity,
      duration_minutes: minutes(s),
      summarised_message_count: s.message_count ?? 0,
      updated_at: nowIso(),
      claimed_at: null,
    }).eq("id", s.id).eq("status", "active"),
    "refresh summary",
  );
  return "refreshed";
}

/** Close a finished day: summary (unless already current), then memory. */
async function finaliseOne(s: SessionRow) {
  const end = s.last_message_at ?? nowIso();

  // The refresh pass usually summarised the day already. If nothing was said
  // since, closing it is a status change, not a second LLM bill.
  if (s.summary && (s.message_count ?? 0) <= (s.summarised_message_count ?? 0)) {
    must(
      await db().from("therapy_sessions").update({
        status: "ended", end_time: end, duration_minutes: minutes(s), updated_at: nowIso(), claimed_at: null,
      }).eq("id", s.id).eq("status", "closing"),
      "close",
    );
    return "closed";
  }

  const thread = await loadThread(s.id, 200);
  let out = FALLBACK;
  if (saidEnough(thread, 15)) {
    try {
      out = await summarise(thread);
    } catch (e) {
      // Still close it: a session stuck in 'closing' never reaches their history.
      console.error(JSON.stringify({ event: "summary_failed", sid: s.id, message: e instanceof Error ? e.message : String(e) }));
    }
  }
  must(
    await db().from("therapy_sessions").update({
      status: "ended",
      title: out.title,
      summary: out.summary,
      session_intensity: out.intensity,
      end_time: end,
      duration_minutes: minutes(s),
      summarised_message_count: s.message_count ?? 0,
      updated_at: nowIso(),
      claimed_at: null,
    }).eq("id", s.id).eq("status", "closing"),
    "finalise",
  );

  if (s.user_id) {
    try {
      await updateMemory(s.user_id, thread, s.id);
    } catch (e) {
      // Memory stays as it was; the session is closed, which is what they see.
      console.error(JSON.stringify({ event: "memory_failed", sid: s.id, message: e instanceof Error ? e.message : String(e) }));
    }
  }
  return "finalised";
}

/**
 * Fold one day into what Lily remembers. The model returns the COMPLETE updated
 * set — people revise, and an append-only store keeps stating things that
 * stopped being true. Any failure keeps the existing memory untouched.
 */
export async function updateMemory(userId: string, thread: Turn[], sessionId: string): Promise<Memory> {
  const rows = must(await db().from("user_memory").select("facts").eq("user_id", userId).limit(1), "memory") as { facts: unknown }[];
  const existing = cleanMemory(rows[0]?.facts);
  if (!saidEnough(thread, 40)) return existing;

  const transcript = thread.map((m) => `${m.role === "user" ? "Them" : "Lily"}: ${m.content}`).join("\n");
  let facts: Memory;
  try {
    const r = await completeJson(
      [
        { role: "system", content: MEMORY_EXTRACT_PROMPT },
        { role: "user", content: `Already known:\n${JSON.stringify(existing)}\n\nConversation:\n${transcript}` },
      ],
      // Six categories of facts, reasoned out of the same budget.
      { maxTokens: 2000 },
    );
    facts = cleanMemory(r);
  } catch {
    return existing;
  }
  // Empty is far likelier a bad response than a person with nothing worth knowing.
  if (!Object.keys(facts).length) return existing;

  must(
    await db().from("user_memory").upsert(
      { user_id: userId, facts, last_session_id: sessionId, updated_at: nowIso() },
      { onConflict: "user_id" },
    ),
    "save memory",
  );
  return facts;
}

/**
 * One reaper run. Stops starting new work once `budgetMs` has passed, so the
 * function returns well inside the platform's wall-clock limit; unprocessed rows
 * stay unclaimed (or their lease expires) and the next run takes them.
 */
export async function sweep(budgetMs: number) {
  const deadline = Date.now() + budgetMs;
  const tally = { refreshed: 0, skipped: 0, retired: 0, finalised: 0, closed: 0, failed: 0, deferred: 0 };

  // Refresh first: a day about to be retired is worth summarising while open, so
  // the closing pass usually finds its work already done.
  for (const s of await rpc<SessionRow[]>("claim_sessions", { p_kind: "refresh", p_limit: BATCH, p_idle_minutes: 10 })) {
    if (Date.now() > deadline) {
      await db().from("therapy_sessions").update({ claimed_at: null }).eq("id", s.id);
      tally.deferred++;
      continue;
    }
    try {
      tally[(await refreshOne(s)) as "refreshed" | "skipped"]++;
    } catch {
      tally.failed++;
    }
  }

  tally.retired = await rpc<number>("retire_finished_days", {});

  for (const s of await rpc<SessionRow[]>("claim_sessions", { p_kind: "finalise", p_limit: BATCH })) {
    if (Date.now() > deadline) {
      await db().from("therapy_sessions").update({ claimed_at: null }).eq("id", s.id);
      tally.deferred++;
      continue;
    }
    try {
      tally[(await finaliseOne(s)) as "finalised" | "closed"]++;
    } catch {
      tally.failed++;
    }
  }
  return tally;
}
