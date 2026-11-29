// POST /reaper — closes finished days and writes summaries. Called by pg_cron every
// two minutes (see migration 20261129000100) with x-cron-secret; verify_jwt off.
//
// Replaces the Python's in-process while-True loop. The 55s budget is how long the
// run keeps *starting* work: LLM calls time out at 90s, so anything started inside
// the budget finishes before the platform's 150s wall clock.
import { requireCron } from "../_shared/cron.ts";
import { HttpError, json } from "../_shared/http.ts";
import { sweep } from "../_shared/summaries.ts";

const BUDGET_MS = 55_000;

Deno.serve(async (req) => {
  try {
    if (req.method !== "POST") throw new HttpError(405, "Method not allowed");
    requireCron(req);
    const tally = await sweep(BUDGET_MS);
    if (Object.values(tally).some((n) => n > 0)) console.log(JSON.stringify({ fn: "reaper", event: "swept", ...tally }));
    return json(tally);
  } catch (e) {
    if (e instanceof HttpError) return json({ detail: e.detail }, e.status);
    console.error(JSON.stringify({ fn: "reaper", event: "error", message: e instanceof Error ? e.message : String(e) }));
    return json({ detail: "reaper failed" }, 500);
  }
});
