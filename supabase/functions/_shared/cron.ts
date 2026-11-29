// Scheduled functions (pg_cron → pg_net) authenticate with CRON_SECRET, so the
// service role key never has to live in SQL.
import { HttpError, safeEqual } from "./http.ts";

export function requireCron(req: Request) {
  const secret = Deno.env.get("CRON_SECRET") ?? "";
  if (!secret || !safeEqual(req.headers.get("x-cron-secret") ?? "", secret)) {
    throw new HttpError(401, "Unauthorized", "bad cron secret");
  }
}
