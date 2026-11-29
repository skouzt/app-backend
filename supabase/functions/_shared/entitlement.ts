// Whether someone may talk to Lily, from their Google Play subscriptions.
//
// The chat gate and GET /billing/me/subscription both read this, so the app's
// paywall and the server's 402 can never disagree.
//
// Play states (subscriptionsv2.subscriptionState) and what they grant:
//   ACTIVE                    yes — including a free-trial phase
//   IN_GRACE_PERIOD           yes — payment failing, Google is retrying
//   CANCELED                  yes, until expiry — they paid for the period
//   ON_HOLD, PAUSED, PENDING,
//   PENDING_PURCHASE_CANCELED,
//   EXPIRED                   no
// Every granting state is also capped at expiry_time plus a short buffer, so a
// missed notification can never grant forever.
import { db, must } from "./db.ts";

const GRACE_AFTER_EXPIRY_MS = 30 * 60_000;

export type PlaySub = {
  purchase_token: string;
  user_id: string | null;
  product_id: string;
  base_plan_id: string | null;
  state: string;
  expiry_time: string | null;
  auto_renewing: boolean;
  in_trial: boolean;
  superseded_by: string | null;
  region_code: string | null;
  updated_at: string;
};

export function grants(s: PlaySub, now = Date.now()): boolean {
  const expiry = s.expiry_time ? Date.parse(s.expiry_time) : NaN;
  const live = Number.isFinite(expiry) && expiry + GRACE_AFTER_EXPIRY_MS > now;
  switch (s.state) {
    case "SUBSCRIPTION_STATE_ACTIVE":
    case "SUBSCRIPTION_STATE_IN_GRACE_PERIOD":
    case "SUBSCRIPTION_STATE_CANCELED":
      return live;
    default:
      return false;
  }
}

export async function subscriptions(userId: string): Promise<PlaySub[]> {
  return must(
    await db().from("play_subscriptions").select("*").eq("user_id", userId).order("updated_at", { ascending: false }),
    "play_subscriptions",
  ) as PlaySub[];
}

/** The row that decides access: a granting one if any, otherwise the newest. */
export function decisive(subs: PlaySub[], now = Date.now()): PlaySub | null {
  const live = subs.filter((s) => grants(s, now));
  if (live.length) {
    // Several can grant at once during a plan change; the one lasting longest wins.
    return live.reduce((a, b) => (Date.parse(b.expiry_time ?? "") > Date.parse(a.expiry_time ?? "") ? b : a));
  }
  return subs[0] ?? null;
}

/**
 * The status vocabulary the installed app understands (hooks/useSubscription.ts):
 * active | trialing | cancelled | past_due | expired | none, where the app grants
 * on active, trialing and cancelled-before-expiry. Grace period reports as
 * "active" — it grants, and "past_due" would make the app lock someone out that
 * the server is still serving.
 */
export function appStatus(s: PlaySub | null, now = Date.now()): string {
  if (!s) return "none";
  switch (s.state) {
    case "SUBSCRIPTION_STATE_ACTIVE":
      return grants(s, now) ? (s.in_trial ? "trialing" : "active") : "expired";
    case "SUBSCRIPTION_STATE_IN_GRACE_PERIOD":
      return grants(s, now) ? "active" : "expired";
    case "SUBSCRIPTION_STATE_CANCELED":
      return grants(s, now) ? "cancelled" : "expired";
    case "SUBSCRIPTION_STATE_ON_HOLD":
      return "past_due";
    default:
      return "expired";
  }
}

/** The chat gate. Shape matches services/subscription_service.get_subscription_state. */
export async function accessFor(userId: string): Promise<{ allowed: boolean; reason: string | null; plan: string | null }> {
  // Temporary: everyone may chat until the app build with Play Billing ships, since
  // until then nobody has a way to buy. Still bounded per account by the daily
  // CHAT and TRANSCRIBE caps. Turn off with: supabase secrets unset FREE_ACCESS
  // ponytail: env switch, not per-user; replace with a real free tier if one is wanted.
  if (Deno.env.get("FREE_ACCESS") === "true") return { allowed: true, reason: null, plan: null };

  const s = decisive(await subscriptions(userId));
  if (!s) return { allowed: false, reason: "no_active_plan", plan: null };
  if (grants(s)) return { allowed: true, reason: null, plan: s.base_plan_id };
  return { allowed: false, reason: s.in_trial ? "trial_expired" : "expired", plan: s.base_plan_id };
}
