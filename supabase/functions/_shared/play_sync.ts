// Turns a Play purchase token into a play_subscriptions row. Always re-fetches from
// Google: neither the app's claim nor an RTDN payload is trusted for state.
import { db, must } from "./db.ts";
import { HttpError } from "./http.ts";
import { acknowledgeSubscription, getSubscription, type LineItem, type Subscription } from "./google.ts";
import type { PlaySub } from "./entitlement.ts";

export type Row = PlaySub & {
  offer_id: string | null;
  acknowledged: boolean;
  linked_purchase_token: string | null;
  latest_order_id: string | null;
  is_test: boolean;
  raw: unknown;
};

export type Store = {
  get(token: string): Promise<Row | null>;
  upsert(row: Omit<Row, "superseded_by" | "updated_at">): Promise<void>;
  supersede(oldToken: string, newToken: string): Promise<void>;
  setAcknowledged(token: string): Promise<void>;
};

const dbStore: Store = {
  async get(token) {
    return must(await db().from("play_subscriptions").select("*").eq("purchase_token", token).maybeSingle(), "play_subscriptions") as Row | null;
  },
  async upsert(row) {
    must(await db().from("play_subscriptions").upsert({ ...row, updated_at: new Date().toISOString() }, { onConflict: "purchase_token" }), "play_subscriptions upsert");
  },
  async supersede(oldToken, newToken) {
    must(await db().from("play_subscriptions").update({ superseded_by: newToken }).eq("purchase_token", oldToken), "play_subscriptions supersede");
  },
  async setAcknowledged(token) {
    must(await db().from("play_subscriptions").update({ acknowledged: true }).eq("purchase_token", token), "play_subscriptions ack");
  },
};

// ── Pure decisions ───────────────────────────────────────────────────────────
/** The line item with the latest expiry (ties: first). */
export function latestItem(items: LineItem[]): LineItem | null {
  let best: LineItem | null = null;
  for (const li of items) {
    if (!best || Date.parse(li.expiryTime ?? "") > Date.parse(best.expiryTime ?? "")) best = li;
  }
  return best;
}

/** Google's deadline is 3 days from purchase, after which it refunds and revokes. */
export function shouldAcknowledge(sub: Pick<Subscription, "state" | "acknowledged">): boolean {
  return !sub.acknowledged &&
    (sub.state === "SUBSCRIPTION_STATE_ACTIVE" || sub.state === "SUBSCRIPTION_STATE_IN_GRACE_PERIOD");
}

/**
 * Who owns this token: Google's obfuscated id, else the linked token's owner, else the
 * row we already hold, else the caller. Throws 403 rather than ever reassigning.
 */
export function resolveOwner(
  sub: Pick<Subscription, "obfuscatedExternalAccountId">,
  existingUser: string | null,
  linkedUser: string | null,
  claimingUserId: string | null,
): string | null {
  const obf = sub.obfuscatedExternalAccountId;
  if (obf && claimingUserId && obf !== claimingUserId) throw new HttpError(403, "This purchase belongs to another account");
  const owner = obf ?? linkedUser ?? existingUser ?? claimingUserId;
  if (owner && existingUser && existingUser !== owner) throw new HttpError(403, "This purchase belongs to another account");
  if (owner && claimingUserId && claimingUserId !== owner) throw new HttpError(403, "This purchase belongs to another account");
  return owner;
}

export function toRow(token: string, sub: Subscription, owner: string | null): Omit<Row, "superseded_by" | "updated_at"> {
  const li = latestItem(sub.lineItems);
  const expiries = sub.lineItems.map((l) => Date.parse(l.expiryTime ?? "")).filter(Number.isFinite);
  return {
    purchase_token: token,
    user_id: owner,
    product_id: li?.productId ?? "",
    base_plan_id: li?.basePlanId ?? null,
    offer_id: li?.offerId ?? null,
    state: sub.state,
    expiry_time: expiries.length ? new Date(Math.max(...expiries)).toISOString() : null,
    auto_renewing: li?.autoRenewing ?? false,
    in_trial: li?.inTrial ?? false,
    acknowledged: sub.acknowledged,
    linked_purchase_token: sub.linkedPurchaseToken,
    latest_order_id: sub.latestOrderId,
    region_code: sub.regionCode,
    is_test: sub.isTest, // still granted: license testers and Play reviewers need access
    raw: sub.raw,
  };
}

// ── Sync ─────────────────────────────────────────────────────────────────────
export type SyncResult = { status: "unknown" } | { status: "synced"; row: Omit<Row, "superseded_by" | "updated_at"> };

export async function syncToken(token: string, claimingUserId: string | null, store: Store = dbStore): Promise<SyncResult> {
  const sub = await getSubscription(token);
  if (!sub) return { status: "unknown" };

  const existing = await store.get(token);
  const linked = sub.linkedPurchaseToken ? await store.get(sub.linkedPurchaseToken) : null;
  const owner = resolveOwner(sub, existing?.user_id ?? null, linked?.user_id ?? null, claimingUserId);

  const row = toRow(token, sub, owner);
  await store.upsert(row);
  if (linked) await store.supersede(linked.purchase_token, token);

  if (shouldAcknowledge(sub) && row.product_id) {
    await acknowledgeSubscription(row.product_id, token);
    await store.setAcknowledged(token);
    row.acknowledged = true;
  }
  return { status: "synced", row };
}
