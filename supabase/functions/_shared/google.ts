// Google Play Developer API (subscriptions) and Pub/Sub push verification.
// Copied from iMavi's _shared/google.ts (service-account OAuth + OIDC check), with
// subscriptionsv2 in place of one-time products.
// Env: PLAY_PACKAGE_NAME, GOOGLE_PLAY_SERVICE_ACCOUNT_JSON, PLAY_PUBSUB_AUDIENCE, PLAY_PUBSUB_SERVICE_ACCOUNT.
import { createRemoteJWKSet, importPKCS8, jwtVerify, SignJWT } from "./deps.ts";

const PUBLISHER = "https://androidpublisher.googleapis.com/androidpublisher/v3/applications";

let fetchImpl: typeof fetch = (...a) => fetch(...a);
/** Tests swap in a mock. */
export function setFetch(f: typeof fetch) {
  fetchImpl = f;
  tokens.clear();
}

export function packageName(): string {
  const p = Deno.env.get("PLAY_PACKAGE_NAME");
  if (!p) throw new Error("PLAY_PACKAGE_NAME is not set");
  return p;
}

// ── Service-account access tokens ───────────────────────────────────────────
const tokens = new Map<string, { token: string; exp: number }>();

async function accessToken(scope: string): Promise<string> {
  const cached = tokens.get(scope);
  if (cached && cached.exp > Date.now() + 60_000) return cached.token;
  const sa = JSON.parse(Deno.env.get("GOOGLE_PLAY_SERVICE_ACCOUNT_JSON") ?? "{}");
  if (!sa.client_email || !sa.private_key) throw new Error("GOOGLE_PLAY_SERVICE_ACCOUNT_JSON is not set");
  const now = Math.floor(Date.now() / 1000);
  const assertion = await new SignJWT({ scope })
    .setProtectedHeader({ alg: "RS256", typ: "JWT" })
    .setIssuer(sa.client_email).setAudience("https://oauth2.googleapis.com/token")
    .setIssuedAt(now).setExpirationTime(now + 3600)
    .sign(await importPKCS8(sa.private_key, "RS256"));
  const res = await fetchImpl("https://oauth2.googleapis.com/token", {
    method: "POST",
    headers: { "content-type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({ grant_type: "urn:ietf:params:oauth:grant-type:jwt-bearer", assertion }),
  });
  if (!res.ok) throw new Error(`google token exchange failed (${res.status})`);
  const b = await res.json();
  tokens.set(scope, { token: b.access_token, exp: Date.now() + (b.expires_in ?? 3600) * 1000 });
  return b.access_token;
}

async function play(path: string, init: RequestInit = {}): Promise<Response> {
  const t = await accessToken("https://www.googleapis.com/auth/androidpublisher");
  return fetchImpl(`${PUBLISHER}/${encodeURIComponent(packageName())}${path}`, {
    ...init,
    headers: { authorization: `Bearer ${t}`, "content-type": "application/json" },
    signal: AbortSignal.timeout(30_000),
  });
}

// ── Subscriptions ────────────────────────────────────────────────────────────
export type LineItem = {
  productId: string;
  expiryTime: string | null;
  autoRenewing: boolean;
  basePlanId: string | null;
  offerId: string | null;
  inTrial: boolean;
};

export type Subscription = {
  state: string; // SUBSCRIPTION_STATE_*
  lineItems: LineItem[];
  linkedPurchaseToken: string | null;
  obfuscatedExternalAccountId: string | null;
  acknowledged: boolean;
  isTest: boolean;
  latestOrderId: string | null;
  regionCode: string | null;
  // deno-lint-ignore no-explicit-any
  raw: any;
};

/** True when this line item is currently in a free-trial phase. */
// deno-lint-ignore no-explicit-any
function isTrial(li: any): boolean {
  // offerPhase.freeTrial is the documented current-phase field on SubscriptionPurchaseLineItem
  // (oneof basePrice | introductoryPrice | freeTrial | prorationPeriod) but I could not confirm
  // it against live docs from here; if absent, fall back to the offer id containing "trial".
  //
  // When offerPhase is present it is the only answer. A trial offer keeps the same
  // offerId after the trial converts to paid, so consulting the id then would report
  // a paying subscriber as trialing for as long as they stay subscribed.
  if (li.offerPhase) return li.offerPhase.freeTrial != null;
  return /trial/i.test(String(li.offerDetails?.offerId ?? ""));
}

/** purchases.subscriptionsv2.get. Null when Google doesn't know the token. */
export async function getSubscription(token: string): Promise<Subscription | null> {
  const res = await play(`/purchases/subscriptionsv2/tokens/${encodeURIComponent(token)}`);
  if (res.status === 404 || res.status === 410 || res.status === 400) return null;
  if (!res.ok) throw new Error(`play subscriptionsv2.get failed (${res.status})`);
  const b = await res.json();
  return {
    state: String(b.subscriptionState ?? ""),
    // deno-lint-ignore no-explicit-any
    lineItems: (b.lineItems ?? []).map((li: any): LineItem => ({
      productId: String(li.productId),
      expiryTime: li.expiryTime ?? null,
      autoRenewing: li.autoRenewingPlan?.autoRenewEnabled === true,
      basePlanId: li.offerDetails?.basePlanId ?? null,
      offerId: li.offerDetails?.offerId ?? null,
      inTrial: isTrial(li),
    })),
    linkedPurchaseToken: b.linkedPurchaseToken ?? null,
    obfuscatedExternalAccountId: b.externalAccountIdentifiers?.obfuscatedExternalAccountId ?? null,
    acknowledged: b.acknowledgementState === "ACKNOWLEDGEMENT_STATE_ACKNOWLEDGED",
    isTest: b.testPurchase != null,
    latestOrderId: b.latestOrderId ?? null,
    regionCode: b.regionCode ?? null,
    raw: b,
  };
}

/** v1 subscriptions acknowledge. 409 (already acknowledged) counts as success. */
export async function acknowledgeSubscription(productId: string, token: string): Promise<void> {
  const res = await play(`/purchases/subscriptions/${encodeURIComponent(productId)}/tokens/${encodeURIComponent(token)}:acknowledge`, { method: "POST", body: "{}" });
  if (!res.ok && res.status !== 409) throw new Error(`play acknowledge failed (${res.status})`);
}

// ── Pub/Sub push (Real-time developer notifications) ─────────────────────────
let googleJwks: Parameters<typeof jwtVerify>[1] = createRemoteJWKSet(new URL("https://www.googleapis.com/oauth2/v3/certs"));
/** Tests swap in a local key set. */
export function setJwks(k: Parameters<typeof jwtVerify>[1]) {
  googleJwks = k;
}

/** Verifies the OIDC token Pub/Sub attaches to push requests: signature, issuer, audience, sender. */
export async function verifyPubSubPush(authHeader: string | null): Promise<boolean> {
  const token = authHeader?.startsWith("Bearer ") ? authHeader.slice(7) : "";
  const audience = Deno.env.get("PLAY_PUBSUB_AUDIENCE");
  const sender = Deno.env.get("PLAY_PUBSUB_SERVICE_ACCOUNT");
  if (!token || !audience || !sender) return false;
  try {
    const { payload } = await jwtVerify(token, googleJwks, { issuer: ["https://accounts.google.com", "accounts.google.com"], audience });
    return payload.email === sender && payload.email_verified === true;
  } catch {
    return false;
  }
}
