//   deno test supabase/tests/play_sync_test.ts --allow-read --allow-env
import { assert, assertEquals, assertRejects } from "jsr:@std/assert@1";
import { setFetch, setJwks } from "../functions/_shared/google.ts";
import { resolveOwner, shouldAcknowledge, syncToken, toRow, type Row, type Store } from "../functions/_shared/play_sync.ts";
import { handle } from "../functions/_shared/rtdn.ts";
import { SignJWT } from "../functions/_shared/deps.ts";
import { HttpError } from "../functions/_shared/http.ts";

// A throwaway service account so the real token-exchange code runs.
const kp = await crypto.subtle.generateKey({ name: "RSASSA-PKCS1-v1_5", modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]), hash: "SHA-256" }, true, ["sign"]);
const der = new Uint8Array(await crypto.subtle.exportKey("pkcs8", kp.privateKey));
const pem = `-----BEGIN PRIVATE KEY-----\n${btoa(String.fromCharCode(...der))}\n-----END PRIVATE KEY-----`;
Deno.env.set("PLAY_PACKAGE_NAME", "com.aletheia.app");
Deno.env.set("GOOGLE_PLAY_SERVICE_ACCOUNT_JSON", JSON.stringify({ client_email: "sa@x.iam", private_key: pem }));
Deno.env.set("PLAY_PUBSUB_AUDIENCE", "aud");
Deno.env.set("PLAY_PUBSUB_SERVICE_ACCOUNT", "push@x.iam");

type Body = Record<string, unknown>;
const google = (b: Body | null, calls: string[] = []) =>
  setFetch((input, init) => {
    const url = String(input);
    calls.push(`${init?.method ?? "GET"} ${url}`);
    if (url.includes("oauth2.googleapis.com")) return Promise.resolve(Response.json({ access_token: "t", expires_in: 3600 }));
    if (url.includes(":acknowledge")) return Promise.resolve(new Response("{}"));
    return Promise.resolve(b ? Response.json(b) : new Response("{}", { status: 404 }));
  });

const sub = (over: Body = {}): Body => ({
  subscriptionState: "SUBSCRIPTION_STATE_ACTIVE",
  acknowledgementState: "ACKNOWLEDGEMENT_STATE_PENDING",
  latestOrderId: "GPA.1",
  regionCode: "IN",
  externalAccountIdentifiers: { obfuscatedExternalAccountId: "user_a" },
  lineItems: [
    { productId: "lily", expiryTime: "2026-12-01T00:00:00Z", autoRenewingPlan: { autoRenewEnabled: true }, offerDetails: { basePlanId: "monthly", offerId: "trial" } },
    { productId: "lily", expiryTime: "2026-12-05T00:00:00Z", autoRenewingPlan: { autoRenewEnabled: false }, offerDetails: { basePlanId: "yearly" } },
  ],
  ...over,
});

function memStore(rows: Row[] = []): Store & { rows: Map<string, Row> } {
  const m = new Map(rows.map((r) => [r.purchase_token, r]));
  return {
    rows: m,
    get: (t) => Promise.resolve(m.get(t) ?? null),
    upsert: (r) => (m.set(r.purchase_token, { ...m.get(r.purchase_token), ...r } as Row), Promise.resolve()),
    supersede: (o, n) => (m.set(o, { ...m.get(o)!, superseded_by: n }), Promise.resolve()),
    setAcknowledged: (t) => (m.set(t, { ...m.get(t)!, acknowledged: true }), Promise.resolve()),
  };
}
const oldRow = (over: Partial<Row> = {}) => ({ purchase_token: "old", user_id: "user_a", ...over }) as Row;

Deno.test("owner comes from the obfuscated id, even with no claimant", async () => {
  google(sub());
  const s = memStore();
  const r = await syncToken("tok-aaaaaaaaaa", null, s);
  assertEquals(r.status === "synced" && r.row.user_id, "user_a");
  assertEquals(s.rows.get("tok-aaaaaaaaaa")?.user_id, "user_a");
});

Deno.test("obfuscated id differing from the claimant is 403 and stores nothing", async () => {
  google(sub());
  const s = memStore();
  const e = await assertRejects(() => syncToken("tok-aaaaaaaaaa", "user_b", s), HttpError);
  assertEquals(e.status, 403);
  assertEquals(s.rows.size, 0);
});

Deno.test("a token already owned by someone else is never reassigned", async () => {
  google(sub({ externalAccountIdentifiers: undefined }));
  const s = memStore([{ purchase_token: "tok-aaaaaaaaaa", user_id: "user_a" } as Row]);
  const e = await assertRejects(() => syncToken("tok-aaaaaaaaaa", "user_b", s), HttpError);
  assertEquals(e.status, 403);
});

Deno.test("linked token carries the user and is superseded", async () => {
  google(sub({ externalAccountIdentifiers: undefined, linkedPurchaseToken: "old" }));
  const s = memStore([oldRow()]);
  const r = await syncToken("tok-new-aaaaa", null, s);
  assertEquals(r.status === "synced" && r.row.user_id, "user_a");
  assertEquals(s.rows.get("old")?.superseded_by, "tok-new-aaaaa");
});

Deno.test("no obfuscated id, no link: caller claims it; no caller leaves it null", async () => {
  google(sub({ externalAccountIdentifiers: undefined }));
  const a = await syncToken("tok-aaaaaaaaaa", "user_c", memStore());
  assertEquals(a.status === "synced" && a.row.user_id, "user_c");
  const b = await syncToken("tok-aaaaaaaaaa", null, memStore());
  assertEquals(b.status === "synced" && b.row.user_id, null);
});

Deno.test("acknowledges only ACTIVE/GRACE and unacknowledged; repeat sync converges", async () => {
  let calls: string[] = [];
  google(sub(), calls);
  const s = memStore();
  await syncToken("tok-aaaaaaaaaa", null, s);
  assertEquals(calls.filter((c) => c.includes(":acknowledge")).length, 1);
  assert(s.rows.get("tok-aaaaaaaaaa")?.acknowledged);

  google(sub({ subscriptionState: "SUBSCRIPTION_STATE_PENDING" }), calls = []);
  await syncToken("tok-bbbbbbbbbb", null, memStore());
  google(sub({ acknowledgementState: "ACKNOWLEDGEMENT_STATE_ACKNOWLEDGED" }), calls);
  await syncToken("tok-cccccccccc", null, memStore());
  assertEquals(calls.filter((c) => c.includes(":acknowledge")).length, 0);

  google(sub(), []);
  await syncToken("tok-aaaaaaaaaa", null, s);
  assertEquals(s.rows.size, 1);
});

Deno.test("field mapping: max expiry, latest line item, test flag, trial fallback", () => {
  assert(shouldAcknowledge({ state: "SUBSCRIPTION_STATE_IN_GRACE_PERIOD", acknowledged: false }));
  assert(!shouldAcknowledge({ state: "SUBSCRIPTION_STATE_CANCELED", acknowledged: false }));
  assertEquals(resolveOwner({ obfuscatedExternalAccountId: null }, null, null, null), null);
  google(sub({ testPurchase: {} }));
  return syncToken("tok-aaaaaaaaaa", null, memStore()).then((r) => {
    assert(r.status === "synced");
    assertEquals(r.row.expiry_time, "2026-12-05T00:00:00.000Z");
    assertEquals(r.row.base_plan_id, "yearly");
    assertEquals(r.row.is_test, true);
    assertEquals(r.row.in_trial, false);
    assertEquals(toRow("t", { state: "s", lineItems: [], linkedPurchaseToken: null, obfuscatedExternalAccountId: null, acknowledged: false, isTest: false, latestOrderId: null, regionCode: null, raw: {} }, null).expiry_time, null);
  });
});

const push = (data: Body, auth = "Bearer nope") =>
  new Request("http://x/play-rtdn", {
    method: "POST",
    headers: { authorization: auth },
    body: JSON.stringify({ message: { data: btoa(JSON.stringify(data)) } }),
  });

Deno.test("RTDN with a bad OIDC token is 401", async () => {
  assertEquals((await handle(push({ packageName: "com.aletheia.app" }))).status, 401);
  assertEquals((await handle(new Request("http://x", { method: "POST", body: "{}" }))).status, 401);
});

Deno.test("RTDN with a valid OIDC token: unknown token is 2xx, wrong package is 2xx, Google outage is 5xx", async () => {
  const k = await crypto.subtle.generateKey({ name: "RSASSA-PKCS1-v1_5", modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]), hash: "SHA-256" }, true, ["sign", "verify"]);
  const jwk = { ...(await crypto.subtle.exportKey("jwk", k.publicKey)), kid: "k1", alg: "RS256" };
  setJwks(((): Parameters<typeof setJwks>[0] => {
    const pub = crypto.subtle.importKey("jwk", jwk, { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" }, true, ["verify"]);
    return (() => pub) as unknown as Parameters<typeof setJwks>[0];
  })());
  const jwt = await new SignJWT({ email: "push@x.iam", email_verified: true })
    .setProtectedHeader({ alg: "RS256", kid: "k1" }).setIssuer("https://accounts.google.com").setAudience("aud")
    .setIssuedAt().setExpirationTime("5m").sign(k.privateKey);
  const auth = `Bearer ${jwt}`;

  google(null); // Google: 404 for every token
  const sn = { packageName: "com.aletheia.app", subscriptionNotification: { notificationType: 4, purchaseToken: "garbage-token" } };
  assertEquals((await handle(push(sn, auth))).status, 200);
  assertEquals((await handle(push({ ...sn, packageName: "other" }, auth))).status, 200);
  assertEquals((await handle(push({ packageName: "com.aletheia.app", testNotification: { version: "1.0" } }, auth))).status, 200);

  setFetch((input) => Promise.resolve(String(input).includes("oauth2") ? Response.json({ access_token: "t" }) : new Response("boom", { status: 500 })));
  assertEquals((await handle(push(sn, auth))).status, 500);
});

Deno.test("a converted trial is not reported as trialing: offerPhase wins over the offer id", async () => {
  const item = { productId: "lily", expiryTime: "2027-01-01T00:00:00Z", autoRenewingPlan: { autoRenewEnabled: true },
    offerDetails: { basePlanId: "monthly", offerId: "free-trial" } };
  const cases: [Body, boolean, string][] = [
    [{ ...item, offerPhase: { freeTrial: {} } }, true, "in the trial phase"],
    [{ ...item, offerPhase: { basePrice: {} } }, false, "paying, same trial offer id"],
    [{ ...item }, true, "no offerPhase at all: offer-id fallback"],
  ];
  for (const [li, want, label] of cases) {
    google(sub({ lineItems: [li] }));
    const r = await syncToken("tok-trial", "user_a", memStore());
    assert(r.status === "synced");
    assertEquals(r.row.in_trial, want, label);
  }
});
