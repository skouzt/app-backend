// Play real-time developer notification handler (Pub/Sub push). Lives here, not in
// play-rtdn/index.ts, so tests can import it without starting a server.
// The payload is only a pointer: state is always re-fetched from Google.
import { syncToken } from "./play_sync.ts";
import { packageName, verifyPubSubPush } from "./google.ts";
import { json, log, readText, type Ctx } from "./http.ts";

export async function handle(req: Request): Promise<Response> {
  const ctx: Ctx = { requestId: crypto.randomUUID(), fn: "play-rtdn" };
  if (!(await verifyPubSubPush(req.headers.get("authorization")))) {
    log(ctx, "pubsub_jwt_invalid");
    return json({ detail: "unauthorized" }, 401);
  }
  // deno-lint-ignore no-explicit-any
  let n: Record<string, any>;
  try {
    const push = JSON.parse(await readText(req, 64 * 1024));
    n = JSON.parse(atob(push.message.data ?? ""));
  } catch {
    log(ctx, "rtdn_garbage");
    return json({ ok: true, ignored: true }); // a retry would never parse either
  }
  if (n.packageName !== packageName()) {
    log(ctx, "rtdn_wrong_package");
    return json({ ok: true, ignored: true });
  }

  const sn = n.subscriptionNotification;
  const vp = n.voidedPurchaseNotification;
  // productType 1 = subscription (2 = one-time); the re-fetch reflects the revocation.
  const token: unknown = sn?.purchaseToken ?? (vp && Number(vp.productType) === 1 ? vp.purchaseToken : undefined);
  if (typeof token !== "string" || !token) {
    log(ctx, "rtdn_ignored", { kind: n.testNotification ? "test" : Object.keys(n).filter((k) => k.endsWith("Notification")).join(",") });
    return json({ ok: true, ignored: true });
  }
  try {
    const r = await syncToken(token, null);
    log(ctx, "rtdn_synced", { result: r.status, type: sn?.notificationType ?? "voided" });
    return json({ ok: true });
  } catch (e) {
    // A 403 owner conflict never resolves by retrying, so ack it. Anything else
    // (Google outage, DB error) is 5xx so Pub/Sub retries.
    if ((e as { status?: number }).status === 403) {
      log(ctx, "rtdn_owner_conflict");
      return json({ ok: true, ignored: true });
    }
    console.error(JSON.stringify({ fn: ctx.fn, rid: ctx.requestId, event: "error", message: e instanceof Error ? e.message : String(e) }));
    return json({ detail: "sync failed" }, 500);
  }
}
