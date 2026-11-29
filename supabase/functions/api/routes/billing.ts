// /api/v1/billing/* — Google Play Billing. Dodo is retired; the legacy endpoints that
// installed builds still call answer so those builds degrade instead of crashing.
import { app, body, user } from "../app.ts";
import { HttpError, json } from "../../_shared/http.ts";
import { PURCHASE } from "../../_shared/ratelimit.ts";
import { appStatus, decisive, subscriptions } from "../../_shared/entitlement.ts";
import { syncToken } from "../../_shared/play_sync.ts";

/** The shape hooks/useSubscription.ts parses. Prices come from the Play Billing client now. */
async function view(userId: string) {
  const s = decisive(await subscriptions(userId));
  return {
    status: appStatus(s),
    plan: s && (s.base_plan_id === "monthly" || s.base_plan_id === "yearly") ? s.base_plan_id : "none",
    expires_at: s?.expiry_time ?? null,
    next_billing_date: s?.auto_renewing ? s.expiry_time : null,
    trial_end: s?.in_trial ? s.expiry_time : null,
    is_trialing: appStatus(s) === "trialing",
    region: s?.region_code ?? null,
    currency: null,
    amount: null,
    period: null,
    unlimited: true,
  };
}

app.get("/api/v1/billing/me/subscription", async (c) => json(await view(await user(c))));

app.post("/api/v1/billing/play/verify", async (c) => {
  const userId = await user(c, "purchase", PURCHASE);
  const raw = (await body(c)) as { purchase_token?: unknown; product_id?: unknown };
  const token = raw?.purchase_token;
  if (typeof token !== "string" || token.length < 10 || token.length > 4096) throw new HttpError(422, "Invalid purchase_token");
  // product_id is accepted for the client's convenience; Google's answer is what we store.
  const r = await syncToken(token, userId);
  if (r.status === "unknown") throw new HttpError(404, "Purchase not found");
  if (r.row.state === "SUBSCRIPTION_STATE_PENDING") return json({ status: "pending" }, 202);
  return json(await view(userId));
});

// Old builds show `detail` in an Alert and open `url`; 410 + message makes them say "update".
const UPDATE = "Subscriptions have moved to Google Play. Please update Lily from the Play Store to subscribe.";

// create-checkout: TrialOfferScreen alerts err.detail on !ok.
app.post("/api/v1/billing/create-checkout", async (c) => {
  await user(c);
  throw new HttpError(410, UPDATE);
});

// check-and-activate: subscriptionActivation.ts returns {status:"error", message: detail} on !ok.
app.post("/api/v1/billing/check-and-activate", async (c) => {
  await user(c);
  throw new HttpError(410, UPDATE);
});

// payments: the screen reads data.payments ?? [] and ignores failures; there is no history to show.
app.get("/api/v1/billing/payments", async (c) => {
  await user(c);
  return json({ payments: [] });
});

// cancel-subscription: old app shows a generic alert on !ok (detail unused), so a 409 is safe.
app.post("/api/v1/billing/cancel-subscription", async (c) => {
  await user(c);
  throw new HttpError(409, "Manage or cancel your subscription in the Google Play Store (Payments & subscriptions).");
});

// pricing: usePricing.ts keeps its bundled pricing.generated.ts on !ok, so a clear error is fine.
app.get("/api/v1/billing/pricing", () => {
  throw new HttpError(410, "Prices are shown by Google Play.");
});
