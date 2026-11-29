// POST /play-rtdn — Pub/Sub push endpoint (verify_jwt off; OIDC token checked in handle).
import { handle } from "../_shared/rtdn.ts";

Deno.serve(handle);
