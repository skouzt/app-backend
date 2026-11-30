// The audience rule the app's real Clerk tokens depend on.
import { assertEquals } from "jsr:@std/assert@1";
import { audienceOk } from "../functions/_shared/auth.ts";

Deno.test("no aud claim passes, as python-jose allowed (the app's tokens have none)", () => {
  assertEquals(audienceOk(undefined, "lily"), true);
  assertEquals(audienceOk(null, "lily"), true);
});
Deno.test("a present aud must match", () => {
  assertEquals(audienceOk("lily", "lily"), true);
  assertEquals(audienceOk("someone-else", "lily"), false);
  assertEquals(audienceOk(["a", "lily"], "lily"), true);
  assertEquals(audienceOk(["a", "b"], "lily"), false);
  assertEquals(audienceOk(42, "lily"), false);
});
