// The TypeScript prompt must be byte-identical to the Python one for the same
// inputs. Fixtures come from gen_prompt_fixtures.py, which runs the Python code.
//   deno test supabase/tests/prompt_parity_test.ts --allow-read
import { assertEquals } from "jsr:@std/assert@1";
import { assembleSystemPrompt, cleanMemory, normalisePrefs } from "../functions/_shared/prompt.ts";

type Case = {
  user_info: Record<string, unknown> | null;
  recent: { date: string; title: string; summary: string }[];
  prefs_raw: unknown;
  memory_raw: unknown;
  prefs: unknown;
  memory: unknown;
  prompt: string;
};

const cases: Case[] = JSON.parse(
  await Deno.readTextFile(new URL("./fixtures/prompt_parity.json", import.meta.url)),
);

Deno.test(`normalisePrefs matches Python normalise() on ${cases.length} cases`, () => {
  for (const [i, c] of cases.entries()) assertEquals(normalisePrefs(c.prefs_raw), c.prefs, `case ${i}`);
});

Deno.test(`cleanMemory matches Python _clean() on ${cases.length} cases`, () => {
  for (const [i, c] of cases.entries()) assertEquals(cleanMemory(c.memory_raw), c.memory, `case ${i}`);
});

Deno.test(`assembled system prompt is byte-identical on ${cases.length} cases`, () => {
  let failures = 0;
  for (const [i, c] of cases.entries()) {
    const got = assembleSystemPrompt({
      userInfo: c.user_info,
      recent: c.recent,
      prefs: normalisePrefs(c.prefs_raw),
      memory: cleanMemory(c.memory_raw),
    });
    if (got !== c.prompt) {
      if (failures++ < 3) assertEquals(got, c.prompt, `case ${i} tz=${c.user_info?.timezone}`);
    }
  }
  assertEquals(failures, 0, `${failures} prompts differ`);
});
