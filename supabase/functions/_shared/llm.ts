// The single place the backend talks to an LLM. DeepSeek over its OpenAI-compatible
// API — a plain fetch, no SDK. Port of services/llm.py.

const TIMEOUT_MS = 90_000;

export type ChatMessage = { role: "system" | "user" | "assistant"; content: string };

export async function complete(
  messages: ChatMessage[],
  // 1500 because deepseek-v4-* reason before answering out of the same budget; at
  // 700 a long reasoning pass consumed everything and the user saw no reply.
  { temperature = 0.8, maxTokens = 1500 }: { temperature?: number; maxTokens?: number } = {},
): Promise<string> {
  const key = Deno.env.get("DEEPSEEK_API_KEY");
  if (!key) throw new Error("DEEPSEEK_API_KEY is not set");
  const base = (Deno.env.get("DEEPSEEK_BASE_URL") ?? "https://api.deepseek.com/v1").replace(/\/$/, "");
  const model = Deno.env.get("DEEPSEEK_MODEL") ?? "deepseek-v4-flash";

  const res = await fetch(`${base}/chat/completions`, {
    method: "POST",
    headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
    body: JSON.stringify({ model, messages, temperature, max_tokens: maxTokens }),
    signal: AbortSignal.timeout(TIMEOUT_MS),
  });
  if (!res.ok) throw new Error(`llm http ${res.status}`);
  const body = await res.json();
  const choice = body?.choices?.[0];
  const content: string | undefined = choice?.message?.content;

  // Truncation and malformed output look identical downstream; name the first.
  if (choice?.finish_reason === "length") {
    const reasoning = body?.usage?.completion_tokens_details?.reasoning_tokens ?? 0;
    throw new Error(`LLM response truncated at max_tokens=${maxTokens} (${reasoning} reasoning tokens)`);
  }
  if (!content || !content.trim()) throw new Error("Empty LLM response");
  return content.trim();
}

function stripFence(text: string): string {
  const t = text.trim();
  if (!t.startsWith("```")) return t;
  const parts = t.split("```");
  if (parts.length < 2) return t;
  let body = parts[1];
  if (body.trimStart().toLowerCase().startsWith("json")) body = body.trimStart().slice(4);
  return body.trim();
}

/** A completion that must parse as a JSON object. Models fence it more often than not. */
export async function completeJson(
  messages: ChatMessage[],
  { temperature = 0.3, maxTokens = 1500 }: { temperature?: number; maxTokens?: number } = {},
): Promise<Record<string, unknown>> {
  const raw = await complete(messages, { temperature, maxTokens });
  let parsed: unknown;
  try {
    parsed = JSON.parse(stripFence(raw));
  } catch {
    throw new Error(`LLM did not return valid JSON (${raw.length} chars)`);
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("LLM returned JSON but not an object");
  return parsed as Record<string, unknown>;
}
