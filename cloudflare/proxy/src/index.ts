// aletheia-backend.site/api/* → Lily's Supabase Edge Function.
//
// Every app build has the API URL baked in and OTA is off, so the domain stays
// fixed and this Worker decides what it points at. The function is named "api",
// so /api/v1/x becomes /functions/v1/api/v1/x and the function receives the same
// /api/v1/x path the FastAPI app served.
//
// Headers pass through unchanged, including the Clerk Authorization header the
// function verifies itself (verify_jwt is off). No Supabase key is added here.
const ORIGIN = "https://degpsehogqaraaztvqol.supabase.co/functions/v1";

export default {
  async fetch(req: Request): Promise<Response> {
    const url = new URL(req.url);
    const headers = new Headers(req.headers);
    headers.delete("host");
    for (const k of [...headers.keys()]) if (k.startsWith("cf-")) headers.delete(k);

    return fetch(ORIGIN + url.pathname + url.search, {
      method: req.method,
      headers,
      // Bodies (JSON, and multipart audio for /chat/transcribe) stream through.
      body: req.method === "GET" || req.method === "HEAD" ? undefined : req.body,
      redirect: "manual",
    });
  },
};
