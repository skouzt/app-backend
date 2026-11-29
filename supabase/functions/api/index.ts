// Entry point. Route modules register themselves on the shared app.
import { app } from "./app.ts";
import "./routes/chat.ts";
import "./routes/users.ts";
import "./routes/sessions.ts";
import "./routes/notifications.ts";
import "./routes/billing.ts";

Deno.serve(app.fetch);
