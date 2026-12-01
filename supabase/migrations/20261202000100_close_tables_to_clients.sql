-- The app now ships the project's publishable key (for Supabase Auth). It never
-- queries tables itself: every read and write goes through the Edge API, which
-- uses the service role and bypasses RLS. So no client role gets any table.
--
-- Before this, two tables had RLS off (dodo_subscriptions, pending_verifications)
-- and user_info carried a SELECT policy with `OR user_id IS NOT NULL` (every row)
-- plus an INSERT policy `WITH CHECK (true)` — readable and writable by anyone
-- holding the key.
do $$
declare t record; p record;
begin
  for t in select c.relname from pg_class c join pg_namespace n on n.oid = c.relnamespace
           where n.nspname = 'public' and c.relkind = 'r' loop
    execute format('alter table public.%I enable row level security', t.relname);
    for p in select policyname from pg_policies where schemaname = 'public' and tablename = t.relname loop
      execute format('drop policy %I on public.%I', p.policyname, t.relname);
    end loop;
  end loop;
end $$;

revoke all on all tables in schema public from anon, authenticated;
revoke all on all sequences in schema public from anon, authenticated;
alter default privileges in schema public revoke all on tables from anon, authenticated;
alter default privileges in schema public revoke all on sequences from anon, authenticated;
