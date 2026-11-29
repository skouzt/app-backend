-- Lily on Supabase Edge Functions: the database side.
--
-- Everything the Python process held in memory or did in a loop moves here,
-- because Edge Functions are short-lived and many run at once:
--   1. rate limits         (were in-process counters — would enforce nothing)
--   2. session bookkeeping (atomic message counts, day retirement, reaper leases)
--   3. Play subscriptions  (replaces Dodo)
--   4. scheduling          (pg_cron replaces the reaper's while-True loop)
-- Functions are SECURITY DEFINER with an empty search_path and are callable only
-- by the service role, which exists only inside Edge Functions.

-- ── 1. Rate limits ───────────────────────────────────────────────────────────

create table if not exists public.rate_limit_hits (
  key          text        not null,
  window_start timestamptz not null,
  hits         integer     not null default 1,
  primary key (key, window_start)
);
alter table public.rate_limit_hits enable row level security;

-- Both layers in one round-trip. The daily window is aligned to UTC midnight,
-- matching "resets at midnight UTC" in the 429 the app shows. A request refused
-- by the daily cap is not counted against the burst window.
create or replace function public.rate_limit_check(
  p_key text, p_burst integer, p_window_seconds integer, p_daily integer
) returns text
language plpgsql security definer set search_path = '' as $$
declare
  day_start   timestamptz := date_trunc('day', now() at time zone 'utc') at time zone 'utc';
  burst_start timestamptz := to_timestamp(floor(extract(epoch from now()) / p_window_seconds) * p_window_seconds);
  n integer;
begin
  insert into public.rate_limit_hits as r (key, window_start) values (p_key || ':day', day_start)
    on conflict (key, window_start) do update set hits = r.hits + 1
    returning hits into n;
  if n > p_daily then return 'daily'; end if;

  insert into public.rate_limit_hits as r (key, window_start) values (p_key || ':burst', burst_start)
    on conflict (key, window_start) do update set hits = r.hits + 1
    returning hits into n;
  if n > p_burst then return 'burst'; end if;
  return 'ok';
end $$;

-- ── 2. Sessions ──────────────────────────────────────────────────────────────

alter table public.therapy_sessions
  add column if not exists claimed_at timestamptz;

-- The Python read the count, added to it and wrote it back. Two sends at once
-- lost an increment, and message_count is the watermark the summary refresh
-- compares against — so a lost count could leave a day summarised short.
create or replace function public.touch_session(p_id uuid, p_added integer) returns void
language sql security definer set search_path = '' as $$
  update public.therapy_sessions
     set message_count = coalesce(message_count, 0) + p_added,
         last_message_at = now(),
         updated_at = now()
   where id = p_id;
$$;

-- A zone name Postgres doesn't know must not abort the whole sweep; it falls back
-- to UTC, as zone_for() did in the Python.
create or replace function public.safe_zone(p_tz text) returns text
language sql stable security definer set search_path = '' as $$
  select coalesce((select name from pg_catalog.pg_timezone_names where name = p_tz limit 1), 'UTC');
$$;

-- active → closing for every session whose owner's local day has ended. One
-- statement over all rows: the Python looked at 20 unordered active sessions per
-- sweep, so a backlog of today's sessions could starve yesterday's forever.
-- Sessions with no user_info row (they exist) are judged in UTC.
create or replace function public.retire_finished_days() returns integer
language sql security definer set search_path = '' as $$
  with done as (
    update public.therapy_sessions s
       set status = 'closing', updated_at = now()
      from (
        select s2.id
          from public.therapy_sessions s2
          left join public.user_info u on u.user_id = s2.user_id
         where s2.status = 'active'
           and s2.date < (now() at time zone public.safe_zone(u.timezone))::date
      ) stale
     where s.id = stale.id and s.status = 'active'
    returning 1
  )
  select count(*)::integer from done;
$$;

-- Leases. Overlapping reaper runs must not both pay for the same summary, and a
-- run killed at the 150s wall clock must not strand its rows: a lease older than
-- five minutes is treated as abandoned and the row is claimed again.
--
-- 'refresh':  open sessions quiet for p_idle_minutes with unsummarised messages.
-- 'finalise': sessions waiting in 'closing'.
create or replace function public.claim_sessions(p_kind text, p_limit integer, p_idle_minutes integer default 10)
returns setof public.therapy_sessions
language plpgsql security definer set search_path = '' as $$
begin
  if p_kind = 'refresh' then
    return query
      update public.therapy_sessions s set claimed_at = now()
       where s.id in (
         select id from public.therapy_sessions
          where status = 'active'
            and last_message_at < now() - make_interval(mins => p_idle_minutes)
            and coalesce(message_count, 0) > coalesce(summarised_message_count, 0)
            and (claimed_at is null or claimed_at < now() - interval '5 minutes')
          order by last_message_at
          limit p_limit
          for update skip locked)
      returning s.*;
  elsif p_kind = 'finalise' then
    return query
      update public.therapy_sessions s set claimed_at = now()
       where s.id in (
         select id from public.therapy_sessions
          where status = 'closing'
            and (claimed_at is null or claimed_at < now() - interval '5 minutes')
          order by updated_at
          limit p_limit
          for update skip locked)
      returning s.*;
  else
    raise exception 'unknown claim kind %', p_kind;
  end if;
end $$;

create index if not exists therapy_sessions_closing
  on public.therapy_sessions (updated_at) where status = 'closing';

-- ── 3. Google Play subscriptions ─────────────────────────────────────────────
--
-- One row per purchase token. Google's subscriptionsv2 response is the source of
-- truth; the RTDN handler and /billing/play/verify both re-fetch it and upsert
-- here, so a redelivered or out-of-order notification is a harmless repeat.
-- A user can hold several tokens over time (resubscribe, upgrade); access is
-- "any row currently granting".
create table if not exists public.play_subscriptions (
  purchase_token        text primary key,
  -- Null only when Google gave no obfuscatedExternalAccountId and the linked
  -- token was unknown; /billing/play/verify claims the row for the caller.
  user_id               text,
  product_id            text        not null,
  base_plan_id          text,
  offer_id              text,
  -- SUBSCRIPTION_STATE_* from subscriptionsv2, verbatim.
  state                 text        not null,
  expiry_time           timestamptz,
  auto_renewing         boolean     not null default false,
  in_trial              boolean     not null default false,
  acknowledged          boolean     not null default false,
  linked_purchase_token text,
  -- Set when a newer token replaced this one (resubscribe or plan change).
  superseded_by         text,
  latest_order_id       text,
  region_code           text,
  is_test               boolean     not null default false,
  raw                   jsonb       not null default '{}'::jsonb,
  created_at            timestamptz not null default now(),
  updated_at            timestamptz not null default now()
);
create index if not exists play_subscriptions_user on public.play_subscriptions (user_id);
alter table public.play_subscriptions enable row level security;

-- ── 4. Scheduling ────────────────────────────────────────────────────────────
--
-- pg_cron calls functions through pg_net. The project URL and CRON_SECRET live in
-- Vault, never in this file. Create them once:
--   select vault.create_secret('https://degpsehogqaraaztvqol.supabase.co', 'lily_project_url');
--   select vault.create_secret('<CRON_SECRET>', 'lily_cron_secret');
create extension if not exists pg_cron;
create extension if not exists pg_net;

create or replace function public.call_scheduled(p_fn text) returns void
language plpgsql security definer set search_path = '' as $$
declare
  base   text := (select decrypted_secret from vault.decrypted_secrets where name = 'lily_project_url');
  secret text := (select decrypted_secret from vault.decrypted_secrets where name = 'lily_cron_secret');
begin
  if base is null or secret is null then
    raise log 'lily call_scheduled(%): vault secrets missing, skipped', p_fn;
    return;
  end if;
  perform net.http_post(
    url := base || '/functions/v1/' || p_fn,
    headers := jsonb_build_object('content-type', 'application/json', 'x-cron-secret', secret),
    body := '{}'::jsonb,
    timeout_milliseconds := 150000
  );
end $$;

-- Every two minutes: the reaper stops starting new work after 55s and LLM calls
-- time out at 90s, so a run ends inside the 150s wall clock and consecutive runs
-- don't overlap in the normal case; the leases cover the abnormal one.
select cron.schedule('lily-reaper', '*/2 * * * *', $$select public.call_scheduled('reaper')$$);

-- Housekeeping, which also counts as activity for the free tier's 7-day pause —
-- the pause that took production down unnoticed in November 2026.
select cron.schedule('lily-rate-limit-prune', '17 3 * * *',
  $$delete from public.rate_limit_hits where window_start < now() - interval '2 days'$$);

-- ── Lock down ────────────────────────────────────────────────────────────────

revoke all on function public.rate_limit_check(text, integer, integer, integer) from public, anon, authenticated;
revoke all on function public.touch_session(uuid, integer) from public, anon, authenticated;
revoke all on function public.retire_finished_days() from public, anon, authenticated;
revoke all on function public.claim_sessions(text, integer, integer) from public, anon, authenticated;
revoke all on function public.call_scheduled(text) from public, anon, authenticated;
revoke all on function public.safe_zone(text) from public, anon, authenticated;
-- Revoking from public also strips the service role, which is the only caller.
grant execute on function public.rate_limit_check(text, integer, integer, integer) to service_role;
grant execute on function public.touch_session(uuid, integer) to service_role;
grant execute on function public.retire_finished_days() to service_role;
grant execute on function public.claim_sessions(text, integer, integer) to service_role;
grant execute on function public.call_scheduled(text) to service_role;
grant execute on function public.safe_zone(text) to service_role;
