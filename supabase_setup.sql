-- Supabase SQL Editor에 붙여넣고 Run (한 번만)
create table if not exists public.watchlists (
  user_id uuid primary key default auth.uid() references auth.users(id) on delete cascade,
  data jsonb not null default '{}'::jsonb,
  updated_at timestamptz not null default now()
);
alter table public.watchlists enable row level security;
create policy "read own" on public.watchlists for select to authenticated using (auth.uid() = user_id);
create policy "insert own" on public.watchlists for insert to authenticated with check (auth.uid() = user_id);
create policy "update own" on public.watchlists for update to authenticated
  using (auth.uid() = user_id) with check (auth.uid() = user_id);
grant select, insert, update on public.watchlists to authenticated;
