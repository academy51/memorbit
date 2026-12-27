-- Lets signed-in Supabase users read, search and delete their own memories, and
-- nobody else's. Adding and changing memories stays with your server, which
-- connects through memorbit and keeps the history right.

create extension if not exists vector with schema extensions;

-- Access. Supabase grants new tables to its public roles, so start from nothing.

alter table public.memorbit_records enable row level security;
alter table public.memorbit_history enable row level security;
alter table public.memorbit_embedding enable row level security;

revoke all on public.memorbit_records, public.memorbit_history, public.memorbit_embedding
    from anon, authenticated;
grant select, delete on public.memorbit_records to authenticated;
grant select on public.memorbit_history to authenticated;

create policy "Users read their own memories" on public.memorbit_records
    for select to authenticated using (user_id = (select auth.uid())::text);
create policy "Users delete their own memories" on public.memorbit_records
    for delete to authenticated using (user_id = (select auth.uid())::text);
-- The policy above also limits this subquery.
create policy "Users read their own history" on public.memorbit_history
    for select to authenticated
    using (exists (select from public.memorbit_records r where r.id = memorbit_history.id));

-- Deleting a user deletes their memories.

create function public.memorbit_forget_deleted_user() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
    delete from public.memorbit_records where user_id = old.id::text;
    return old;
end $$;
revoke execute on function public.memorbit_forget_deleted_user()
    from public, anon, authenticated;
create trigger memorbit_forget_deleted_user after delete on auth.users
    for each row execute function public.memorbit_forget_deleted_user();

-- Search.
--
-- There is no vector index on purpose. A pgvector index covers all users at once
-- and filters afterwards, so it can miss a user's memories when those of others
-- are closer to the query. The index on user_id finds one user's memories, and
-- comparing each of them is exact and works for vectors of any size.

create index memorbit_records_words on public.memorbit_records
    using gin (to_tsvector('english', text));

-- Finds the signed-in user's memories by words and, if query_embedding is given,
-- by meaning. With an agent it searches that agent's memories and the shared
-- ones, without one only the shared ones. The agent is a filter, not a barrier:
-- users can read the memories of all their own agents.
create function public.memorbit_search(
    query text,
    query_embedding real[] default null,
    agent text default null,
    max_results integer default 5
) returns table (
    id text, text text, metadata json, agent_id text, created_at timestamptz,
    updated_at timestamptz, score double precision
)
language sql stable security invoker
set search_path = ''
as $$
    with by_meaning as materialized (
        select r.id, r.embedding::extensions.vector
            operator(extensions.<=>) query_embedding::extensions.vector as distance
        from public.memorbit_records r
        where query_embedding is not null and r.embedding is not null
            and r.user_id = (select auth.uid())::text
            and (r.agent_id is null or r.agent_id = agent)
        order by distance, r.id
        limit least(max_results, 100) * 4
    ), words as (
        -- Any word may match.
        select string_agg(quote_literal(word), ' | ')::tsquery as wanted
        from unnest(tsvector_to_array(to_tsvector('english', query))) as word
    ), by_words as materialized (
        select r.id, ts_rank_cd(to_tsvector('english', r.text), words.wanted) as relevance
        from public.memorbit_records r, words
        where to_tsvector('english', r.text) @@ words.wanted
            and r.user_id = (select auth.uid())::text
            and (r.agent_id is null or r.agent_id = agent)
        order by relevance desc, r.id
        limit least(max_results, 100) * 4
    ), scores as (
        -- Reciprocal rank fusion: a high place in either list counts.
        select places.id, sum(1.0 / (60 + places.place))::double precision as score
        from (
            select m.id, row_number() over (order by m.distance, m.id) as place
            from by_meaning m
            union all
            select w.id, row_number() over (order by w.relevance desc, w.id) from by_words w
        ) as places
        group by places.id
    )
    select r.id, r.text, r.metadata, r.agent_id, r.created_at, r.updated_at, scores.score
    from scores join public.memorbit_records r on r.id = scores.id
    order by scores.score desc, r.id
    limit least(max_results, 100)
$$;
revoke execute on function public.memorbit_search from public, anon;
grant execute on function public.memorbit_search to authenticated;
