-- Hides memories from signed-in users once they expire, as memorbit does. This also
-- covers their history and memorbit_search, which can only read what this allows.
alter policy "Users read their own memories" on public.memorbit_records
    using (
        user_id = (select auth.uid())::text and (expires_at is null or expires_at > now())
    );
