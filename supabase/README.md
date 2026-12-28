# memorbit on Supabase

Migrations that let your app's signed-in users read, search and delete their
own memories straight from the browser or phone, while your server adds and
changes them through memorbit.

You don't need them if only your server touches memories. `PostgresStore` with
your project's connection string is enough, and nobody else can read the tables.

## Set up

1. Copy the files in [migrations](https://github.com/academy51/memorbit/tree/main/supabase/migrations) into your project's
   `supabase/migrations` folder and run `supabase db push`, or run them in order
   in the SQL editor. If memorbit has already created its tables, that's fine.
   After upgrading memorbit, do the same with any new files.
2. On your server, connect with the string from your project's Connect dialog.
   Use the id of the signed-in user, from a token your server has checked:

   ```python
   memory = Memory(PostgresStore(url, create_table=False), embedder=my_embed)
   memory.add("Allergic to peanuts", user_id=user.id)
   ```

3. In your app, search with the Supabase client:

   ```js
   const { data } = await supabase.rpc("memorbit_search", {
     query: "Any peanuts in this?",
     query_embedding: vector, // optional, from the same embedding model
     agent: "support",        // optional
     max_results: 5,          // optional
   });
   ```

## What users can do

| | Their own memories | Other people's |
| --- | --- | --- |
| Read, search, see history | yes | no |
| Delete | yes, with the history | no |
| Add or change | only through your server | no |

- Visitors who are not signed in can do nothing.
- Memories that have expired are hidden from users, so users can't delete them either.
  Your server deletes them, about once an hour while it uses memorbit. If only your app
  reads memories, call `memory.forget_expired()` on the server, for example once a day.
- Deleting a user from Supabase Auth deletes their memories.
- Agents are a filter, not a barrier. Users can read the memories of all their own
  agents, including any original messages you chose to keep.
- This search ranks a little differently from memorbit's own, so scores from the
  two cannot be compared. It understands English word
  endings, but unlike memorbit's own search it does not split Chinese, Japanese or Thai.
- Search compares the query with each of the user's memories, which is exact. With
  10,000 memories of 1,536 numbers each it took about 120 ms on a small machine.

Tested on a real Supabase project with Postgres 17, through its session pooler and
its transaction pooler. Requests from an app were imitated there with Supabase's roles.
Real sign-ups and the web API were tested on a local copy of Supabase.
