//! The contract every backend must meet, run from Rust. The fuller suite is in
//! the Python tests. To check your own backend, add it to `backends!`.

use std::sync::Arc;

use chrono::{TimeDelta, Utc};
use memorbit::stores::{
    InMemoryStore, MongoOptions, MongoStore, MySqlOptions, MySqlStore, PostgresOptions,
    PostgresStore, RedisOptions, RedisStore, SqliteStore,
};
use memorbit::{
    Access, Action, AddOptions, Changes, Error, Memory, Message, Metadata, NewText, Record, Scope,
    SearchResult, SkipReason, Store, UpdateOptions, rank_records,
};
use mysql::prelude::Queryable;

/// Keeps whatever a backend needs alive, and cleans it up afterwards.
struct Backend {
    store: Arc<dyn Store>,
    _cleanup: Option<Box<dyn std::any::Any>>,
}

struct DropSchema {
    url: String,
    schema: String,
}

impl Drop for DropSchema {
    fn drop(&mut self) {
        let mut admin = postgres::Client::connect(&self.url, postgres::NoTls).unwrap();
        admin.batch_execute(&format!("DROP SCHEMA {} CASCADE", self.schema)).unwrap();
    }
}

fn in_memory() -> Option<Backend> {
    Some(Backend { store: Arc::new(InMemoryStore::default()), _cleanup: None })
}

fn sqlite() -> Option<Backend> {
    let folder = tempfile::tempdir().unwrap();
    let store = SqliteStore::open(folder.path().join("memory.db")).unwrap();
    Some(Backend { store: Arc::new(store), _cleanup: Some(Box::new(folder)) })
}

fn unique_name() -> String {
    let nanos = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let thread = format!("{:?}", std::thread::current().id()).replace(['(', ')'], "");
    format!("memorbit_test_{nanos}_{thread}").to_lowercase()
}

/// Runs in its own schema, or not at all without MEMORBIT_TEST_POSTGRES.
fn postgres_server() -> Option<Backend> {
    let Ok(url) = std::env::var("MEMORBIT_TEST_POSTGRES") else {
        eprintln!("SKIPPED: set MEMORBIT_TEST_POSTGRES to a connection URL to run this");
        return None;
    };
    let schema = unique_name();
    postgres::Client::connect(&url, postgres::NoTls)
        .unwrap()
        .batch_execute(&format!("CREATE SCHEMA {schema}"))
        .unwrap();
    let cleanup = DropSchema { url: url.clone(), schema: schema.clone() };
    let separator = if url.contains('?') { '&' } else { '?' };
    let scoped = format!("{url}{separator}options=-c%20search_path%3D{schema}");
    let store = PostgresStore::connect(&scoped, PostgresOptions::default()).unwrap();
    Some(Backend { store: Arc::new(store), _cleanup: Some(Box::new(cleanup)) })
}

struct DropDatabase {
    url: String,
    database: String,
}

impl Drop for DropDatabase {
    fn drop(&mut self) {
        let mut admin = mysql::Conn::new(self.url.as_str()).unwrap();
        admin.query_drop(format!("DROP DATABASE {}", self.database)).unwrap();
    }
}

/// Runs in its own database, or not at all without the variable.
fn mysql_compatible(variable: &str) -> Option<Backend> {
    let Ok(url) = std::env::var(variable) else {
        eprintln!("SKIPPED: set {variable} to a connection URL to run this");
        return None;
    };
    let database = unique_name();
    mysql::Conn::new(url.as_str())
        .unwrap()
        .query_drop(format!("CREATE DATABASE {database}"))
        .unwrap();
    // The last part of the path is the database to use.
    let (server, _) = url.rsplit_once('/').unwrap();
    let scoped = format!("{server}/{database}");
    let cleanup = DropDatabase { url, database };
    let store = MySqlStore::connect(&scoped, MySqlOptions::default()).unwrap();
    Some(Backend { store: Arc::new(store), _cleanup: Some(Box::new(cleanup)) })
}

fn mysql_server() -> Option<Backend> {
    mysql_compatible("MEMORBIT_TEST_MYSQL")
}

fn mariadb_server() -> Option<Backend> {
    mysql_compatible("MEMORBIT_TEST_MARIADB")
}

struct DropKeys {
    url: String,
    prefix: String,
}

impl Drop for DropKeys {
    fn drop(&mut self) {
        let mut admin = redis::Client::open(self.url.as_str()).unwrap().get_connection().unwrap();
        let pattern = format!("{{{}}}:*", self.prefix);
        let keys: Vec<String> = redis::cmd("KEYS").arg(pattern).query(&mut admin).unwrap();
        if !keys.is_empty() {
            redis::cmd("DEL").arg(keys).exec(&mut admin).unwrap();
        }
    }
}

/// Runs under its own key prefix, or not at all without MEMORBIT_TEST_REDIS.
fn redis_server() -> Option<Backend> {
    let Ok(url) = std::env::var("MEMORBIT_TEST_REDIS") else {
        eprintln!("SKIPPED: set MEMORBIT_TEST_REDIS to a connection URL to run this");
        return None;
    };
    let key_prefix = unique_name();
    let cleanup = DropKeys { url: url.clone(), prefix: key_prefix.clone() };
    let options = RedisOptions { key_prefix, ..RedisOptions::default() };
    let store = RedisStore::connect(&url, options).unwrap();
    Some(Backend { store: Arc::new(store), _cleanup: Some(Box::new(cleanup)) })
}

struct DropMongo(mongodb::sync::Database);

impl Drop for DropMongo {
    fn drop(&mut self) {
        self.0.drop().run().unwrap();
    }
}

/// Runs in its own database, or not at all without MEMORBIT_TEST_MONGODB.
fn mongodb_server() -> Option<Backend> {
    let Ok(url) = std::env::var("MEMORBIT_TEST_MONGODB") else {
        eprintln!("SKIPPED: set MEMORBIT_TEST_MONGODB to a connection URL to run this");
        return None;
    };
    let database = unique_name();
    // The name goes between the last slash and any options.
    let (server, options) = url.split_once('?').map_or((url.as_str(), ""), |(a, b)| (a, b));
    let (server, _) = server.rsplit_once('/').unwrap();
    let scoped = format!("{server}/{database}?{options}");
    let client = mongodb::sync::Client::with_uri_str(&url).unwrap();
    let cleanup = DropMongo(client.database(&database));
    let store = MongoStore::connect(&scoped, MongoOptions::default()).unwrap();
    Some(Backend { store: Arc::new(store), _cleanup: Some(Box::new(cleanup)) })
}

macro_rules! backends {
    ($($backend:ident),*; $tests:tt) => { $(backends!(@one $backend $tests);)* };
    (@one $backend:ident { $($test:ident),* $(,)? }) => {
        mod $backend {
            $(#[test] fn $test() {
                if let Some(backend) = super::$backend() {
                    super::$test(backend.store.clone());
                }
            })*
        }
    };
}

backends!(in_memory, sqlite, postgres_server, mysql_server, mariadb_server, redis_server, mongodb_server; {
    records_round_trip,
    spaces_are_shared_by_those_who_may,
    scopes_are_enforced,
    ids_are_compared_exactly,
    update_changes_only_what_is_given,
    update_keeps_history,
    one_embedding_model_per_store,
    your_own_id_never_overwrites,
    sources_are_kept_only_on_request,
    search_uses_words_and_meaning,
    search_equals_ranking_every_record,
    search_by_meaning_finds_a_small_user_in_a_crowd,
    search_uses_a_new_embedding_of_the_same_text,
    forgetting_in_bulk,
    the_closest_of_many_is_found,
    expired_memories_are_hidden_until_they_are_deleted,
    expiry_can_change,
    learning_checks_before_saving,
});

fn metadata(json: &str) -> Metadata {
    serde_json::from_str(json).unwrap()
}

fn records_round_trip(store: Arc<dyn Store>) {
    let memory = Memory::new(store).with_embedder(Box::new(|_| Ok(vec![0.1, -2.5, 3e-8])));
    let scope = Scope::agent("u1", "a1");
    let data = metadata(r#"{"z": 1.50, "a": [null, "é"], "big": 1180591620717411303424}"#);
    let first = memory.add("తెలుగు 🎵", &scope, data).unwrap();
    let second = memory.add("second", &scope, Metadata::new()).unwrap();
    assert_eq!(memory.get(&first.id, &scope).unwrap(), Some(first.clone()));
    assert_eq!(memory.recent(&scope, None).unwrap(), [second.clone(), first]);
    assert_eq!(memory.recent(&scope, Some(1)).unwrap(), [second]);
}

fn scopes_are_enforced(store: Arc<dyn Store>) {
    let memory = Memory::new(store);
    let owner = Scope::agent("u1", "a1");
    let record = memory.add("pizza", &owner, Metadata::new()).unwrap();
    for outsider in [Scope::user("u1"), Scope::agent("u1", "a2"), Scope::agent("u2", "a1")] {
        assert_eq!(memory.get(&record.id, &outsider).unwrap(), None);
        assert!(memory.recent(&outsider, None).unwrap().is_empty());
        assert!(memory.search("pizza", &outsider, 5).unwrap().is_empty());
        assert_eq!(memory.update(&record.id, &outsider, Some("x"), None).unwrap(), None);
        assert!(!memory.forget(&record.id, &outsider).unwrap());
    }
    assert_eq!(memory.get(&record.id, &owner).unwrap(), Some(record));

    let shared = memory.add("shared", &Scope::user("u1"), Metadata::new()).unwrap();
    assert_eq!(memory.get(&shared.id, &owner).unwrap(), Some(shared));
}

fn ids_are_compared_exactly(store: Arc<dyn Store>) {
    let memory = Memory::new(store);
    let owner = Scope::agent("José", "Support");
    memory.add("secret", &owner, Metadata::new()).unwrap();
    for user in ["josé", "Jose", "José ", "Jose\u{301}", "JOSÉ"] {
        assert!(
            memory.recent(&Scope::agent(user, "Support"), None).unwrap().is_empty(),
            "{user:?}"
        );
        assert_eq!(memory.forget_user(user).unwrap(), 0, "{user:?}");
    }
    for agent in ["support", "Support ", "Süpport"] {
        assert!(memory.recent(&Scope::agent("José", agent), None).unwrap().is_empty(), "{agent:?}");
        assert_eq!(memory.forget_agent("José", agent).unwrap(), 0, "{agent:?}");
    }
    assert_eq!(memory.recent(&owner, None).unwrap().len(), 1);
}

fn update_changes_only_what_is_given(store: Arc<dyn Store>) {
    let scope = Scope::user("u1");
    let embedded = Memory::new(store.clone())
        .with_embedder(Box::new(|text| Ok(vec![text.len() as f32])))
        .with_embedding_model("length");
    let added = embedded.add("Pune", &scope, metadata(r#"{"k": 1}"#)).unwrap();

    let updated = embedded.update(&added.id, &scope, Some("Delhi"), None).unwrap().unwrap();
    assert_eq!((updated.text.as_str(), &updated.metadata), ("Delhi", &added.metadata));
    assert_eq!(updated.embedding, Some(vec![5.0]));
    assert_eq!(updated.created_at, added.created_at);
    assert_eq!(embedded.get(&added.id, &scope).unwrap(), Some(updated));

    let plain = Memory::new(store);
    let updated = plain.update(&added.id, &scope, None, Some(Metadata::new())).unwrap().unwrap();
    assert_eq!((updated.text.as_str(), updated.metadata.len()), ("Delhi", 0));
    assert_eq!(updated.embedding, Some(vec![5.0]));
    // The old vector would describe the wrong text.
    let updated = plain.update(&added.id, &scope, Some("Goa"), None).unwrap().unwrap();
    assert_eq!(updated.embedding, None);
}

fn update_keeps_history(store: Arc<dyn Store>) {
    let memory = Memory::new(store);
    let scope = Scope::user("u1");
    let added = memory.add("works at Acme", &scope, Metadata::new()).unwrap();
    let updated = memory.update(&added.id, &scope, Some("works at Globex"), None).unwrap().unwrap();
    let replaced = Record { valid_to: Some(updated.valid_from), ..added.clone() };
    assert_eq!((updated.version, updated.valid_to), (2, None));
    assert_eq!(memory.history(&added.id, &scope).unwrap(), [updated.clone(), replaced]);
    assert!(memory.history(&added.id, &Scope::user("u2")).unwrap().is_empty());
    assert!(memory.search("Acme", &scope, 5).unwrap().is_empty());
    assert_eq!(memory.recent(&scope, None).unwrap(), [updated]);

    assert!(memory.forget(&added.id, &scope).unwrap());
    assert!(memory.history(&added.id, &scope).unwrap().is_empty());
}

fn one_embedding_model_per_store(store: Arc<dyn Store>) {
    let scope = Scope::user("u1");
    let memory = |size: usize, name: &str| {
        Memory::new(store.clone())
            .with_embedder(Box::new(move |_| Ok(vec![1.0; size])))
            .with_embedding_model(name)
    };
    memory(2, "small").add("x", &scope, Metadata::new()).unwrap();
    memory(2, "small").add("x", &scope, Metadata::new()).unwrap();
    for other in [memory(2, "large"), memory(3, "small")] {
        assert!(matches!(other.add("x", &scope, Metadata::new()), Err(Error::Invalid(_))));
        assert!(matches!(other.search("x", &scope, 5), Err(Error::Invalid(_))));
    }
    assert_eq!(Memory::new(store.clone()).recent(&scope, None).unwrap().len(), 2);
}

fn your_own_id_never_overwrites(store: Arc<dyn Store>) {
    let memory = Memory::new(store);
    let add = |id: &str, user: &str| {
        memory.add_with("x", &Scope::user(user), AddOptions { id: Some(id), ..Default::default() })
    };
    let added = add("6f0c0f5e-3f0b-4a53-9d0c-5b1c5f0f7a55", "u1").unwrap();
    assert_eq!(added.id, "6f0c0f5e3f0b4a539d0c5b1c5f0f7a55");
    assert!(matches!(add(&added.id, "u1"), Err(Error::Storage(_))));
    assert!(matches!(add(&added.id, "u2"), Err(Error::Storage(_))));
    assert!(matches!(add("42", "u1"), Err(Error::Invalid(_))));
    assert_eq!(memory.recent(&Scope::user("u1"), None).unwrap(), [added]);
}

fn sources_are_kept_only_on_request(store: Arc<dyn Store>) {
    let scope = Scope::user("u1");
    for (keep, expected) in [(false, None), (true, Some("the message".to_owned()))] {
        let memory = Memory::new(store.clone()).keep_sources(keep);
        let options = AddOptions { source: Some("the message"), ..Default::default() };
        let added = memory.add_with("x", &scope, options).unwrap();
        assert_eq!(added.source, expected);
        memory.update(&added.id, &scope, Some("y"), None).unwrap();
        let sources: Vec<_> =
            memory.history(&added.id, &scope).unwrap().into_iter().map(|r| r.source).collect();
        assert_eq!(sources, [None, expected]);
    }
}

fn search_uses_words_and_meaning(store: Arc<dyn Store>) {
    let scope = Scope::user("u1");
    let food = |text: &str| -> Vec<f32> {
        let about_food = text.contains("sushi") || text.contains("dinner");
        if about_food { vec![1.0, 0.0] } else { vec![0.0, 1.0] }
    };
    let memory = Memory::new(store.clone()).with_embedder(Box::new(move |text| Ok(food(text))));
    memory.add("loves sushi", &scope, Metadata::new()).unwrap();
    memory.add("flight to Paris", &scope, Metadata::new()).unwrap();
    assert_eq!(memory.search("dinner", &scope, 5).unwrap()[0].record.text, "loves sushi");

    let words = Memory::new(store);
    assert!(words.search("dinner", &scope, 5).unwrap().is_empty());
    assert_eq!(words.search("Paris?", &scope, 5).unwrap()[0].record.text, "flight to Paris");
}

/// An index must not change what a search finds. There are few enough records
/// here that a search by meaning compares all of them too.
fn search_equals_ranking_every_record(store: Arc<dyn Store>) {
    const WORDS: [&str; 13] = [
        "the",
        "dog",
        "Dog's",
        "dogs",
        "likes",
        "red",
        "blue",
        "కుక్క",
        "tea",
        "and",
        "rex-2",
        "我养猫",
        "ชาไทย",
    ];
    let mut state = 7_u32;
    let mut random = move |below: usize| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as usize % below
    };
    for (user, size) in [("words", 0), ("short vectors", 5), ("long vectors", 300)] {
        let mut text = || {
            let words: Vec<_> = (0..=random(12)).map(|_| WORDS[random(WORDS.len())]).collect();
            // Some records have no embedding, from before there was an embedder.
            let embedding = (size > 0 && random(10) > 0)
                .then(|| (0..size).map(|_| random(2001) as f32 / 1000.0 - 1.0).collect::<Vec<_>>());
            (words.join(" "), embedding)
        };
        let scopes = [Scope::user(user), Scope::agent(user, "a"), Scope::agent(user, "b")];
        let memory = Memory::new(store.clone());
        for i in 0..200 {
            let scope = &scopes[i % 3];
            let mut record = Memory::in_memory().add("x", scope, Metadata::new()).unwrap();
            (record.text, record.embedding) = text();
            // Some have expired, and some of those only since an update.
            let expires_at = (i % 11 < 3).then_some(record.created_at);
            if i % 5 > 0 {
                record.expires_at = expires_at;
            }
            store.insert(&record).unwrap();
            if i % 5 == 0 {
                let (text, embedding) = text();
                let text = (i % 2 == 0).then_some(NewText { text, source: None, embedding });
                let expires_at = Some(expires_at);
                let changes = Changes {
                    updated_at: record.updated_at + TimeDelta::days(1),
                    text,
                    metadata: None,
                    expires_at,
                    only_embedding: false,
                };
                store.update(&record.id, scope, &changes).unwrap().unwrap();
            }
            if i % 7 == 0 {
                assert!(memory.forget(&record.id, scope).unwrap());
            }
        }
        for scope in &scopes {
            let all = store.recent(scope, None).unwrap();
            // The present, then with no text changed yet, and with half of them changed.
            let middle = all[all.len() / 2].created_at;
            let half_changed = middle + TimeDelta::days(1);
            let times =
                [None, Some(middle), Some(middle + TimeDelta::hours(1)), Some(half_changed)];
            for (limit, as_of) in [1, 5, 1000].into_iter().flat_map(|l| times.map(|t| (l, t))) {
                let (query, embedding) = text();
                let embedding = embedding.as_deref();
                let all: Vec<_> = match as_of {
                    None => all.clone(),
                    Some(time) => {
                        let versions =
                            all.iter().flat_map(|r| store.history(&r.id, scope).unwrap());
                        versions.filter(|version| version.was_current(time)).collect()
                    }
                };
                for query in [query.as_str(), "the", "red tea red", "liking dogs", "猫", "nothing"]
                {
                    let found = match as_of {
                        None => store.search(scope, query, embedding, limit),
                        Some(time) => store.search_as_of(scope, query, embedding, limit, time),
                    };
                    let found = found.unwrap();
                    let expected = rank_records(all.clone(), query, embedding, limit);
                    let ids = |results: &[SearchResult]| -> Vec<_> {
                        results.iter().map(|result| result.record.id.clone()).collect()
                    };
                    assert_eq!(ids(&found), ids(&expected), "{query} {scope:?} {limit} {as_of:?}");
                    for (found, expected) in found.iter().zip(&expected) {
                        assert_eq!(found.record, expected.record);
                        assert!((found.score - expected.score).abs() < 1e-6);
                    }
                }
            }
        }
    }
}

/// More records than a search compares in full, so it has to pick well. Those of
/// another user, and those that have expired, are all closer to the query, and must
/// not crowd out these.
fn search_by_meaning_finds_a_small_user_in_a_crowd(store: Arc<dyn Store>) {
    let near = |distance: usize, seed: usize| -> Vec<f32> {
        // The query is all ones. Each step away from it turns some values around.
        (0..512).map(|i| if (i * 31 + seed) % 512 < distance { -1.0 } else { 1.0 }).collect()
    };
    let add = |user: &str, name: String, embedding: Vec<f32>, expired: bool| {
        let mut record =
            Memory::in_memory().add(&name, &Scope::user(user), Metadata::new()).unwrap();
        record.embedding = Some(embedding);
        record.expires_at = expired.then_some(record.created_at);
        store.insert(&record).unwrap();
    };
    for i in 0..600 {
        add("crowd", format!("crowd{i}"), near(10 + i % 7, i), false);
        add("small", format!("expired{i}"), near(10 + i % 7, i), true);
        if i % 100 == 0 {
            add("small", format!("small{}", i / 100), near(60 + i / 10, i), false);
        }
    }
    add("crowd", "best".into(), near(2, 0), false);
    let search = |user: &str, limit| -> Vec<String> {
        let query = near(0, 0);
        let found = store.search(&Scope::user(user), "x", Some(&query), limit).unwrap();
        found.into_iter().map(|result| result.record.text).collect()
    };
    assert_eq!(search("small", 10), ["small0", "small1", "small2", "small3", "small4", "small5"]);
    assert_eq!(search("crowd", 3)[0], "best");
    assert_eq!(search("crowd", 3).len(), 3);
}

/// An application may embed the same text again, for example with a title added.
fn search_uses_a_new_embedding_of_the_same_text(store: Arc<dyn Store>) {
    let scope = Scope::user("u1");
    let mut ids = Vec::new();
    for i in 0..300 {
        let mut record = Memory::in_memory().add("x", &scope, Metadata::new()).unwrap();
        record.embedding = Some((0..256).map(|j| if j <= i % 9 { -1.0 } else { 1.0 }).collect());
        if i == 0 {
            record.embedding = Some(vec![-1.0; 256]);
        }
        store.insert(&record).unwrap();
        ids.push(record.id);
    }
    let text = Some(NewText { text: "x".into(), source: None, embedding: Some(vec![1.0; 256]) });
    let changes = Changes {
        updated_at: Utc::now(),
        text,
        metadata: None,
        expires_at: None,
        only_embedding: false,
    };
    assert_eq!(store.update(&ids[0], &scope, &changes).unwrap().unwrap().version, 1);
    let found = store.search(&scope, "y", Some(&[1.0; 256]), 1).unwrap();
    assert_eq!(found[0].record.id, ids[0]);
}

fn spaces_are_shared_by_those_who_may(store: Arc<dyn Store>) {
    let editor = |access: &Access| access.space.is_none() || access.user_id == "ann";
    let memory = Memory::new(store.clone()).with_access_check(Box::new(move |access| {
        Ok(editor(access) || access.action == Action::Read)
    }));
    let (ann, sam) = (Scope::user("ann").in_space("team"), Scope::user("sam").in_space("team"));
    let ours = memory.add("ours", &ann, Metadata::new()).unwrap();
    memory.add("mine", &Scope::user("sam"), Metadata::new()).unwrap();
    assert_eq!(ours.space(), Some("team"));
    assert_eq!(memory.recent(&sam, None).unwrap(), std::slice::from_ref(&ours));
    for denied in [
        memory.add("x", &sam, Metadata::new()).map(|_| ()),
        memory.update(&ours.id, &sam, Some("x"), None).map(|_| ()),
        memory.forget(&ours.id, &sam).map(|_| ()),
        memory.forget_space("team", "sam").map(|_| ()),
    ] {
        assert!(matches!(denied, Err(Error::Denied(access)) if access.user_id == "sam"));
    }
    let broken =
        Memory::new(store.clone()).with_access_check(Box::new(|_| Err("server is down".into())));
    assert!(matches!(broken.recent(&sam, None), Err(Error::AccessCheck(_))));
    let without = Memory::new(store);
    assert!(matches!(without.recent(&sam, None), Err(Error::Invalid(_))));
    assert!(matches!(without.recent(&Scope::user(ours.user_id), None), Err(Error::Invalid(_))));
    assert_eq!(memory.forget_space("team", "ann").unwrap(), 1);
}

fn forgetting_in_bulk(store: Arc<dyn Store>) {
    let memory = Memory::new(store);
    for scope in [Scope::user("u1"), Scope::agent("u1", "a1"), Scope::agent("u1", "a2")] {
        memory.add("x", &scope, Metadata::new()).unwrap();
    }
    memory.add("x", &Scope::user("u2"), Metadata::new()).unwrap();
    assert_eq!(memory.forget_agent("u1", "a1").unwrap(), 1);
    assert_eq!(memory.recent(&Scope::agent("u1", "a2"), None).unwrap().len(), 2);
    assert_eq!(memory.forget_user("u1").unwrap(), 2);
    assert_eq!(memory.recent(&Scope::user("u2"), None).unwrap().len(), 1);
}

/// With more records than a search compares in full, the index has to pick them well.
fn the_closest_of_many_is_found(store: Arc<dyn Store>) {
    let mut state = 7_u32;
    let mut vector = move || -> Vec<f32> {
        let mut random = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        (0..256).map(|_| random() + random() + random()).collect()
    };
    let owner = Scope::user("u1");
    let mut record = Memory::in_memory().add("tea", &owner, Metadata::new()).unwrap();
    let mut records = Vec::new();
    for i in 0..1000 {
        record.id = format!("{i:032x}");
        record.embedding = Some(vector());
        store.insert(&record).unwrap();
        records.push(record.clone());
    }
    for wanted in records.iter().step_by(50) {
        let theirs = wanted.embedding.as_ref().unwrap();
        let query: Vec<_> = theirs.iter().zip(vector()).map(|(a, b)| a + 1.5 * b).collect();
        let found = store.search(&owner, "nothing", Some(&query), 1).unwrap();
        let expected = rank_records(records.clone(), "nothing", Some(&query), 1);
        assert_eq!(found[0].record.id, wanted.id);
        assert!((found[0].score - expected[0].score).abs() < 1e-6);
    }
}

fn expired_memories_are_hidden_until_they_are_deleted(store: Arc<dyn Store>) {
    let memory = Memory::new(store.clone());
    let owner = Scope::agent("u1", "a1");
    let add = |text: &str, scope: &Scope| {
        let added = memory.add(text, scope, Metadata::new()).unwrap();
        let changes = |text: Option<&str>, expires_at| Changes {
            updated_at: added.updated_at,
            text: text.map(|text| NewText { text: text.into(), source: None, embedding: None }),
            metadata: None,
            expires_at,
            only_embedding: false,
        };
        store.update(&added.id, scope, &changes(Some("tea, later"), None)).unwrap().unwrap();
        let over = changes(None, Some(Some(added.created_at)));
        store.update(&added.id, scope, &over).unwrap().unwrap()
    };
    let expired = add("tea", &owner);
    let shared = add("tea", &Scope::user("u1"));
    let of_others = add("tea", &Scope::user("u2"));
    let kept = memory.add("tea, always", &owner, Metadata::new()).unwrap();

    assert_eq!(memory.get(&expired.id, &owner).unwrap(), None);
    assert_eq!(memory.recent(&owner, None).unwrap(), std::slice::from_ref(&kept));
    assert_eq!(memory.recent(&owner, Some(1)).unwrap(), std::slice::from_ref(&kept));
    let found = memory.search("tea later", &owner, 1).unwrap();
    assert_eq!(found[0].record, kept);
    assert_eq!(memory.update(&expired.id, &owner, Some("x"), None).unwrap(), None);
    let history = memory.history(&expired.id, &owner).unwrap();
    assert_eq!((history.len(), &history[0], history[1].expires_at), (2, &expired, None));

    // Forgetting still reaches them.
    assert!(memory.forget(&shared.id, &owner).unwrap());
    assert_eq!(memory.forget_expired().unwrap(), 2);
    assert_eq!(memory.forget_expired().unwrap(), 0);
    assert!(memory.history(&expired.id, &owner).unwrap().is_empty());
    assert!(memory.history(&of_others.id, &Scope::user("u2")).unwrap().is_empty());
    assert_eq!(memory.recent(&owner, None).unwrap(), [kept]);
    add("tea", &owner);
    assert_eq!(memory.forget_user("u1").unwrap(), 2);
}

fn expiry_can_change(store: Arc<dyn Store>) {
    let memory = Memory::new(store.clone());
    let scope = Scope::user("u1");
    let soon = Utc::now() + TimeDelta::hours(1);
    let options = AddOptions { expires_at: Some(soon), ..Default::default() };
    let added = memory.add_with("on holiday", &scope, options).unwrap();
    assert_eq!(added.expires_at.unwrap().timestamp_micros(), soon.timestamp_micros());
    assert_eq!(memory.get(&added.id, &scope).unwrap(), Some(added.clone()));
    assert_eq!(memory.search("holiday", &scope, 5).unwrap()[0].record, added);

    let updated = memory.update(&added.id, &scope, Some("in Goa"), None).unwrap().unwrap();
    assert_eq!(updated.expires_at, added.expires_at);
    let change = |expires_at| {
        let options = UpdateOptions { expires_at: Some(expires_at), ..Default::default() };
        memory.update_with(&added.id, &scope, options)
    };
    let later = change(Some(soon + TimeDelta::days(30))).unwrap().unwrap();
    assert!(later.expires_at > added.expires_at);
    assert_eq!(later.version, 2);
    assert_eq!(memory.get(&added.id, &scope).unwrap(), Some(later));
    assert!(matches!(change(Some(Utc::now())), Err(Error::Invalid(_))));
    assert_eq!(change(None).unwrap().unwrap().expires_at, None);
    assert_eq!(memory.get(&added.id, &scope).unwrap().unwrap().expires_at, None);
    assert_eq!(memory.forget_expired().unwrap(), 0);
}

fn learning_checks_before_saving(store: Arc<dyn Store>) {
    let memory = Memory::new(store).with_model(Box::new(|prompt| {
        let answer = if prompt.contains("Memories:") {
            r#"{"decisions": [{"fact": 1, "decision": "replaces", "memory": 1}]}"#
        } else {
            r#"{"facts": [{"text": "Works at Globex", "quote": "joined Globex"},
                          {"text": "Prefers Vim", "quote": "prefers Vim"}]}"#
        };
        Ok(answer.to_owned())
    }));
    let scope = Scope::user("u1");
    let job = memory.add("Works at Acme", &scope, Metadata::new()).unwrap();
    let said =
        [Message::new("assistant", "He prefers Vim"), Message::new("user", "I joined Globex")];
    let learned = memory.learn(&said, &scope, &Metadata::new(), None).unwrap();
    assert!(learned.added.is_empty());
    assert_eq!((&learned.updated[0].id, learned.updated[0].version), (&job.id, 2));
    assert_eq!(learned.skipped[0].reason, SkipReason::NotSaidByUser);

    let again = memory.add("works at globex", &scope, Metadata::new()).unwrap();
    let merged = memory.merge_duplicates(&scope, false).unwrap();
    assert_eq!((&merged[0].kept.id, &merged[0].removed[0].id), (&job.id, &again.id));
    assert_eq!(memory.recent(&scope, None).unwrap(), learned.updated);
}

#[test]
fn sqlite_files_can_be_opened_by_many_at_once() {
    let folder = tempfile::tempdir().unwrap();
    for round in 0..20 {
        let path = folder.path().join(format!("{round}.db"));
        std::thread::scope(|threads| {
            for _ in 0..8 {
                threads.spawn(|| SqliteStore::open(&path).unwrap());
            }
        });
    }
}
