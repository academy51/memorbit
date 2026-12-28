use std::collections::HashMap;
use std::time::Duration;

use chrono::{DateTime, Utc};
use mongodb::IndexModel;
use mongodb::bson::spec::BinarySubtype;
use mongodb::bson::{Binary, Bson, Document, RawDocument, RawDocumentBuf, doc};
use mongodb::error::{ErrorKind, WriteFailure};
use mongodb::options::{ClientOptions, Hint};
use mongodb::sync::{Client, Collection, Database};

use super::index::{Entry, Member, Past, QuerySketch, Shortlist};
use super::{index, pack, unpack};
use crate::ranking::query_words;
use crate::{
    Changes, EmbeddingModel, Error, Metadata, Record, Result, Revision, Scope, SearchResult, Store,
    Unembedded,
};

// One document holds a memory with its replaced versions, in "history". MongoDB
// changes one document as a single step on every kind of server, while
// transactions over several documents need a replica set.
//
// Metadata is JSON text because BSON has no numbers above 64 bits. Times are
// microseconds because BSON dates stop at milliseconds.
//
// "revision" goes up with every change, so that an update can tell whether the
// document is still the one it was worked out from.
//
// "scope", "words", "word_count" and "sketch" are for searches. See index.rs.

const DUPLICATE_KEY: i32 = 11000;
const NAMESPACE_NOT_FOUND: i32 = 26;
/// How many memories to index at once.
const CATCH_UP_BATCH: usize = 200;
/// How many small results to get at once. The server starts with only 101.
const BATCH: u32 = 10_000;

pub struct MongoOptions {
    pub max_connections: u32,
    /// Turn off if the indexes exist and the connecting user may not create them.
    pub create_index: bool,
}

impl Default for MongoOptions {
    fn default() -> Self {
        Self { max_connections: 10, create_index: true }
    }
}

/// Keeps memories in MongoDB, including MongoDB Atlas.
pub struct MongoStore {
    database: Database,
    records: Collection<Document>,
    embedding: Collection<Document>,
}

impl MongoStore {
    /// Connects to a URL such as `mongodb://user:password@host:27017/database`.
    pub fn connect(url: &str, options: MongoOptions) -> Result<Self> {
        if options.max_connections == 0 {
            return Err(Error::Invalid("max_connections must be at least 1".into()));
        }
        let mut given = ClientOptions::parse(url).run()?;
        given.max_pool_size = Some(options.max_connections);
        given.server_selection_timeout.get_or_insert(Duration::from_secs(10));
        let database = Client::with_options(given)?.default_database().ok_or_else(|| {
            Error::Invalid("the MongoDB URL must name a database, as in mongodb://host/name".into())
        })?;
        // The driver connects on first use. Do it now, to report a wrong address
        // or password here.
        database.run_command(doc! { "ping": 1 }).run()?;
        let store = Self {
            records: database.collection("memorbit_records"),
            embedding: database.collection("memorbit_embedding"),
            database,
        };
        let indexes = [recent_index(), expiry_index(), members_index(), words_index()];
        if options.create_index {
            let index = |keys| IndexModel::builder().keys(keys).build();
            store.records.create_indexes(indexes.map(index)).run()?;
        } else if !store.has_words_index()? {
            return Err(Error::storage(
                "the collection memorbit_records has no index for searches yet. Connect once \
                 with create_index turned on, as a user who may create indexes",
            ));
        }
        Ok(store)
    }

    fn find_current(&self, id: &str, scope: &Scope) -> Result<Option<Document>> {
        let mut filter = visible(scope);
        filter.insert("_id", id);
        Ok(self.records.find_one(filter).projection(doc! { "history": 0, "words": 0 }).run()?)
    }

    fn has_words_index(&self) -> Result<bool> {
        let indexes = match self.records.list_indexes().run() {
            // There is no collection yet.
            Err(error) if has_code(&error, NAMESPACE_NOT_FOUND) => return Ok(false),
            indexes => indexes?,
        };
        for index in indexes {
            // Servers may return the ones as another type of number.
            if index?.keys.keys().eq(words_index().keys()) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Indexes what an older memorbit has written or indexed in this scope.
    fn catch_up(&self, scope: &Scope) -> Result<()> {
        let mut old = vec![Bson::Null];
        for name in index::OLD_SCOPES {
            old.extend(index::scope_keys(scope, name).into_iter().map(Bson::Int64));
        }
        let unindexed = doc! { "user_id": &scope.user_id, "scope": { "$in": old } };
        let mut found = self.records.find(unindexed).projection(doc! { "history": 0 }).run()?;
        loop {
            let mut updates = Vec::new();
            for document in found.by_ref().take(CATCH_UP_BATCH) {
                let document = document?;
                let revision = document.get_i64("revision").map_err(Error::storage)?;
                let record = to_record(&document)?;
                let mut fields = index_fields(&record);
                fields.extend(expiry_fields(record.expires_at));
                // If it changed in between, that change or the next search indexes it.
                updates.push(doc! {
                    "q": { "_id": &record.id, "revision": revision },
                    "u": { "$set": fields },
                });
            }
            if updates.is_empty() {
                return Ok(());
            }
            // The driver's own way to send many updates at once needs MongoDB 8.
            let command = doc! { "update": self.records.name(), "updates": updates };
            let reply = self.database.run_command(command).run()?;
            if let Ok([error, ..]) = reply.get_array("writeErrors").map(Vec::as_slice) {
                return Err(Error::storage(format!("could not index the memories: {error}")));
            }
        }
    }

    /// Every memory in scope, with its sketch.
    fn members(&self, scope: &Scope, sketch: &QuerySketch) -> Result<Numbered> {
        let found = self
            .records
            .clone_with_type::<RawDocumentBuf>()
            .find(all_in_scope(scope))
            .projection(doc! { "created_at": 1, "word_count": 1, "sketch": 1 })
            .hint(Hint::Keys(members_index()))
            .batch_size(BATCH)
            .run()?;
        let mut members = Numbered::default();
        for document in found {
            let document = document?;
            let theirs = document.get_binary("sketch").ok().map(|sketch| sketch.bytes);
            members.number(&document, sketch.similarity(theirs))?;
        }
        Ok(members)
    }

    /// The versions that were current at a past time and have been replaced since.
    fn replaced(&self, scope: &Scope, as_of: DateTime<Utc>) -> Result<Vec<Record>> {
        let time = as_of.timestamp_micros();
        let then = doc! { "valid_from": { "$lte": time }, "valid_to": { "$gt": time } };
        let mut filter = visible(scope);
        filter.insert("created_at", doc! { "$lte": time });
        filter.insert("valid_from", doc! { "$gt": time });
        let fields = doc! { "user_id": 1, "agent_id": 1, "created_at": 1, "history": { "$elemMatch": then } };
        let mut versions = Vec::new();
        for document in self.records.find(filter).projection(fields).run()? {
            let document = document?;
            // $elemMatch leaves the first one that fits, and there is only one.
            let Ok([old, ..]) = document.get_array("history").map(Vec::as_slice) else { continue };
            let old = old.as_document().ok_or_else(|| unreadable("history"))?;
            versions.push(to_version(old, &owner(&document)?)?);
        }
        Ok(versions)
    }

    /// How many memories and words there are in scope.
    fn totals(&self, scope: &Scope) -> Result<(usize, u64)> {
        let group = doc! { "_id": null, "n": { "$sum": 1 }, "words": { "$sum": "$word_count" } };
        let mut found = self
            .records
            .aggregate([doc! { "$match": all_in_scope(scope) }, doc! { "$group": group }])
            .hint(Hint::Keys(members_index()))
            .run()?;
        let Some(totals) = found.next().transpose()? else { return Ok((0, 0)) };
        let total = |name| match totals.get(name) {
            Some(Bson::Int32(value)) => Ok(i64::from(*value)),
            Some(Bson::Int64(value)) => Ok(*value),
            _ => Err(unreadable(name)),
        };
        Ok((total("n")? as usize, total("words")? as u64))
    }

    /// Searches the present, or what was current at a time in the past.
    fn search_at(
        &self,
        scope: &Scope,
        query: &str,
        embedding: Option<&[f32]>,
        limit: usize,
        as_of: Option<DateTime<Utc>>,
    ) -> Result<Vec<SearchResult>> {
        self.catch_up(scope)?;
        // A search by words needs only the memories that have one of them.
        let sketch = QuerySketch::new(embedding);
        let (mut found, totals) = match (embedding, as_of) {
            (None, None) => (Numbered::default(), Some(self.totals(scope)?)),
            _ => (self.members(scope, &sketch)?, None),
        };
        let words = query_words(query);
        let mut hits = Vec::new();
        for word in &words {
            // This returns what is in the index, without reading the memories.
            let entries = self
                .records
                .clone_with_type::<RawDocumentBuf>()
                .find(doc! { "words.key": { "$in": index::scope_keys(scope, word) }, "found_until": not_expired() })
                .hint(Hint::Keys(words_index()))
                .return_key(true)
                .batch_size(BATCH)
                .run()?;
            let mut of_word = Vec::new();
            for entry in entries {
                let entry = entry?;
                let count = entry.get_i64("words.count").map_err(Error::storage)?;
                of_word.push((found.number(&entry, 0.0)?, count as u32));
            }
            hits.push(of_word);
        }
        let Numbered { numbers, mut members } = found;
        let past = match as_of {
            None => Past::default(),
            Some(as_of) => {
                let replaced = self.replaced(scope, as_of)?.into_iter();
                let replaced =
                    replaced.filter_map(|record| Some((*numbers.get(&record.id)?, record)));
                Past::new(as_of, replaced.collect(), &mut members, &sketch)
            }
        };
        let mut shortlist = match totals {
            None => Shortlist::new(members),
            Some((records, words)) => Shortlist::with_totals(members, records, words),
        };
        for (word, mut hits) in words.iter().zip(hits) {
            hits.extend(past.hits(word));
            shortlist.add_word(&hits);
        }
        let candidates = shortlist.best(index::candidates(limit, embedding), embedding.is_some());

        let ids: HashMap<_, _> = numbers.into_iter().map(|(id, number)| (number, id)).collect();
        let names: Vec<_> =
            candidates.iter().map(|found| &ids[&past.current(found.number)]).collect();
        let mut records = HashMap::new();
        if !names.is_empty() {
            let mut filter = visible(scope);
            filter.insert("_id", doc! { "$in": names });
            let found =
                self.records.find(filter).projection(doc! { "history": 0, "words": 0 }).run()?;
            for document in found {
                let record = to_record(&document?)?;
                records.insert(record.id.clone(), record);
            }
        }
        past.settle(self, scope, records.values_mut())?;
        Ok(index::rank_found(candidates, records, &ids, &past, embedding, limit))
    }
}

/// Memories found by a search, which gives them numbers.
#[derive(Default)]
struct Numbered {
    numbers: HashMap<String, i64>,
    members: Vec<Member>,
}

impl Numbered {
    /// Returns the memory's number. It gets one if it is new.
    fn number(&mut self, document: &RawDocument, similarity: f64) -> Result<i64> {
        let id = document.get_str("_id").map_err(Error::storage)?;
        if let Some(&number) = self.numbers.get(id) {
            return Ok(number);
        }
        let number = self.members.len() as i64;
        self.members.push(Member {
            number,
            created_at: document.get_i64("created_at").map_err(Error::storage)?,
            words: document.get_i64("word_count").map_err(Error::storage)? as u32,
            similarity,
        });
        self.numbers.insert(id.to_owned(), number);
        Ok(number)
    }
}

/// For the newest memories first.
fn recent_index() -> Document {
    doc! { "user_id": 1, "agent_id": 1, "created_at": -1, "_id": -1 }
}

fn expiry_index() -> Document {
    doc! { "expires_at": 1 }
}

/// Has all that a search needs to know about every memory in scope, so that MongoDB
/// does not read the memories themselves.
fn members_index() -> Document {
    // The first three pick the memories, so that MongoDB passes over no others.
    doc! {
        "user_id": 1, "scope": 1, "found_until": 1,
        "word_count": 1, "created_at": 1, "_id": 1, "sketch": 1,
    }
}

fn words_index() -> Document {
    doc! { "words.key": 1, "words.count": 1, "word_count": 1, "created_at": 1, "found_until": 1, "_id": 1 }
}

impl Store for MongoStore {
    fn insert(&self, record: &Record) -> Result<()> {
        let mut document = version_fields(record)?;
        document.extend(doc! {
            "_id": &record.id,
            "user_id": &record.user_id,
            "agent_id": &record.agent_id,
            "created_at": record.created_at.timestamp_micros(),
            "revision": 1_i64,
            "history": [],
        });
        document.extend(index_fields(record));
        document.extend(expiry_fields(record.expires_at));
        self.records.insert_one(document).run()?;
        Ok(())
    }

    fn get(&self, id: &str, scope: &Scope) -> Result<Option<Record>> {
        self.find_current(id, scope)?.as_ref().map(to_record).transpose()
    }

    fn recent(&self, scope: &Scope, limit: Option<usize>) -> Result<Vec<Record>> {
        // MongoDB reads a limit of zero as no limit.
        let limit = limit.map_or(0, |limit| i64::try_from(limit).unwrap_or(i64::MAX));
        let found = self
            .records
            .find(visible(scope))
            .projection(doc! { "history": 0, "words": 0 })
            .sort(doc! { "created_at": -1, "_id": -1 })
            .limit(limit)
            .run()?;
        found.map(|document| to_record(&document?)).collect()
    }

    fn history(&self, id: &str, scope: &Scope) -> Result<Vec<Record>> {
        let mut filter = in_scope(scope);
        filter.insert("_id", id);
        let Some(document) = self.records.find_one(filter).run()? else { return Ok(Vec::new()) };
        let current = to_record(&document)?;
        let mut versions = Vec::new();
        for old in document.get_array("history").map_err(Error::storage)?.iter().rev() {
            let old = old.as_document().ok_or_else(|| unreadable("history"))?;
            versions.push(to_version(old, &current)?);
        }
        versions.insert(0, current);
        Ok(versions)
    }

    fn update(&self, id: &str, scope: &Scope, changes: &Changes) -> Result<Option<Record>> {
        // If another update gets in between, start again from its result. One of
        // the competing updates always succeeds, so this ends.
        loop {
            let Some(document) = self.find_current(id, scope)? else { return Ok(None) };
            let revision = document.get_i64("revision").map_err(Error::storage)?;
            let Revision { current, replaced } = to_record(&document)?.revise(changes);
            let mut fields = version_fields(&current)?;
            fields.extend(expiry_fields(current.expires_at));
            let mut change = doc! { "$inc": { "revision": 1_i64 } };
            // The embedding can change even if the text stays the same.
            if changes.text.is_some() {
                fields.extend(index_fields(&current));
            }
            if let Some(old) = replaced {
                change.insert("$push", doc! { "history": version_fields(&old)? });
            }
            change.insert("$set", fields);
            let filter = doc! { "_id": id, "revision": revision };
            if self.records.update_one(filter, change).run()?.matched_count > 0 {
                return Ok(Some(current));
            }
        }
    }

    fn delete(&self, id: &str, scope: &Scope) -> Result<bool> {
        let mut filter = in_scope(scope);
        filter.insert("_id", id);
        Ok(self.records.delete_one(filter).run()?.deleted_count > 0)
    }

    fn delete_all(&self, user_id: &str, agent_id: Option<&str>) -> Result<u64> {
        let mut filter = doc! { "user_id": user_id };
        if let Some(agent_id) = agent_id {
            filter.insert("agent_id", agent_id);
        }
        Ok(self.records.delete_many(filter).run()?.deleted_count)
    }

    fn delete_expired(&self, now: DateTime<Utc>) -> Result<u64> {
        // Comparing with a number leaves out the null of memories that last.
        let filter = doc! { "expires_at": { "$lte": now.timestamp_micros() } };
        Ok(self.records.delete_many(filter).run()?.deleted_count)
    }

    fn unembedded(&self) -> Result<Vec<Unembedded>> {
        let now = Utc::now().timestamp_micros();
        let filter = doc! { "embedding": null, "expires_at": { "$not": { "$lte": now } } };
        let projection = doc! { "user_id": 1, "agent_id": 1, "text": 1 };
        let found = self.records.find(filter).projection(projection).run()?;
        found
            .map(|document| {
                let document = document?;
                let text = |name| {
                    Ok::<_, Error>(document.get_str(name).map_err(Error::storage)?.to_owned())
                };
                let agent_id = optional_text(&document, "agent_id");
                let scope = Scope { user_id: text("user_id")?, agent_id, space: None };
                Ok(Unembedded { id: text("_id")?, scope, text: text("text")? })
            })
            .collect()
    }

    fn register_embedding(&self, model: &EmbeddingModel) -> Result<EmbeddingModel> {
        let ours =
            doc! { "_id": 1, "name": &model.name, "dimensions": i64::from(model.dimensions) };
        match self.embedding.insert_one(ours).run() {
            Err(error) if !is_duplicate(&error) => return Err(error.into()),
            _ => {}
        }
        let saved = self
            .embedding
            .find_one(doc! { "_id": 1 })
            .run()?
            .ok_or_else(|| Error::storage("the embedding model was not saved"))?;
        let dimensions = saved.get_i64("dimensions").map_err(Error::storage)?;
        Ok(EmbeddingModel {
            name: optional_text(&saved, "name"),
            dimensions: u32::try_from(dimensions).map_err(Error::storage)?,
        })
    }

    fn search(
        &self,
        scope: &Scope,
        query: &str,
        embedding: Option<&[f32]>,
        limit: usize,
    ) -> Result<Vec<SearchResult>> {
        self.search_at(scope, query, embedding, limit, None)
    }

    fn search_as_of(
        &self,
        scope: &Scope,
        query: &str,
        embedding: Option<&[f32]>,
        limit: usize,
        as_of: DateTime<Utc>,
    ) -> Result<Vec<SearchResult>> {
        self.search_at(scope, query, embedding, limit, Some(as_of))
    }
}

impl From<mongodb::error::Error> for Error {
    fn from(error: mongodb::error::Error) -> Self {
        Self::storage(error)
    }
}

fn has_code(error: &mongodb::error::Error, code: i32) -> bool {
    matches!(error.kind.as_ref(), ErrorKind::Command(error) if error.code == code)
}

fn is_duplicate(error: &mongodb::error::Error) -> bool {
    matches!(
        error.kind.as_ref(),
        ErrorKind::Write(WriteFailure::WriteError(error)) if error.code == DUPLICATE_KEY
    )
}

/// The same memories as visible, in the form that the index for searches has.
fn all_in_scope(scope: &Scope) -> Document {
    doc! { "user_id": &scope.user_id, "scope": { "$in": index::scope_keys(scope, index::SCOPE) }, "found_until": not_expired() }
}

fn in_scope(scope: &Scope) -> Document {
    let mut agents = vec![Bson::Null];
    agents.extend(scope.agent_id.clone().map(Bson::String));
    doc! { "user_id": &scope.user_id, "agent_id": { "$in": agents } }
}

/// The memories in scope that have not expired. A missing field counts as null.
fn visible(scope: &Scope) -> Document {
    let mut filter = in_scope(scope);
    let now = Utc::now().timestamp_micros();
    filter.insert("$or", vec![doc! { "expires_at": null }, doc! { "expires_at": { "$gt": now } }]);
    filter
}

/// An index cannot answer a question about null, so searches use the second field.
fn expiry_fields(expires_at: Option<DateTime<Utc>>) -> Document {
    let micros = micros(expires_at);
    doc! { "expires_at": micros, "found_until": micros.unwrap_or(i64::MAX) }
}

/// Memories that have not expired, for "found_until".
fn not_expired() -> Document {
    doc! { "$gt": Utc::now().timestamp_micros() }
}

/// The fields for searches. They depend on the text and the embedding.
fn index_fields(record: &Record) -> Document {
    let Entry { scope, words, word_count, sketch } = Entry::new(record);
    let words =
        words.into_iter().map(|(key, count)| doc! { "key": key, "count": i64::from(count) });
    doc! {
        "scope": scope,
        "words": words.collect::<Vec<_>>(),
        "word_count": i64::from(word_count),
        "sketch": sketch.map(|bytes| Binary { subtype: BinarySubtype::Generic, bytes }),
    }
}

/// The fields that can differ between versions of one memory.
fn version_fields(record: &Record) -> Result<Document> {
    let embedding = record
        .embedding
        .as_deref()
        .map(|embedding| Binary { subtype: BinarySubtype::Generic, bytes: pack(embedding) });
    Ok(doc! {
        "text": &record.text,
        "source": &record.source,
        "metadata": serde_json::to_string(&record.metadata).map_err(Error::storage)?,
        "embedding": embedding,
        "updated_at": record.updated_at.timestamp_micros(),
        "version": record.version,
        "valid_from": record.valid_from.timestamp_micros(),
        "valid_to": micros(record.valid_to),
    })
}

fn to_record(document: &Document) -> Result<Record> {
    let expires_at = optional_time(document, "expires_at")?;
    Ok(Record { expires_at, ..to_version(document, &owner(document)?)? })
}

/// Reads what is the same in every version of a memory.
fn owner(document: &Document) -> Result<Record> {
    Ok(Record {
        id: text(document, "_id")?,
        user_id: text(document, "user_id")?,
        agent_id: optional_text(document, "agent_id"),
        created_at: time(document, "created_at")?,
        // The rest is filled in from the version.
        text: String::new(),
        source: None,
        updated_at: DateTime::default(),
        metadata: Metadata::new(),
        embedding: None,
        version: 0,
        valid_from: DateTime::default(),
        valid_to: None,
        expires_at: None,
    })
}

/// Reads one version of the memory that `owner` belongs to.
fn to_version(document: &Document, owner: &Record) -> Result<Record> {
    Ok(Record {
        id: owner.id.clone(),
        user_id: owner.user_id.clone(),
        agent_id: owner.agent_id.clone(),
        created_at: owner.created_at,
        text: text(document, "text")?,
        source: optional_text(document, "source"),
        updated_at: time(document, "updated_at")?,
        metadata: serde_json::from_str(&text(document, "metadata")?).map_err(Error::storage)?,
        embedding: document.get_binary_generic("embedding").ok().map(|bytes| unpack(bytes)),
        version: document.get_i32("version").map_err(Error::storage)?,
        valid_from: time(document, "valid_from")?,
        valid_to: optional_time(document, "valid_to")?,
        expires_at: None,
    })
}

fn optional_text(document: &Document, name: &str) -> Option<String> {
    document.get_str(name).ok().map(str::to_owned)
}

fn text(document: &Document, name: &str) -> Result<String> {
    optional_text(document, name).ok_or_else(|| unreadable(name))
}

fn time(document: &Document, name: &str) -> Result<DateTime<Utc>> {
    let micros = document.get_i64(name).map_err(Error::storage)?;
    DateTime::from_timestamp_micros(micros).ok_or_else(|| unreadable(name))
}

fn optional_time(document: &Document, name: &str) -> Result<Option<DateTime<Utc>>> {
    match document.get(name) {
        None | Some(Bson::Null) => Ok(None),
        Some(_) => time(document, name).map(Some),
    }
}

fn micros(time: Option<DateTime<Utc>>) -> Option<i64> {
    time.map(|time| time.timestamp_micros())
}

fn unreadable(name: &str) -> Error {
    Error::storage(format!("a saved memory has no readable {name}"))
}
