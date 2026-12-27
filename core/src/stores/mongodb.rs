use std::time::Duration;

use chrono::{DateTime, Utc};
use mongodb::IndexModel;
use mongodb::bson::spec::BinarySubtype;
use mongodb::bson::{Binary, Bson, Document, doc};
use mongodb::error::{ErrorKind, WriteFailure};
use mongodb::options::ClientOptions;
use mongodb::sync::{Client, Collection};

use super::{pack, unpack};
use crate::{Changes, EmbeddingModel, Error, Metadata, Record, Result, Revision, Scope, Store};

// One document holds a memory with its replaced versions, in "history". MongoDB
// changes one document as a single step on every kind of server, while
// transactions over several documents need a replica set.
//
// Metadata is JSON text because BSON has no numbers above 64 bits. Times are
// microseconds because BSON dates stop at milliseconds.
//
// "revision" goes up with every change, so that an update can tell whether the
// document is still the one it was worked out from.

const DUPLICATE_KEY: i32 = 11000;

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
        };
        if options.create_index {
            let keys = doc! { "user_id": 1, "agent_id": 1, "created_at": -1, "_id": -1 };
            store.records.create_index(IndexModel::builder().keys(keys).build()).run()?;
            let keys = doc! { "expires_at": 1 };
            store.records.create_index(IndexModel::builder().keys(keys).build()).run()?;
        }
        Ok(store)
    }

    fn find_current(&self, id: &str, scope: &Scope) -> Result<Option<Document>> {
        let mut filter = visible(scope);
        filter.insert("_id", id);
        Ok(self.records.find_one(filter).projection(doc! { "history": 0 }).run()?)
    }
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
            "expires_at": micros(record.expires_at),
        });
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
            .projection(doc! { "history": 0 })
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
            fields.insert("expires_at", micros(current.expires_at));
            let mut change = doc! { "$set": fields, "$inc": { "revision": 1_i64 } };
            if let Some(old) = replaced {
                change.insert("$push", doc! { "history": version_fields(&old)? });
            }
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
}

impl From<mongodb::error::Error> for Error {
    fn from(error: mongodb::error::Error) -> Self {
        Self::storage(error)
    }
}

fn is_duplicate(error: &mongodb::error::Error) -> bool {
    matches!(
        error.kind.as_ref(),
        ErrorKind::Write(WriteFailure::WriteError(error)) if error.code == DUPLICATE_KEY
    )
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
    let owner = Record {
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
    };
    let expires_at = optional_time(document, "expires_at")?;
    Ok(Record { expires_at, ..to_version(document, &owner)? })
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
