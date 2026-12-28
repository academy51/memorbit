//! Search by meaning without a model of your own: a small embedding model that runs
//! in this process.
//!
//! The model is bekko-static-embedding-v1 (MIT licence, 40 languages) in its version
//! with 256 numbers. It has one vector for each of 200,000 pieces of words, and the
//! embedding of a text is the average of those of its pieces. So it needs no machine
//! learning library, and embeds thousands of texts per second on one processor core.
//!
//! It is downloaded once, because it is several times larger than the rest of
//! memorbit. No text ever leaves this process.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;
use std::{env, process};

use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;
use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};

use crate::BoxError;

/// What a store remembers its embeddings by.
pub(crate) const NAME: &str = "bekko-static-embedding-v1-256";

const SOURCE: &str = "https://huggingface.co/hotchpotch/bekko-static-embedding-v1/resolve/\
                      c18167b8f244c1bc6de21ce9b710bac8a29c4615";
const FOLDER_VARIABLE: &str = "MEMORBIT_MODELS";

struct Remote {
    path: &'static str,
    /// Its name on this computer.
    name: &'static str,
    bytes: u64,
    sha256: &'static str,
}

const WEIGHTS: Remote = Remote {
    path: "onnx/model_int8_dim256.onnx",
    name: "weights.onnx",
    bytes: 52_000_965,
    sha256: "b79091ffcc23d499ea0dcc52d6d08e4aecccd1ca8b866d5c02e1f5c082d23158",
};
const TOKENIZER: Remote = Remote {
    path: "tokenizer.json",
    name: "tokenizer.json",
    bytes: 5_104_874,
    sha256: "308823060352e35bf9fff6b42ef343f31cc68fa800e284568cc44e9cc0f70a73",
};

const DIMENSIONS: usize = 256;
const PIECES: usize = 200_000;
// Where the two tables are in the weights, which are always the exact same file: the
// vector of each piece, as whole numbers, and what to multiply each vector by.
const VECTORS: Range<usize> = 725..725 + PIECES * DIMENSIONS;
const SCALES: Range<usize> = 51_200_753..51_200_753 + PIECES * 4;

/// Downloads the local embedding model, 57 MB, unless it is already there. Returns its
/// folder.
///
/// [`Memory::with_local_embedder`](crate::Memory::with_local_embedder) does this when
/// it first needs the model. Call it yourself to do that ahead of time, for example
/// while building a container image.
///
/// The folder is in the user's cache folder. To choose another, set the environment
/// variable `MEMORBIT_MODELS`. A copy of the folder works on any computer.
pub fn download_model() -> crate::Result<PathBuf> {
    let folder = folder().map_err(crate::Error::Embedder)?;
    fetch(&folder).map_err(crate::Error::Embedder)?;
    Ok(folder)
}

/// Embeds a text with the local model, which all memories in this process share.
pub(crate) fn embed(text: &str) -> Result<Vec<f32>, BoxError> {
    static MODEL: Mutex<Option<Arc<Model>>> = Mutex::new(None);
    let model = {
        // Others wait here while the first one downloads and loads it.
        let mut model = MODEL.lock().unwrap_or_else(PoisonError::into_inner);
        match &*model {
            Some(model) => model.clone(),
            None => {
                let folder = folder()?;
                fetch(&folder)?;
                model.insert(Arc::new(Model::load(&folder)?)).clone()
            }
        }
    };
    Ok(model.embed(text))
}

fn folder() -> Result<PathBuf, BoxError> {
    let variable = |name| env::var_os(name).filter(|value| !value.is_empty()).map(PathBuf::from);
    let base = variable(FOLDER_VARIABLE).or_else(|| {
        let cache = if cfg!(windows) {
            variable("LOCALAPPDATA")
        } else if cfg!(target_os = "macos") {
            env::home_dir().map(|home| home.join("Library/Caches"))
        } else {
            variable("XDG_CACHE_HOME").or_else(|| env::home_dir().map(|home| home.join(".cache")))
        };
        cache.map(|cache| cache.join("memorbit"))
    });
    let base = base.ok_or_else(|| {
        format!("there is no home folder to keep the embedding model in, so set {FOLDER_VARIABLE}")
    })?;
    Ok(base.join(NAME))
}

fn fetch(folder: &Path) -> Result<(), BoxError> {
    for file in [&WEIGHTS, &TOKENIZER] {
        let path = folder.join(file.name);
        // It got its name only after its contents were checked.
        if fs::metadata(&path).is_ok_and(|found| found.len() == file.bytes) {
            continue;
        }
        download(file, &path).map_err(|error| {
            format!(
                "could not download the local embedding model from huggingface.co: {error}. \
                 Without internet access, copy the folder {} from a computer that has it",
                folder.display()
            )
        })?;
    }
    Ok(())
}

fn download(file: &Remote, path: &Path) -> Result<(), BoxError> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::NativeTls)
                .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                .build(),
        )
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .timeout_recv_body(Some(Duration::from_secs(1800)))
        .build()
        .into();
    let mut answer = agent.get(format!("{SOURCE}/{}", file.path)).call()?;
    let mut body = answer.body_mut().as_reader().take(file.bytes + 1);

    let folder = path.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(folder)?;
    // Another process may be downloading it too.
    let partial = path.with_extension(format!("{}.part", process::id()));
    let result = save(&mut body, &partial, file).and_then(|()| Ok(fs::rename(&partial, path)?));
    if result.is_err() {
        fs::remove_file(&partial).ok();
    }
    result
}

fn save(from: &mut impl Read, to: &Path, expected: &Remote) -> Result<(), BoxError> {
    let mut to = File::create(to)?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0; 1 << 16];
    loop {
        let count = match from.read(&mut buffer) {
            Ok(0) => break,
            Ok(count) => count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error.into()),
        };
        hash.update(&buffer[..count]);
        to.write_all(&buffer[..count])?;
    }
    to.sync_all()?;
    let found: String = hash.finalize().iter().map(|byte| format!("{byte:02x}")).collect();
    if found != expected.sha256 {
        return Err(format!("{} arrived damaged or was replaced", expected.path).into());
    }
    Ok(())
}

struct Model {
    weights: Vec<u8>,
    pieces: Pieces,
}

impl Model {
    fn load(folder: &Path) -> Result<Self, BoxError> {
        let weights = fs::read(folder.join(WEIGHTS.name))?;
        let pieces = Pieces::read(&fs::read(folder.join(TOKENIZER.name))?)?;
        if weights.len() as u64 != WEIGHTS.bytes || pieces.count() != PIECES {
            return Err(
                format!("the files in {} are damaged, so delete it", folder.display()).into()
            );
        }
        Ok(Self { weights, pieces })
    }

    /// The average of the vectors of all pieces, scaled to length 1. A text without
    /// any piece, such as one of spaces, gets zeros, which are like no other text.
    fn embed(&self, text: &str) -> Vec<f32> {
        let (vectors, scales) = (&self.weights[VECTORS], &self.weights[SCALES]);
        let scales = scales.as_chunks::<4>().0;
        let vectors = vectors.as_chunks::<DIMENSIONS>().0;
        let mut sum = [0.0_f32; DIMENSIONS];
        for piece in self.pieces.split(text) {
            let scale = f32::from_le_bytes(scales[piece]);
            for (sum, &value) in sum.iter_mut().zip(&vectors[piece]) {
                *sum += scale * f32::from(value.cast_signed());
            }
        }
        let length = sum.iter().map(|value| value * value).sum::<f32>().sqrt();
        sum.iter().map(|value| if length > 0.0 { value / length } else { 0.0 }).collect()
    }
}

/// The pieces of words that the model knows, and their numbers.
struct Pieces {
    /// Those that a word can start with.
    first: HashMap<Box<str>, usize>,
    /// Those that go on with a word.
    next: HashMap<Box<str>, usize>,
    /// In bytes.
    longest: usize,
    unknown: usize,
}

impl Pieces {
    fn read(json: &[u8]) -> Result<Self, BoxError> {
        #[derive(serde::Deserialize)]
        struct Tokenizer {
            model: Vocabulary,
        }
        #[derive(serde::Deserialize)]
        struct Vocabulary {
            vocab: HashMap<String, usize>,
        }

        let vocabulary = serde_json::from_slice::<Tokenizer>(json)?.model.vocab;
        let unknown = *vocabulary.get("[UNK]").ok_or("the vocabulary has no unknown piece")?;
        let longest = vocabulary.keys().map(String::len).max().unwrap_or(0);
        let (mut first, mut next) = (HashMap::new(), HashMap::new());
        for (piece, number) in vocabulary {
            match piece.strip_prefix("##") {
                // "##" itself is an ordinary piece.
                Some(rest) if !rest.is_empty() => next.insert(rest.into(), number),
                _ => first.insert(piece.into(), number),
            };
        }
        Ok(Self { first, next, longest, unknown })
    }

    fn count(&self) -> usize {
        self.first.len() + self.next.len()
    }

    /// Splits a text as the model's own tokenizer does. They differ only for characters
    /// that Unicode has added since that one was written.
    fn split(&self, text: &str) -> Vec<usize> {
        let mut pieces = Vec::new();
        for word in simplify(text).split_whitespace() {
            let mut start = 0;
            for (i, mark) in word.char_indices().filter(|&(_, c)| is_punctuation(c)) {
                self.split_word(&word[start..i], &mut pieces);
                start = i + mark.len_utf8();
                self.split_word(&word[i..start], &mut pieces);
            }
            self.split_word(&word[start..], &mut pieces);
        }
        pieces
    }

    /// Takes the longest piece that fits, again and again.
    fn split_word(&self, word: &str, pieces: &mut Vec<usize>) {
        const LONGEST_WORD: usize = 100;
        if word.is_empty() {
            return;
        }
        if word.chars().count() > LONGEST_WORD {
            pieces.push(self.unknown);
            return;
        }
        let known = pieces.len();
        let mut rest = word;
        while !rest.is_empty() {
            let vocabulary = if rest.len() == word.len() { &self.first } else { &self.next };
            let longest = rest.floor_char_boundary(self.longest);
            let ends = rest[..longest].char_indices().rev().map(|(i, c)| i + c.len_utf8());
            let found =
                ends.into_iter().find_map(|end| Some((end, *vocabulary.get(&rest[..end])?)));
            let Some((end, piece)) = found else {
                pieces.truncate(known);
                pieces.push(self.unknown);
                return;
            };
            pieces.push(piece);
            rest = &rest[end..];
        }
    }
}

/// Lowercase, without accents and invisible characters, and with spaces around each
/// Chinese character.
fn simplify(text: &str) -> String {
    let mut spaced = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_whitespace() {
            spaced.push(' ');
        } else if is_chinese(c) {
            spaced.extend([' ', c, ' ']);
        } else if c != '\u{fffd}' && c.general_category_group() != GeneralCategoryGroup::Other {
            spaced.push(c);
        }
    }
    spaced
        .nfd()
        .filter(|c| c.general_category() != GeneralCategory::NonspacingMark)
        .flat_map(char::to_lowercase)
        .collect()
}

fn is_chinese(c: char) -> bool {
    matches!(u32::from(c),
        0x4e00..=0x9fff | 0x3400..=0x4dbf | 0x2_0000..=0x2_a6df | 0x2_a700..=0x2_b73f
        | 0x2_b740..=0x2_b81f | 0x2_b920..=0x2_ceaf | 0xf900..=0xfaff | 0x2_f800..=0x2_fa1f)
}

fn is_punctuation(c: char) -> bool {
    c.is_ascii_punctuation() || c.general_category_group() == GeneralCategoryGroup::Punctuation
}
