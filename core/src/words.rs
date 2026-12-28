//! Splits text into the words that searches compare.
//!
//! **Forms of a word.** Words are cut down to a stem, so "dogs" finds "dog". The
//! alphabet decides which language's rules apply. All words in Latin letters get the
//! English ones: guessing the language of a few words often goes wrong, and then a
//! query and a memory would be cut differently.
//!
//! **Text without spaces.** Chinese, Japanese and Thai don't mark where a word ends,
//! and Korean attaches endings to its words. There, each character and each pair of
//! neighbours counts as a word. On public test questions this found as much as
//! splitting with a dictionary, and it has no dictionary to keep up to date.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use rust_stemmers::{Algorithm, Stemmer};
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

/// Goes up whenever the functions here give another result for some text. Databases
/// keep the results, and index a memory again when they have it from other rules.
///
/// To raise it, also change `INDEXED` and `SCOPE` in stores/index.rs, and add an
/// upgrade that rebuilds the index on `INDEXED` to each store that has upgrades.
/// An update of rust-stemmers can be a reason to: see the test below.
pub const WORD_RULES: u8 = 2;

static STOPWORDS: LazyLock<HashSet<&str>> = LazyLock::new(|| {
    "a an and are as at be been by can could did do does for from had has \
    have how i in is it its me my of on or our she he should so that the their them they this to \
    us was we were what when where which who whom why will with would you your"
        .split_whitespace()
        .collect()
});

/// English words that change more than their ending. Those that are more often a word
/// of their own, such as "left" and "rose", are not here.
static IRREGULAR: LazyLock<HashMap<&str, &str>> = LazyLock::new(|| {
    "ate:eat bought:buy broken:break broke:break brought:bring built:build \
    came:come caught:catch children:child chosen:choose chose:choose drank:drink driven:drive \
    drove:drive drunk:drink eaten:eat feet:foot flew:fly flown:fly forgot:forget \
    forgotten:forget fought:fight gave:give geese:goose given:give gone:go gotten:get got:get \
    grew:grow grown:grow heard:hear held:hold kept:keep knew:know knives:knife known:know \
    lent:lend lost:lose made:make men:man met:meet mice:mouse paid:pay people:person ran:run \
    ridden:ride rode:ride said:say sang:sing sent:send slept:sleep sold:sell spent:spend \
    spoke:speak spoken:speak stolen:steal stole:steal sung:sing swam:swim swum:swim taken:take \
    taught:teach teeth:tooth thought:think threw:throw thrown:throw told:tell took:take \
    understood:understand went:go wives:wife women:woman wore:wear worn:wear written:write \
    wrote:write"
        .split_whitespace()
        .filter_map(|pair| pair.split_once(':'))
        .collect()
});

/// The words of a query that are worth looking for, each once.
pub fn query_words(query: &str) -> Vec<String> {
    let mut found = tokenize(query);
    let worthwhile = |word: &Word| !word.is_part && !STOPWORDS.contains(word.text.as_str());
    if found.iter().any(worthwhile) {
        found.retain(worthwhile);
    }
    let mut words: Vec<_> = found.into_iter().map(|word| stem(word.text)).collect();
    // A fixed order, so that floating point sums are the same on every run.
    words.sort();
    words.dedup();
    words
}

/// How often each word occurs in a text, and how many words it has in all.
pub fn count_words(text: &str) -> (HashMap<String, u32>, u32) {
    let mut counts = HashMap::new();
    let mut total = 0;
    for word in tokenize(text) {
        *counts.entry(stem(word.text)).or_default() += 1;
        total += 1;
    }
    (counts, total)
}

struct Word {
    text: String,
    /// One character of several that belong together. Alone it says little, unless
    /// it is a Chinese character.
    is_part: bool,
}

/// Splits into lowercase words. Combining marks stay, so Indic words stay whole.
fn tokenize(text: &str) -> Vec<Word> {
    let folded = text.nfkc().collect::<String>().to_lowercase();
    let mut words = Vec::new();
    for run in folded.split(|c: char| !c.is_alphanumeric() && !is_combining_mark(c)) {
        // "pizza를" and "3月" are two words.
        let mut rest = run;
        while let Some(first) = rest.chars().next() {
            let script = Script::of(first);
            let other = |c: char| !is_combining_mark(c) && Script::of(c) != script;
            let end = rest.find(other).unwrap_or(rest.len());
            let (same, after) = rest.split_at(end);
            if script == Script::Spaced {
                words.push(Word { text: same.to_owned(), is_part: false });
            } else {
                split_into_pairs(same, &mut words);
            }
            rest = after;
        }
    }
    words
}

#[derive(PartialEq)]
enum Script {
    /// Has spaces between words.
    Spaced,
    Korean,
    ChineseOrJapanese,
    /// Thai, Lao, Burmese and Khmer.
    SoutheastAsian,
}

impl Script {
    fn of(c: char) -> Self {
        match c {
            '\u{1100}'..='\u{11ff}' | '\u{ac00}'..='\u{d7a3}' => Self::Korean,
            '\u{3040}'..='\u{30ff}' | '\u{31f0}'..='\u{31ff}' => Self::ChineseOrJapanese,
            c if is_chinese(c) => Self::ChineseOrJapanese,
            '\u{e00}'..='\u{eff}' | '\u{1000}'..='\u{109f}' | '\u{1780}'..='\u{17ff}' => {
                Self::SoutheastAsian
            }
            _ => Self::Spaced,
        }
    }
}

fn is_chinese(c: char) -> bool {
    matches!(c, '々' | '〇' | '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}'
        | '\u{f900}'..='\u{faff}' | '\u{20000}'..='\u{3ffff}')
}

fn split_into_pairs(text: &str, words: &mut Vec<Word>) {
    // Where each character starts, with its marks and vowels.
    let mut starts = Vec::new();
    let mut vowel_first = false;
    for (at, c) in text.char_indices() {
        // Thai and Lao write some vowels before their consonant and some after.
        let follows = is_combining_mark(c)
            || matches!(c, 'ะ' | 'า' | 'ำ' | 'ๅ' | '\u{eb0}' | '\u{eb2}' | '\u{eb3}');
        if at == 0 || !(follows || vowel_first) {
            starts.push(at);
        }
        vowel_first = matches!(c, 'เ'..='ไ' | '\u{ec0}'..='\u{ec4}');
    }
    let count = starts.len();
    starts.push(text.len());
    for at in starts.windows(2) {
        let character = &text[at[0]..at[1]];
        let is_part = count > 1 && !character.starts_with(is_chinese);
        words.push(Word { text: character.to_owned(), is_part });
    }
    for at in starts.windows(3) {
        words.push(Word { text: text[at[0]..at[2]].to_owned(), is_part: false });
    }
}

/// Cuts a word down to what its forms have in common.
fn stem(word: String) -> String {
    let language = match word.chars().next() {
        Some('a'..='z' | 'ß'..='ɏ') => Algorithm::English,
        Some('\u{370}'..='\u{3ff}' | '\u{1f00}'..='\u{1fff}') => Algorithm::Greek,
        Some('\u{400}'..='\u{52f}') => Algorithm::Russian,
        Some('\u{530}'..='\u{58f}') => Algorithm::Armenian,
        Some('\u{600}'..='\u{6ff}') => Algorithm::Arabic,
        Some('\u{900}'..='\u{97f}') => Algorithm::Hindi,
        Some('\u{b80}'..='\u{bff}') => Algorithm::Tamil,
        _ => return word,
    };
    let regular = IRREGULAR.get(word.as_str()).copied().unwrap_or(&word);
    Stemmer::create(language).stem(regular).into_owned()
}

#[cfg(test)]
mod tests {
    use super::{WORD_RULES, count_words, query_words};

    /// The words of a text in alphabetical order.
    fn words(text: &str) -> Vec<String> {
        let mut words: Vec<_> = count_words(text).0.into_keys().collect();
        words.sort();
        words
    }

    /// If this fails, databases hold words that searches no longer look for. Undo the
    /// change that caused it, or raise WORD_RULES as its comment says.
    #[test]
    fn words_stay_the_same_until_the_rules_get_a_new_number() {
        assert_eq!(WORD_RULES, 2);
        for (text, expected) in [
            ("Hi, REX-2!", "2 hi rex"),
            ("The dogs' beds, my dog's bed", "bed dog my s the"),
            ("allergies allergy allergic", "allerg allergi"),
            ("running ran runs run", "run"),
            ("bought buying buys children child's", "buy child s"),
            ("He left the ground", "ground he left the"),
            ("perros gatos cafés", "café gato perro"),
            ("кошки кошка кошку", "кошк"),
            ("الكتاب كتاب", "كتاب"),
            ("σκύλος σκύλοι", "σκυλ"),
            ("लड़के लड़का", "लड़क"),
            ("తెలుగు పాటలు", "తెలుగు పాటలు"),
            ("我养猫", "养 养猫 我 我养 猫"),
            ("ﾈｺが3匹", "3 が コ コが ネ ネコ 匹"),
            ("개를 pizza를", "pizza 개 개를 를"),
            ("หมาไทย", "มา ย ห หมา มาไท ไท ไทย"),
            (" ?! ", ""),
        ] {
            let mut expected: Vec<_> = expected.split_whitespace().collect();
            expected.sort_unstable();
            assert_eq!(words(text), expected, "{text}");
        }
    }

    #[test]
    fn queries_leave_out_words_that_say_little() {
        assert_eq!(query_words("What are my dogs called?"), ["call", "dog"]);
        assert_eq!(query_words("Who are they?"), ["are", "they", "who"]);
        assert_eq!(query_words("ネコ"), ["ネコ"]);
        assert_eq!(query_words("猫が"), ["猫", "猫が"]);
        assert_eq!(query_words("内 개 이름"), ["内", "개", "이름"]);
        assert_eq!(query_words("ชา"), ["ชา"]);
    }

    #[test]
    fn counts_every_word() {
        let (counts, total) = count_words("A dog, two dogs");
        assert_eq!((counts["dog"], total), (2, 4));
        assert_eq!(count_words("好好").1, 3);
    }
}
