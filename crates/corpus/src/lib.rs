//! Stable, content-derived paragraph IDs.
//!
//! An ID is `slug(title)#hash8`, where `hash8` is the first 8 hex chars of
//! SHA-256(title + "\n" + normalised text). It is computed once when the corpus
//! is built and then treated as the paragraph's identity: if a paragraph is
//! later edited (bonus b1), it keeps its ID and only its content changes.

use sha2::{Digest, Sha256};

/// Dedup key for text: lowercase, Unicode whitespace (incl. NBSP) collapsed.
pub fn normalise(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// ASCII slug: transliterated, lowercase, `[a-z0-9]` runs joined by `-`.
pub fn slug(title: &str) -> String {
    let ascii = deunicode::deunicode(title).to_lowercase();
    let mut out = String::with_capacity(ascii.len());
    for c in ascii.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c);
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        "untitled".into()
    } else {
        out
    }
}

pub fn stable_id(title: &str, text: &str) -> String {
    let mut h = Sha256::new();
    h.update(title.as_bytes());
    h.update(b"\n");
    h.update(normalise(text).as_bytes());
    let digest = h.finalize();
    let hex: String = digest[..4].iter().map(|b| format!("{b:02x}")).collect();
    format!("{}#{hex}", slug(title))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slug_is_ascii_and_clean() {
        assert_eq!(
            slug("Philippe I, Duke of Orléans"),
            "philippe-i-duke-of-orleans"
        );
        assert_eq!(slug("1979–80 Coupe de France"), "1979-80-coupe-de-france");
        assert_eq!(slug("  --  "), "untitled");
    }

    #[test]
    fn id_ignores_case_and_whitespace_variants() {
        let a = stable_id("Wilkes Land", "100°31' E to Pourquoi Pas");
        let b = stable_id("Wilkes Land", "100°31'\u{a0}E  to pourquoi pas");
        assert_eq!(a, b);
        assert!(a.starts_with("wilkes-land#") && a.len() == "wilkes-land#".len() + 8);
    }

    #[test]
    fn id_depends_on_title() {
        assert_ne!(stable_id("A", "same text"), stable_id("B", "same text"));
    }
}
