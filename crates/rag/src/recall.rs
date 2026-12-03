//! Retrieval check: recall of the gold supporting paragraphs in the top-k, before any LLM.
//!
//! For each question, dense retrieval under four index variants:
//! - `paper`: the MeMo paper's baseline index: memory corpus with its duplicates
//!   (one entry per question position), passages embedded as text only;
//! - `paper-dedup`: same embeddings, each paragraph once;
//! - `memory`: our main index: memory corpus, "title\ntext" embeddings;
//! - `full`: all 11,655 paragraphs, "title\ntext" embeddings.
//!
//! recall@k = share of a question's supporting paragraphs found in its top-k, averaged over
//! questions. `dup slots@k` = how many of the k results repeat a paragraph already ranked
//! higher: context wasted on copies (only the `paper` index has any).

use std::collections::HashSet;
use std::path::Path;

use anyhow::{Context, Result};
use futures::{StreamExt, TryStreamExt};
use pgvector::Vector;
use serde::Deserialize;
use sqlx::PgPool;

use crate::embed::{Embedder, query_text};

#[derive(Deserialize)]
struct Question {
    question: String,
    supporting: Vec<String>,
}

const VARIANTS: [(&str, &str); 4] = [
    (
        "paper",
        "SELECT pi.passage_id FROM paper_index pi JOIN passages p ON p.id = pi.passage_id
         ORDER BY p.embedding_text_only <=> $1, pi.entry_id LIMIT $2",
    ),
    (
        "paper-dedup",
        "SELECT id FROM passages WHERE in_memory ORDER BY embedding_text_only <=> $1, id LIMIT $2",
    ),
    (
        "memory",
        "SELECT id FROM passages WHERE in_memory ORDER BY embedding <=> $1, id LIMIT $2",
    ),
    (
        "full",
        "SELECT id FROM passages ORDER BY embedding <=> $1, id LIMIT $2",
    ),
];

pub async fn run(
    pool: &PgPool,
    embedder: &Embedder,
    data_dir: &Path,
    n: usize,
    ks: &[usize],
    instruction: &str,
) -> Result<()> {
    let raw = std::fs::read_to_string(data_dir.join("questions.jsonl"))
        .context("read questions.jsonl")?;
    let questions: Vec<Question> = raw
        .lines()
        .take(n)
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let kmax = *ks.iter().max().unwrap_or(&9);
    println!(
        "{} questions, dense retrieval with {}",
        questions.len(),
        embedder.model()
    );

    // per question, per variant: ranked passage ids (top kmax)
    let ranked: Vec<Vec<Vec<String>>> =
        futures::stream::iter(questions.chunks(16).map(|chunk| async move {
            let inputs: Vec<String> = chunk
                .iter()
                .map(|q| query_text(instruction, &q.question))
                .collect();
            let vecs = embedder.embed(&inputs).await?;
            let mut out = Vec::with_capacity(chunk.len());
            for v in vecs {
                let v = Vector::from(v);
                let mut per_variant = Vec::with_capacity(VARIANTS.len());
                for (_, sql) in VARIANTS {
                    let ids: Vec<(String,)> = sqlx::query_as(sql)
                        .bind(&v)
                        .bind(kmax as i64)
                        .fetch_all(pool)
                        .await?;
                    per_variant.push(ids.into_iter().map(|(id,)| id).collect());
                }
                out.push(per_variant);
            }
            Ok::<_, anyhow::Error>(out)
        }))
        .buffered(4)
        .try_collect::<Vec<_>>()
        .await?
        .into_iter()
        .flatten()
        .collect();

    let header = |what: &str| {
        print!("\n{what:12}");
        for k in ks {
            print!("  @{k:<7}");
        }
        println!();
    };

    header("recall");
    for (vi, (name, _)) in VARIANTS.iter().enumerate() {
        print!("{name:12}");
        for &k in ks {
            let r = mean(
                questions
                    .iter()
                    .zip(&ranked)
                    .map(|(q, rk)| recall(&rk[vi], &q.supporting, k)),
            );
            print!("  {:>7.1}%", 100.0 * r);
        }
        println!();
    }

    header("dup slots");
    for (vi, (name, _)) in VARIANTS.iter().enumerate() {
        print!("{name:12}");
        for &k in ks {
            print!(
                "  {:>8.2}",
                mean(ranked.iter().map(|rk| dup_slots(&rk[vi], k) as f64))
            );
        }
        println!();
    }
    Ok(())
}

fn mean(xs: impl Iterator<Item = f64>) -> f64 {
    let (sum, n) = xs.fold((0.0, 0usize), |(s, n), x| (s + x, n + 1));
    if n == 0 { 0.0 } else { sum / n as f64 }
}

/// Share of the supporting paragraphs found in the top-k.
fn recall(ranked: &[String], supporting: &[String], k: usize) -> f64 {
    let top: HashSet<&String> = ranked.iter().take(k).collect();
    supporting.iter().filter(|s| top.contains(s)).count() as f64 / supporting.len() as f64
}

/// Results in the top-k that repeat a paragraph already ranked higher.
fn dup_slots(ranked: &[String], k: usize) -> usize {
    let top = &ranked[..k.min(ranked.len())];
    top.len() - top.iter().collect::<HashSet<_>>().len()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn recall_counts_supporting_in_top_k() {
        let ranked = ids(&["a", "x", "b", "y"]);
        assert_eq!(recall(&ranked, &ids(&["a", "b"]), 2), 0.5);
        assert_eq!(recall(&ranked, &ids(&["a", "b"]), 3), 1.0);
    }

    #[test]
    fn duplicates_waste_slots() {
        let ranked = ids(&["a", "a", "b", "a", "c"]);
        assert_eq!(dup_slots(&ranked, 2), 1);
        assert_eq!(dup_slots(&ranked, 5), 2);
        assert_eq!(dup_slots(&ranked, 10), 2);
        // a duplicate takes the slot a supporting paragraph could have used
        assert_eq!(recall(&ranked, &ids(&["a", "c"]), 3), 0.5);
    }
}
