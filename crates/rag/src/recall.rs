//! Retrieval check: recall of the gold supporting paragraphs in the top-k, before any LLM.
//!
//! Variants (`--variants`):
//! - `paper`: the MeMo paper's baseline index: memory corpus with its duplicates
//!   (one entry per question position), passages embedded as text only;
//! - `paper-dedup`: same embeddings, each paragraph once;
//! - `memory`: our main index: memory corpus, "title\ntext" embeddings (dense only);
//! - `full`: all 11,655 paragraphs, "title\ntext" embeddings (dense only);
//! - `memory-fts`: full-text search only, memory corpus;
//! - `memory-hybrid` / `full-hybrid`: dense + full-text fused by reciprocal rank fusion;
//! - `memory-rerank` / `full-rerank`: the hybrid top `--candidates`, reordered by the
//!   reranker (slow: ~2.3 s per question for 50 candidates);
//! - `memory-dense-rerank` / `full-dense-rerank`: the dense top `--candidates`, reordered.
//!
//! recall@k = share of a question's supporting paragraphs found in its top-k, averaged over
//! questions. `dup slots@k` = how many of the k results repeat a paragraph already ranked
//! higher: context wasted on copies (only the `paper` index has any).

use std::collections::HashSet;
use std::path::Path;

use anyhow::{Context, Result, bail};
use futures::{StreamExt, TryStreamExt};
use pgvector::Vector;
use serde::Deserialize;
use sqlx::PgPool;

use crate::embed::{Embedder, query_text};
use crate::rerank::Reranker;
use crate::retrieve::{self, Index};

#[derive(Deserialize)]
struct Question {
    question: String,
    supporting: Vec<String>,
}

pub const DEFAULT_VARIANTS: &str =
    "paper,paper-dedup,memory,full,memory-fts,memory-hybrid,memory-rerank";

#[derive(Clone, Copy)]
enum Method {
    Dense,
    FullText,
    Hybrid,
    Rerank,
    DenseRerank,
}

#[derive(Clone, Copy)]
struct Variant {
    name: &'static str,
    index: Index,
    method: Method,
}

const VARIANTS: [Variant; 12] = [
    Variant {
        name: "paper",
        index: Index::Paper,
        method: Method::Dense,
    },
    Variant {
        name: "paper-dedup",
        index: Index::PaperDedup,
        method: Method::Dense,
    },
    Variant {
        name: "memory",
        index: Index::Memory,
        method: Method::Dense,
    },
    Variant {
        name: "full",
        index: Index::Full,
        method: Method::Dense,
    },
    Variant {
        name: "memory-fts",
        index: Index::Memory,
        method: Method::FullText,
    },
    Variant {
        name: "full-fts",
        index: Index::Full,
        method: Method::FullText,
    },
    Variant {
        name: "memory-hybrid",
        index: Index::Memory,
        method: Method::Hybrid,
    },
    Variant {
        name: "full-hybrid",
        index: Index::Full,
        method: Method::Hybrid,
    },
    Variant {
        name: "memory-rerank",
        index: Index::Memory,
        method: Method::Rerank,
    },
    Variant {
        name: "full-rerank",
        index: Index::Full,
        method: Method::Rerank,
    },
    Variant {
        name: "memory-dense-rerank",
        index: Index::Memory,
        method: Method::DenseRerank,
    },
    Variant {
        name: "full-dense-rerank",
        index: Index::Full,
        method: Method::DenseRerank,
    },
];

pub struct Options<'a> {
    pub n: usize,
    pub ks: &'a [usize],
    pub variants: &'a [String],
    /// Hybrid candidates passed to the reranker; also each retriever's pool for fusion.
    pub candidates: usize,
    pub instruction: &'a str,
}

#[allow(clippy::too_many_arguments)]
async fn ranked_ids(
    pool: &PgPool,
    reranker: Option<&Reranker>,
    v: Variant,
    vector: &Vector,
    question: &str,
    candidates: usize,
    kmax: usize,
) -> Result<Vec<String>> {
    let hits = match v.method {
        Method::Dense => retrieve::dense(pool, v.index, vector, kmax).await?,
        Method::FullText => retrieve::fulltext(pool, v.index, question, kmax).await?,
        Method::Hybrid => {
            retrieve::hybrid(pool, v.index, vector, question, candidates, kmax).await?
        }
        Method::Rerank | Method::DenseRerank => {
            let pool_hits = if matches!(v.method, Method::Rerank) {
                retrieve::hybrid(pool, v.index, vector, question, candidates, candidates).await?
            } else {
                retrieve::dense(pool, v.index, vector, candidates).await?
            };
            let reranker = reranker.context("reranker needed")?;
            reranker
                .rerank(question, pool_hits)
                .await?
                .into_iter()
                .take(kmax)
                .map(|(h, _)| h)
                .collect()
        }
    };
    Ok(hits.into_iter().map(|h| h.id).collect())
}

pub async fn run(
    pool: &PgPool,
    embedder: &Embedder,
    reranker: Option<&Reranker>,
    data_dir: &Path,
    opts: Options<'_>,
) -> Result<()> {
    let chosen: Vec<Variant> = opts
        .variants
        .iter()
        .map(|name| {
            VARIANTS
                .iter()
                .find(|v| v.name == name)
                .copied()
                .with_context(|| {
                    format!(
                        "unknown variant {name:?}; known: {}",
                        VARIANTS.map(|v| v.name).join(", ")
                    )
                })
        })
        .collect::<Result<_>>()?;
    if chosen
        .iter()
        .any(|v| matches!(v.method, Method::Rerank | Method::DenseRerank))
        && reranker.is_none()
    {
        bail!("rerank variants need the reranker (RERANKER_BASE_URL)");
    }

    let raw = std::fs::read_to_string(data_dir.join("questions.jsonl"))
        .context("read questions.jsonl")?;
    let questions: Vec<Question> = raw
        .lines()
        .take(opts.n)
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let ks = opts.ks;
    let kmax = *ks.iter().max().unwrap_or(&9);
    let served = match reranker {
        Some(r) => {
            let (file, _) = r.server_info().await?;
            format!(
                ", reranker {} ({file}) on {} hybrid candidates",
                r.model(),
                opts.candidates
            )
        }
        None => String::new(),
    };
    println!(
        "{} questions, embedder {}{served}",
        questions.len(),
        embedder.model()
    );

    // per question, per variant: ranked passage ids (top kmax)
    let chosen_ref = &chosen;
    let ranked: Vec<Vec<Vec<String>>> =
        futures::stream::iter(questions.iter().map(|q| async move {
            let v = embedder
                .embed(&[query_text(opts.instruction, &q.question)])
                .await?;
            let v = Vector::from(v.into_iter().next().context("no embedding")?);
            let mut per_variant = Vec::with_capacity(chosen_ref.len());
            for &variant in chosen_ref {
                per_variant.push(
                    ranked_ids(
                        pool,
                        reranker,
                        variant,
                        &v,
                        &q.question,
                        opts.candidates,
                        kmax,
                    )
                    .await?,
                );
            }
            Ok::<_, anyhow::Error>(per_variant)
        }))
        .buffered(4)
        .try_collect()
        .await?;

    let header = |what: &str| {
        print!("\n{what:14}");
        for k in ks {
            print!("  @{k:<7}");
        }
        println!();
    };

    header("recall");
    for (vi, variant) in chosen.iter().enumerate() {
        print!("{:14}", variant.name);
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
    for (vi, variant) in chosen.iter().enumerate() {
        print!("{:14}", variant.name);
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
