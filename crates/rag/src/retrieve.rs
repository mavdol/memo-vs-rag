//! Retrieval: dense (exact cosine search in pgvector), full-text (Postgres), and their
//! fusion. Reranking is in `rerank.rs`.

use std::collections::HashMap;

use anyhow::Result;
use clap::ValueEnum;
use pgvector::Vector;
use sqlx::PgPool;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Index {
    /// The MeMo paper's baseline index: memory corpus with its duplicates (one entry per
    /// question position), passages embedded as text only.
    Paper,
    /// Same embeddings, each paragraph once.
    PaperDedup,
    /// Our main index: memory corpus, "title\ntext" embeddings.
    Memory,
    /// All 11,655 paragraphs, "title\ntext" embeddings.
    Full,
}

impl Index {
    pub fn name(self) -> &'static str {
        match self {
            Index::Paper => "paper",
            Index::PaperDedup => "paper-dedup",
            Index::Memory => "memory",
            Index::Full => "full",
        }
    }

    /// Ties are broken by ID so results are deterministic.
    fn dense_sql(self) -> &'static str {
        match self {
            Index::Paper => {
                "SELECT p.id, p.title, p.text FROM paper_index pi JOIN passages p ON p.id = pi.passage_id
                 ORDER BY p.embedding_text_only <=> $1, pi.entry_id LIMIT $2"
            }
            Index::PaperDedup => {
                "SELECT id, title, text FROM passages WHERE in_memory
                 ORDER BY embedding_text_only <=> $1, id LIMIT $2"
            }
            Index::Memory => {
                "SELECT id, title, text FROM passages WHERE in_memory
                 ORDER BY embedding <=> $1, id LIMIT $2"
            }
            Index::Full => {
                "SELECT id, title, text FROM passages ORDER BY embedding <=> $1, id LIMIT $2"
            }
        }
    }

    /// Whether full-text search covers only the memory corpus. Only for `memory` / `full`.
    fn memory_only(self) -> bool {
        !matches!(self, Index::Full)
    }
}

#[derive(Clone)]
pub struct Hit {
    pub id: String,
    pub title: String,
    pub text: String,
}

impl Hit {
    /// How a passage is shown to the reranker and to the executive in our RAG.
    pub fn title_and_text(&self) -> String {
        format!("{}\n{}", self.title, self.text)
    }
}

fn hits(rows: Vec<(String, String, String)>) -> Vec<Hit> {
    rows.into_iter()
        .map(|(id, title, text)| Hit { id, title, text })
        .collect()
}

/// Top-k passages for a query vector, best first. The `paper` index can return the same
/// paragraph several times, as the paper's index did.
pub async fn dense(pool: &PgPool, index: Index, query: &Vector, k: usize) -> Result<Vec<Hit>> {
    let rows = sqlx::query_as(index.dense_sql())
        .bind(query)
        .bind(k as i64)
        .fetch_all(pool)
        .await?;
    Ok(hits(rows))
}

/// Top-k passages by full-text search, best first.
///
/// The question's words are OR-ed (a multi-hop question rarely has all its words in one
/// passage: AND-ing them finds almost nothing) and ranked by `ts_rank` normalised by
/// passage length. Measured on 200 questions, memory corpus, recall@20: AND 0.2 %,
/// OR + ts_rank_cd 50.7 %, OR + ts_rank 60.9 %, OR + ts_rank normalised 61.1 % (chosen).
pub async fn fulltext(pool: &PgPool, index: Index, question: &str, k: usize) -> Result<Vec<Hit>> {
    let rows = sqlx::query_as(
        "SELECT p.id, p.title, p.text
         FROM passages p, (SELECT replace(plainto_tsquery('english', $1)::text, '&', '|')::tsquery AS q) t
         WHERE (p.in_memory OR NOT $3) AND p.tsv @@ t.q
         ORDER BY ts_rank(p.tsv, t.q, 1) DESC, p.id
         LIMIT $2",
    )
    .bind(question)
    .bind(k as i64)
    .bind(index.memory_only())
    .fetch_all(pool)
    .await?;
    Ok(hits(rows))
}

/// Reciprocal rank fusion: each list adds 1 / (k + rank) to a passage's score (rank from 1).
/// Rewards passages ranked well by several retrievers without comparing their raw scores.
/// Returns passage ids by decreasing score, ties broken by id.
pub fn rrf(lists: &[Vec<String>], k: f64) -> Vec<(String, f64)> {
    let mut score: HashMap<&str, f64> = HashMap::new();
    for list in lists {
        for (rank, id) in list.iter().enumerate() {
            *score.entry(id).or_default() += 1.0 / (k + rank as f64 + 1.0);
        }
    }
    let mut out: Vec<(String, f64)> = score
        .into_iter()
        .map(|(id, s)| (id.to_owned(), s))
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

/// The usual RRF constant (Cormack et al., 2009).
pub const RRF_K: f64 = 60.0;

/// Hybrid retrieval: dense and full-text top-`pool_size` each, fused by RRF, top-k.
/// Only for the `memory` and `full` indexes.
pub async fn hybrid(
    pool: &PgPool,
    index: Index,
    query: &Vector,
    question: &str,
    pool_size: usize,
    k: usize,
) -> Result<Vec<Hit>> {
    let (d, f) = tokio::try_join!(
        dense(pool, index, query, pool_size),
        fulltext(pool, index, question, pool_size)
    )?;
    let by_id: HashMap<String, Hit> = d
        .iter()
        .chain(&f)
        .map(|h| (h.id.clone(), h.clone()))
        .collect();
    let ids = |hs: &[Hit]| hs.iter().map(|h| h.id.clone()).collect::<Vec<_>>();
    Ok(rrf(&[ids(&d), ids(&f)], RRF_K)
        .into_iter()
        .take(k)
        .map(|(id, _)| by_id[&id].clone())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn rrf_rewards_agreement() {
        // "b" is 2nd in both lists: beats "a" (1st in one list only) and "c".
        let fused = rrf(&[ids(&["a", "b", "c"]), ids(&["b", "d"])], 60.0);
        let order: Vec<&str> = fused.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(order, ["b", "a", "d", "c"]);
        assert!((fused[0].1 - (1.0 / 62.0 + 1.0 / 61.0)).abs() < 1e-12);
    }

    #[test]
    fn rrf_ties_are_deterministic() {
        let fused = rrf(&[ids(&["z"]), ids(&["a"])], 60.0);
        assert_eq!(fused[0].0, "a");
        assert_eq!(fused[1].0, "z");
    }

    #[test]
    fn rrf_empty() {
        assert!(rrf(&[vec![], vec![]], 60.0).is_empty());
    }
}
