//! Dense retrieval over the index variants (exact cosine search in pgvector).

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

pub const ALL: [Index; 4] = [Index::Paper, Index::PaperDedup, Index::Memory, Index::Full];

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
    fn sql(self) -> &'static str {
        match self {
            Index::Paper => {
                "SELECT p.id, p.text FROM paper_index pi JOIN passages p ON p.id = pi.passage_id
                 ORDER BY p.embedding_text_only <=> $1, pi.entry_id LIMIT $2"
            }
            Index::PaperDedup => {
                "SELECT id, text FROM passages WHERE in_memory
                 ORDER BY embedding_text_only <=> $1, id LIMIT $2"
            }
            Index::Memory => {
                "SELECT id, text FROM passages WHERE in_memory
                 ORDER BY embedding <=> $1, id LIMIT $2"
            }
            Index::Full => "SELECT id, text FROM passages ORDER BY embedding <=> $1, id LIMIT $2",
        }
    }
}

pub struct Hit {
    pub id: String,
    pub text: String,
}

/// Top-k passages for a query vector, best first. The `paper` index can return the same
/// paragraph several times, as the paper's index did.
pub async fn dense(pool: &PgPool, index: Index, query: &Vector, k: usize) -> Result<Vec<Hit>> {
    let rows: Vec<(String, String)> = sqlx::query_as(index.sql())
        .bind(query)
        .bind(k as i64)
        .fetch_all(pool)
        .await?;
    Ok(rows
        .into_iter()
        .map(|(id, text)| Hit { id, text })
        .collect())
}
