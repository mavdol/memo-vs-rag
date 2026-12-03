//! Retrieval-augmented generation baselines: indexing and (later) the RAG configurations.
//!
//!     cargo run --release -p rag -- index        # build or update the retrieval index
//!     cargo run --release -p rag -- recall       # recall of supporting paragraphs in the top-k
//!
//! Configuration comes from `.env` (see .env.example): DATABASE_URL, EMBEDDING_BASE_URL,
//! EMBEDDING_MODEL, EMBEDDING_QUERY_INSTRUCTION.

mod embed;
mod index;
mod recall;

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use sqlx::postgres::PgPoolOptions;

#[derive(Parser)]
struct Cli {
    #[arg(long, default_value = "data")]
    data_dir: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Load the corpus into Postgres and embed every passage missing a vector.
    Index {
        /// Clear and rebuild all vectors when the embedding model changed.
        #[arg(long)]
        reembed: bool,
    },
    /// Recall of the gold supporting paragraphs in the top-k, per index variant (no LLM).
    Recall {
        /// Number of questions (MeMo's order); default SUBSET_SIZE, else 1000.
        #[arg(long)]
        n: Option<usize>,
        #[arg(long, value_delimiter = ',', default_value = "2,5,9,20")]
        k: Vec<usize>,
    },
}

fn env(key: &str) -> Result<String> {
    std::env::var(key).with_context(|| format!("{key} not set (see .env.example)"))
}

#[tokio::main]
async fn main() -> Result<()> {
    // A missing .env is fine (variables may come from the shell); a malformed one is not.
    match dotenvy::dotenv() {
        Ok(_) => {}
        Err(e) if e.not_found() => {}
        Err(e) => return Err(e).context("cannot parse .env"),
    }
    let cli = Cli::parse();
    let pool = PgPoolOptions::new()
        .max_connections(8)
        .connect(&env("DATABASE_URL")?)
        .await
        .context("cannot reach Postgres: is it running? (scripts/db.sh up)")?;

    match cli.command {
        Command::Index { reembed } => {
            let embedder = embed::Embedder::from_env()?;
            let instruction = env("EMBEDDING_QUERY_INSTRUCTION")?;
            index::run(
                &pool,
                &embedder,
                index::Options {
                    data_dir: &cli.data_dir,
                    reembed,
                    query_instruction: &instruction,
                },
            )
            .await
        }
        Command::Recall { n, k } => {
            let n = match n {
                Some(n) => n,
                None => std::env::var("SUBSET_SIZE")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1000),
            };
            let embedder = embed::Embedder::from_env()?;
            recall::run(
                &pool,
                &embedder,
                &cli.data_dir,
                n,
                &k,
                &env("EMBEDDING_QUERY_INSTRUCTION")?,
            )
            .await
        }
    }
}
