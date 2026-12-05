//! Build the retrieval index in Postgres from the corpus files.
//!
//! 1. Load `corpus.jsonl` into `passages` and `paper_index.jsonl` into `paper_index`
//!    (one transaction; rows no longer in the corpus are removed).
//! 2. Check provenance: if the embedding model on the server differs from the one that
//!    built the stored vectors, refuse (or clear them with `--reembed`). Mixing vectors from
//!    two models in one index would silently corrupt retrieval.
//! 3. Embed every passage still missing a vector, in two formats: "title\ntext" (our RAG)
//!    and text only (the MeMo paper's baselines). A passage whose text changed is re-embedded.
//! 4. Record provenance in `index_meta`, including the dataset.
//!
//! One database per dataset (`dataset.rs`): step 1 deletes the passages the corpus lacks,
//! so indexing NarrativeQA into the MuSiQue database would wipe the MuSiQue index. The
//! dataset a database holds is checked before loading and before every query.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use futures::{StreamExt, TryStreamExt};
use pgvector::Vector;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use sqlx::{PgPool, Row};

use crate::dataset::Dataset;
use crate::embed::{Embedder, passage_text};

/// Passages per embedding request (each request carries both formats: 2 × BATCH inputs).
const BATCH: usize = 16;
/// Requests in flight: keeps all the server's parallel slots busy (each input takes one).
const CONCURRENCY: usize = 4;

#[derive(Deserialize)]
struct CorpusRow {
    id: String,
    title: String,
    text: String,
    in_memory: bool,
}

#[derive(Deserialize)]
struct PaperEntry {
    entry_id: String,
    passage_id: String,
}

fn read_jsonl<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Vec<T>> {
    let raw = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).with_context(|| format!("parse {}", path.display())))
        .collect()
}

fn sha256_hex(s: &str) -> String {
    Sha256::digest(s.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

pub struct Options<'a> {
    pub dataset: Dataset,
    /// The dataset's folder.
    pub data_dir: &'a Path,
    pub reembed: bool,
    pub query_instruction: &'a str,
}

pub async fn run(pool: &PgPool, embedder: &Embedder, opts: Options<'_>) -> Result<()> {
    let corpus: Vec<CorpusRow> = read_jsonl(&opts.data_dir.join("corpus.jsonl"))?;
    let paper: Vec<PaperEntry> = read_jsonl(&opts.data_dir.join("paper_index.jsonl"))?;
    check_dataset(pool, opts.dataset).await?;
    load(pool, &corpus, &paper).await?;

    let (server_model, build) = embedder.server_info().await?;
    let wanted = BTreeMap::from([
        ("embedding_model", embedder.model().to_owned()),
        ("embedding_server_model", server_model),
        (
            "passage_format",
            r"embedding: title + '\n' + text; embedding_text_only: text".to_owned(),
        ),
    ]);
    check_provenance(pool, &wanted, opts.reembed).await?;

    embed_missing(pool, embedder).await?;

    let mut meta = wanted;
    meta.insert("dataset", opts.dataset.name().to_owned());
    meta.insert(
        "query_format",
        r"'Instruct: ' + instruction + '\nQuery:' + question".to_owned(),
    );
    meta.insert("query_instruction", opts.query_instruction.to_owned());
    meta.insert("llama_cpp_build", build);
    write_meta(pool, &meta).await?;
    verify(pool, corpus.len(), paper.len()).await
}

/// The dataset held by a database with this `index_meta`. Indexes built before the dataset
/// was recorded hold MuSiQue.
fn held_dataset(stored: Option<&str>) -> &str {
    stored.unwrap_or(Dataset::Musique.name())
}

fn ensure_same_dataset(held: &str, dataset: Dataset) -> Result<()> {
    ensure!(
        held == dataset.name(),
        "this database holds the {held} index, not {}: check {} (see .env.example)",
        dataset.name(),
        dataset.env_var("DATABASE_URL")
    );
    Ok(())
}

/// Before loading: an empty database takes any dataset, otherwise only the one it holds.
async fn check_dataset(pool: &PgPool, dataset: Dataset) -> Result<()> {
    let has_passages: bool = sqlx::query_scalar("SELECT EXISTS (SELECT 1 FROM passages)")
        .fetch_one(pool)
        .await?;
    if !has_passages {
        return Ok(());
    }
    let stored: Option<String> =
        sqlx::query_scalar("SELECT value FROM index_meta WHERE key = 'dataset'")
            .fetch_optional(pool)
            .await?;
    ensure_same_dataset(held_dataset(stored.as_deref()), dataset)
}

async fn load(pool: &PgPool, corpus: &[CorpusRow], paper: &[PaperEntry]) -> Result<()> {
    let col = |f: fn(&CorpusRow) -> String| corpus.iter().map(f).collect::<Vec<_>>();
    let ids = col(|r| r.id.clone());
    let mut tx = pool.begin().await?;
    sqlx::query("DELETE FROM paper_index")
        .execute(&mut *tx)
        .await?;
    // A changed title or text clears that passage's vectors, so it gets re-embedded.
    sqlx::query(
        "INSERT INTO passages (id, title, text, in_memory, content_hash)
         SELECT * FROM UNNEST($1::text[], $2::text[], $3::text[], $4::bool[], $5::text[])
         ON CONFLICT (id) DO UPDATE SET
           in_memory = EXCLUDED.in_memory,
           title = EXCLUDED.title,
           text = EXCLUDED.text,
           content_hash = EXCLUDED.content_hash,
           embedding = CASE WHEN passages.title = EXCLUDED.title
                             AND passages.content_hash = EXCLUDED.content_hash
                            THEN passages.embedding END,
           embedding_text_only = CASE WHEN passages.content_hash = EXCLUDED.content_hash
                                      THEN passages.embedding_text_only END",
    )
    .bind(&ids)
    .bind(col(|r| r.title.clone()))
    .bind(col(|r| r.text.clone()))
    .bind(corpus.iter().map(|r| r.in_memory).collect::<Vec<_>>())
    .bind(col(|r| sha256_hex(&r.text)))
    .execute(&mut *tx)
    .await?;
    let removed = sqlx::query("DELETE FROM passages WHERE id <> ALL($1)")
        .bind(&ids)
        .execute(&mut *tx)
        .await?
        .rows_affected();
    sqlx::query("INSERT INTO paper_index (entry_id, passage_id) SELECT * FROM UNNEST($1::text[], $2::text[])")
        .bind(paper.iter().map(|e| e.entry_id.clone()).collect::<Vec<_>>())
        .bind(paper.iter().map(|e| e.passage_id.clone()).collect::<Vec<_>>())
        .execute(&mut *tx)
        .await?;
    tx.commit().await?;
    println!(
        "loaded {} passages ({removed} removed), {} paper-index entries",
        corpus.len(),
        paper.len()
    );
    Ok(())
}

async fn check_provenance(
    pool: &PgPool,
    wanted: &BTreeMap<&str, String>,
    reembed: bool,
) -> Result<()> {
    let stored: BTreeMap<String, String> = sqlx::query("SELECT key, value FROM index_meta")
        .fetch_all(pool)
        .await?
        .into_iter()
        .map(|r| (r.get("key"), r.get("value")))
        .collect();
    let changed: Vec<String> = wanted
        .iter()
        .filter_map(|(k, v)| match stored.get(*k) {
            Some(old) if old != v => Some(format!("{k}: {old} → {v}")),
            _ => None,
        })
        .collect();
    if changed.is_empty() {
        return Ok(());
    }
    if !reembed {
        bail!(
            "the stored vectors were built differently:\n  {}\nRe-run with --reembed to clear and rebuild them.",
            changed.join("\n  ")
        );
    }
    sqlx::query("UPDATE passages SET embedding = NULL, embedding_text_only = NULL")
        .execute(pool)
        .await?;
    println!("cleared all vectors (--reembed): {}", changed.join("; "));
    Ok(())
}

async fn embed_missing(pool: &PgPool, embedder: &Embedder) -> Result<()> {
    let todo: Vec<(String, String, String)> = sqlx::query_as(
        "SELECT id, title, text FROM passages
         WHERE embedding IS NULL OR embedding_text_only IS NULL ORDER BY id",
    )
    .fetch_all(pool)
    .await?;
    if todo.is_empty() {
        println!("all passages already embedded");
        return Ok(());
    }
    println!(
        "embedding {} passages (2 formats) with {}",
        todo.len(),
        embedder.model()
    );
    let start = Instant::now();
    let total = todo.len();

    futures::stream::iter(todo.chunks(BATCH).map(|chunk| async move {
        let mut inputs: Vec<String> = chunk
            .iter()
            .map(|(_, title, text)| passage_text(title, text))
            .collect();
        inputs.extend(chunk.iter().map(|(_, _, text)| text.clone()));
        let vecs = embedder.embed(&inputs).await?;
        let (full, text_only) = vecs.split_at(chunk.len());
        sqlx::query(
            "UPDATE passages p SET embedding = u.e, embedding_text_only = u.t
             FROM UNNEST($1::text[], $2::vector[], $3::vector[]) AS u(id, e, t)
             WHERE p.id = u.id",
        )
        .bind(
            chunk
                .iter()
                .map(|(id, _, _)| id.clone())
                .collect::<Vec<_>>(),
        )
        .bind(full.iter().cloned().map(Vector::from).collect::<Vec<_>>())
        .bind(
            text_only
                .iter()
                .cloned()
                .map(Vector::from)
                .collect::<Vec<_>>(),
        )
        .execute(pool)
        .await?;
        Ok::<usize, anyhow::Error>(chunk.len())
    }))
    .buffer_unordered(CONCURRENCY)
    .try_fold(0usize, |done, n| async move {
        let done = done + n;
        if done % 1600 < BATCH || done == total {
            let secs = start.elapsed().as_secs_f64();
            println!("  {done}/{total}  ({:.0} passages/s)", done as f64 / secs);
        }
        Ok(done)
    })
    .await?;
    Ok(())
}

async fn write_meta(pool: &PgPool, meta: &BTreeMap<&str, String>) -> Result<()> {
    sqlx::query(
        "INSERT INTO index_meta (key, value) SELECT * FROM UNNEST($1::text[], $2::text[])
         ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
    )
    .bind(meta.keys().map(|k| k.to_string()).collect::<Vec<_>>())
    .bind(meta.values().cloned().collect::<Vec<_>>())
    .execute(pool)
    .await?;
    Ok(())
}

async fn verify(pool: &PgPool, n_corpus: usize, n_paper: usize) -> Result<()> {
    let row = sqlx::query(
        "SELECT count(*) AS n,
                count(*) FILTER (WHERE in_memory) AS n_mem,
                count(*) FILTER (WHERE embedding IS NULL OR embedding_text_only IS NULL) AS missing,
                count(DISTINCT vector_dims(embedding)) AS dims_kinds,
                min(vector_dims(embedding)) AS dims,
                (SELECT count(*) FROM paper_index) AS n_paper
         FROM passages",
    )
    .fetch_one(pool)
    .await?;
    let (n, n_mem, missing, kinds, dims, n_paper_db): (i64, i64, i64, i64, Option<i32>, i64) = (
        row.get("n"),
        row.get("n_mem"),
        row.get("missing"),
        row.get("dims_kinds"),
        row.get("dims"),
        row.get("n_paper"),
    );
    ensure!(
        n as usize == n_corpus,
        "{n} passages in the index, {n_corpus} in the corpus"
    );
    ensure!(
        n_paper_db as usize == n_paper,
        "{n_paper_db} paper-index entries, expected {n_paper}"
    );
    ensure!(missing == 0, "{missing} passages still without vectors");
    ensure!(
        kinds == 1,
        "vectors of {kinds} different dimensions in one index"
    );
    println!(
        "index ok: {n} passages ({n_mem} in the memory corpus), {n_paper_db} paper-index entries, {}-dim vectors",
        dims.unwrap_or(0)
    );
    Ok(())
}

/// Before querying: the index must exist, hold `dataset`, and queries must match how it was
/// built (same embedding model on the server, same query instruction). Returns the instruction.
///
/// A different model would compare question and passage vectors from two embedding spaces:
/// retrieval would silently return noise. A different instruction would make the recorded
/// provenance wrong. Changing the instruction only needs `rag index` (no re-embedding).
pub async fn query_setup(
    pool: &PgPool,
    dataset: Dataset,
    embedder: &Embedder,
    instruction: &str,
) -> Result<String> {
    let meta: BTreeMap<String, String> = sqlx::query("SELECT key, value FROM index_meta")
        .fetch_all(pool)
        .await?
        .into_iter()
        .map(|r| (r.get("key"), r.get("value")))
        .collect();
    let stored = |k: &str| meta.get(k).map(String::as_str).unwrap_or("");
    ensure!(
        !meta.is_empty(),
        "the index is empty: run `rag index` first"
    );
    ensure_same_dataset(
        held_dataset(meta.get("dataset").map(String::as_str)),
        dataset,
    )?;

    let (server_model, _) = embedder.server_info().await?;
    let checks = [
        ("EMBEDDING_MODEL", "embedding_model", embedder.model()),
        (
            "served GGUF",
            "embedding_server_model",
            server_model.as_str(),
        ),
        (
            "EMBEDDING_QUERY_INSTRUCTION",
            "query_instruction",
            instruction,
        ),
    ];
    let diffs: Vec<String> = checks
        .iter()
        .filter(|(_, key, now)| stored(key) != *now)
        .map(|(what, key, now)| format!("{what}: index built with {:?}, now {now:?}", stored(key)))
        .collect();
    if !diffs.is_empty() {
        bail!(
            "queries don't match the index:\n  {}\nRe-run `rag index` (add --reembed if the model changed).",
            diffs.join("\n  ")
        );
    }
    Ok(instruction.to_owned())
}
