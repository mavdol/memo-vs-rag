//! Simple RAG, reproducing the MeMo paper's dense-retrieval baseline: top-k passages →
//! one executive call → answer.
//!
//! Prompt, context format and answer parsing are those of the paper's baselines
//! (`baselines/utils/generate.py` in https://github.com/arunv3rma/MeMo, commit a679d32):
//! passages numbered `[i]`, text only (no titles), a JSON answer `{"answer": …}`.
//! Deviation: temperature 0 instead of their 0.7 (they average 3 seeds; one deterministic
//! run is cheaper and keeps the comparison between index variants free of sampling noise).

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use futures::StreamExt;
use pgvector::Vector;
use serde_json::{Value, json};
use sqlx::PgPool;

use crate::answers::{AnswerFile, Latency, Question, Record};
use crate::chat::Chat;
use crate::embed::{Embedder, query_text};
use crate::retrieve::{self, Index};

/// Verbatim from the paper's baselines.
const SYSTEM_PROMPT: &str = "You are a helpful assistant. Answer the user's question using only the provided context. \
Output the answer in JSON format with strictly one string field: 'answer'. \
Do not wrap the JSON in markdown code blocks or backticks.";

pub const TEMPERATURE: f64 = 0.0;
pub const MAX_TOKENS: u32 = 512;

pub struct Options<'a> {
    pub index: Index,
    pub k: usize,
    pub config: &'a str,
    pub concurrency: usize,
    pub instruction: &'a str,
    pub results_dir: &'a Path,
}

fn messages(question: &str, passages: &[String]) -> Vec<Value> {
    let context = passages
        .iter()
        .enumerate()
        .map(|(i, p)| format!("[{}] {p}", i + 1))
        .collect::<Vec<_>>()
        .join("\n\n");
    vec![
        json!({"role": "system", "content": SYSTEM_PROMPT}),
        json!({"role": "user", "content": format!("Context:\n{context}\n\nQuestion: {question}")}),
    ]
}

/// The paper's answer extraction: JSON `answer` field, else a regex, else the whole text.
pub fn parse_answer(output: &str) -> String {
    let mut s = output.trim();
    if let Some(rest) = s.strip_prefix("```") {
        s = rest.trim_start_matches("json").trim();
        s = s.strip_suffix("```").unwrap_or(s).trim();
    }
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(s) {
        let answer = map
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("answer"))
            .map(|(_, v)| v);
        return match answer {
            Some(Value::String(a)) => a.clone(),
            Some(other) => other.to_string(),
            None => "N/A".to_owned(),
        };
    }
    for prefix in ["\"answer\"", "\"Answer\""] {
        if let Some(i) = s.find(prefix) {
            let rest = s[i + prefix.len()..]
                .trim_start()
                .trim_start_matches(':')
                .trim_start();
            if let Some(body) = rest.strip_prefix('"')
                && let Some(end) = body.find('"')
            {
                return body[..end].to_owned();
            }
        }
    }
    if s.is_empty() {
        "N/A".to_owned()
    } else {
        s.to_owned()
    }
}

async fn answer_one(
    pool: &PgPool,
    embedder: &Embedder,
    chat: &Chat,
    q: &Question,
    opts: &Options<'_>,
) -> Result<Record> {
    let t0 = Instant::now();
    let qv = embedder
        .embed(&[query_text(opts.instruction, &q.question)])
        .await?;
    let qv = Vector::from(qv.into_iter().next().context("no query embedding")?);
    let t_embed = t0.elapsed();

    let hits = retrieve::dense(pool, opts.index, &qv, opts.k).await?;
    let t_retrieve = t0.elapsed() - t_embed;

    let passages: Vec<String> = hits.iter().map(|h| h.text.clone()).collect();
    let t_llm_start = Instant::now();
    let reply = chat
        .complete(&messages(&q.question, &passages), TEMPERATURE, MAX_TOKENS)
        .await?;
    let t_llm = t_llm_start.elapsed();

    Ok(Record {
        qid: q.qid.clone(),
        config: opts.config.to_owned(),
        answer: parse_answer(&reply.content),
        abstained: false, // the paper's prompt has no abstention channel; the judge reads the text
        fallback: false,
        latency_ms: Latency {
            embed: Some(t_embed.as_millis() as u64),
            retrieve: Some(t_retrieve.as_millis() as u64),
            llm: Some(t_llm.as_millis() as u64),
            total: t0.elapsed().as_millis() as u64,
        },
        llm_calls: 1,
        input_tokens: reply.input_tokens,
        output_tokens: reply.output_tokens,
        retrieved: Some(hits.into_iter().map(|h| h.id).collect()),
        raw_output: reply.content,
    })
}

/// Opens the database connections and wakes the embedding server before anything is
/// timed, so cold-start costs don't land on the first questions' latency.
async fn warm_up(pool: &PgPool, embedder: &Embedder, opts: &Options<'_>) -> Result<()> {
    let one = || async {
        let v = embedder
            .embed(&[query_text(opts.instruction, "warm-up")])
            .await?;
        let v = Vector::from(v.into_iter().next().context("no embedding")?);
        retrieve::dense(pool, opts.index, &v, opts.k).await
    };
    futures::future::try_join_all((0..opts.concurrency).map(|_| one())).await?;
    Ok(())
}

/// Settings that define the run; stored next to the answers. Resuming with different
/// settings is refused, so one answers file never mixes two setups.
fn settings(opts: &Options<'_>, chat: &Chat, embedder: &Embedder, n: usize) -> Value {
    json!({
        "config": opts.config,
        "method": "simple RAG (MeMo paper baseline)",
        "index": opts.index.name(),
        "k": opts.k,
        "context": "passages numbered [i], text only",
        "system_prompt": SYSTEM_PROMPT,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "executive_model": chat.model(),
        "executive_thinking": chat.thinking(),
        "embedding_model": embedder.model(),
        "query_instruction": opts.instruction,
        "subset_size": n,
    })
}

pub async fn run(
    pool: &PgPool,
    embedder: &Embedder,
    chat: &Chat,
    questions: &[Question],
    n: usize,
    opts: Options<'_>,
) -> Result<()> {
    let mut file = AnswerFile::open(opts.results_dir, opts.config)?;
    let settings_path = file.path().with_file_name("settings.json");
    let wanted = settings(&opts, chat, embedder, n);
    if settings_path.exists() {
        let stored: Value = serde_json::from_str(&std::fs::read_to_string(&settings_path)?)?;
        ensure!(
            stored == wanted,
            "{} exists with different settings; use another --config or delete the folder.\nstored: {stored}\nnow:    {wanted}",
            settings_path.display()
        );
    } else {
        std::fs::write(
            &settings_path,
            serde_json::to_string_pretty(&wanted)? + "\n",
        )?;
    }

    let todo: Vec<&Question> = questions.iter().filter(|q| !file.is_done(&q.qid)).collect();
    println!(
        "{}: {} questions, {} already answered, {} to do ({} index, k = {}, {})",
        opts.config,
        questions.len(),
        questions.len() - todo.len(),
        todo.len(),
        opts.index.name(),
        opts.k,
        chat.model()
    );

    warm_up(pool, embedder, &opts).await?;

    let total = todo.len();
    let (mut done, mut failed) = (0usize, Vec::new());
    let mut stream = futures::stream::iter(todo.into_iter().map(|q| {
        let opts = &opts;
        async move { (q, answer_one(pool, embedder, chat, q, opts).await) }
    }))
    .buffer_unordered(opts.concurrency);

    while let Some((q, result)) = stream.next().await {
        match result {
            Ok(rec) => {
                file.write(&rec)?;
                done += 1;
                if done % 50 == 0 || done == total {
                    println!("  {done}/{total}");
                }
            }
            Err(e) => {
                eprintln!("  ! {}: {e:#}", q.qid);
                failed.push(q.qid.clone());
            }
        }
    }
    println!("written: {}", file.path().display());
    ensure!(
        failed.is_empty(),
        "{} questions failed; re-run to retry them",
        failed.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_like_the_paper() {
        assert_eq!(parse_answer(r#"{"answer": "June 1982"}"#), "June 1982");
        assert_eq!(
            parse_answer("```json\n{\"Answer\": \"Paris\"}\n```"),
            "Paris"
        );
        assert_eq!(parse_answer(r#"{"answer": 1986}"#), "1986");
        assert_eq!(
            parse_answer(r#"Sure: "answer": "Rockland County" (from [3])"#),
            "Rockland County"
        );
        assert_eq!(parse_answer("Rockland County"), "Rockland County");
        assert_eq!(parse_answer("  "), "N/A");
        assert_eq!(parse_answer(r#"{"result": "x"}"#), "N/A");
    }

    #[test]
    fn context_is_numbered_text_only() {
        let m = messages("Who?", &["First passage.".into(), "Second.".into()]);
        assert_eq!(
            m[1]["content"],
            "Context:\n[1] First passage.\n\n[2] Second.\n\nQuestion: Who?"
        );
        assert!(
            m[0]["content"]
                .as_str()
                .unwrap()
                .starts_with("You are a helpful assistant.")
        );
    }
}
