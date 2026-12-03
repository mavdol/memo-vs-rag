//! The question set every configuration answers, and the answer files it writes.
//!
//! One `results/<config>/answers.jsonl` per configuration, one line per question:
//! `{qid, config, answer, abstained, fallback, latency_ms, llm_calls, input_tokens,
//! output_tokens, …}` (scored by python/eval). Runs are resumable: questions already in
//! the file are skipped and new answers are appended as they arrive, so a crash or Ctrl-C
//! loses nothing and a question is never written twice.

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Deserialize)]
pub struct Question {
    pub qid: String,
    pub question: String,
}

/// The first `n` of the 1,000 questions (MeMo's order) + the 50 unanswerable ones.
pub fn expected(data_dir: &Path, n: usize) -> Result<Vec<Question>> {
    let read = |name: &str| -> Result<Vec<Question>> {
        fs::read_to_string(data_dir.join(name))
            .with_context(|| format!("read {name}"))?
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| Ok(serde_json::from_str(l)?))
            .collect()
    };
    let mut qs: Vec<Question> = read("questions.jsonl")?.into_iter().take(n).collect();
    qs.extend(read("subsets/unanswerable_50.jsonl")?);
    Ok(qs)
}

/// The latency of each component of one answer, in milliseconds.
#[derive(Serialize, Default)]
pub struct Latency {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retrieve: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub llm: Option<u64>,
    pub total: u64,
}

#[derive(Serialize)]
pub struct Record {
    pub qid: String,
    pub config: String,
    /// Short answer, scored by EM/F1 and the judge. Empty when the system abstains.
    pub answer: String,
    pub abstained: bool,
    pub fallback: bool,
    pub latency_ms: Latency,
    pub llm_calls: u32,
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// Retrieved passage IDs in rank order (diagnostics; not the cited sources).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retrieved: Option<Vec<String>>,
    /// Raw model output, kept for auditing the answer extraction.
    pub raw_output: String,
}

pub struct AnswerFile {
    path: PathBuf,
    done: HashSet<String>,
    out: BufWriter<File>,
}

impl AnswerFile {
    /// Opens `results/<config>/answers.jsonl` for appending; remembers the qids already there.
    pub fn open(results_dir: &Path, config: &str) -> Result<Self> {
        let dir = results_dir.join(config);
        fs::create_dir_all(&dir)?;
        let path = dir.join("answers.jsonl");
        let mut done = HashSet::new();
        if path.exists() {
            for line in fs::read_to_string(&path)?
                .lines()
                .filter(|l| !l.trim().is_empty())
            {
                let v: Value = serde_json::from_str(line)
                    .with_context(|| format!("corrupt line in {}", path.display()))?;
                done.insert(v["qid"].as_str().unwrap_or_default().to_owned());
            }
        }
        let out = BufWriter::new(OpenOptions::new().create(true).append(true).open(&path)?);
        Ok(Self { path, done, out })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn is_done(&self, qid: &str) -> bool {
        self.done.contains(qid)
    }

    /// Appends one record and flushes it to disk at once.
    pub fn write(&mut self, rec: &Record) -> Result<()> {
        if !self.done.insert(rec.qid.clone()) {
            anyhow::bail!("{} answered twice", rec.qid);
        }
        serde_json::to_writer(&mut self.out, rec)?;
        self.out.write_all(b"\n")?;
        self.out.flush()?;
        Ok(())
    }
}
