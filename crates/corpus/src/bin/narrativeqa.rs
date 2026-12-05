//! Build the NarrativeQA corpus and questions (from scripts/download_narrativeqa.sh).
//!
//! Inputs (in `--data-dir`):
//! - `raw/narrativeqa/narrativeqa_dev_10_doc_corpus.json`: HippoRAG 2's split of the 10
//!   documents into 4,111 passages, `[{idx: "<document_id>_<position>", title, text}]`. The
//!   MeMo paper's NarrativeQA RAG baselines search this file.
//! - `raw/narrativeqa/narrativeqa_valid_questions_chunks.jsonl`: the MeMo paper's 293
//!   questions, `{query_id, question, answers, document_id, ..}`.
//!
//! Outputs (in `--data-dir/narrativeqa/`):
//! - `corpus.jsonl`: one line per passage `{id, title, text, in_memory, document_id}`, in
//!   document then position order. Title and text exactly as published; IDs as for MuSiQue
//!   (`lib.rs`). `in_memory` is true everywhere: MeMo's memory learns all 10 documents.
//! - `questions.jsonl`: `{qid, question, answer, answer_aliases, document_id}` in MeMo's
//!   order. `answer` is the first reference answer, `answer_aliases` the others (surrounding
//!   whitespace trimmed). No gold passages: NarrativeQA only says which document answers.
//! - `paper_index.jsonl`: the index the MeMo paper's RAG baselines searched,
//!   `{entry_id, passage_id}`, each passage once.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use corpus::stable_id;
use serde::{Deserialize, Serialize};

const DOCUMENTS: usize = 10;
const PASSAGES: usize = 4_111;
const QUESTIONS: usize = 293;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "data")]
    data_dir: PathBuf,
}

#[derive(Deserialize)]
struct RawPassage {
    idx: String,
    title: String,
    text: String,
}

#[derive(Deserialize)]
struct RawQuestion {
    query_id: String,
    question: String,
    answers: Vec<String>,
    document_id: String,
}

#[derive(Serialize)]
struct Passage<'a> {
    id: String,
    title: &'a str,
    text: &'a str,
    in_memory: bool,
    document_id: &'a str,
}

#[derive(Serialize)]
struct Question<'a> {
    qid: &'a str,
    question: &'a str,
    answer: &'a str,
    answer_aliases: Vec<&'a str>,
    document_id: &'a str,
}

#[derive(Serialize)]
struct PaperEntry<'a> {
    entry_id: &'a str,
    passage_id: &'a str,
}

/// `"<document_id>_<position>"` → (document_id, position).
fn split_idx(idx: &str) -> Result<(&str, usize)> {
    let (doc, pos) = idx
        .rsplit_once('_')
        .with_context(|| format!("passage id {idx:?}"))?;
    Ok((
        doc,
        pos.parse().with_context(|| format!("passage id {idx:?}"))?,
    ))
}

fn read(path: &Path) -> Result<String> {
    fs::read_to_string(path).with_context(|| format!("read {}", path.display()))
}

fn write_jsonl<T: Serialize>(path: &Path, rows: &[T]) -> Result<()> {
    let file = File::create(path).with_context(|| format!("create {}", path.display()))?;
    let mut w = BufWriter::new(file);
    for row in rows {
        serde_json::to_writer(&mut w, row)?;
        w.write_all(b"\n")?;
    }
    w.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let raw = args.data_dir.join("raw/narrativeqa");
    let out = args.data_dir.join("narrativeqa");

    let raw_passages: Vec<RawPassage> =
        serde_json::from_str(&read(&raw.join("narrativeqa_dev_10_doc_corpus.json"))?)?;
    ensure!(
        raw_passages.len() == PASSAGES,
        "expected {PASSAGES} passages, found {}",
        raw_passages.len()
    );
    let mut ordered = raw_passages
        .iter()
        .map(|p| Ok((split_idx(&p.idx)?, p)))
        .collect::<Result<Vec<_>>>()?;
    ordered.sort_by(|a, b| a.0.cmp(&b.0));

    // Every document: one title, positions 0..n with none missing.
    let mut documents: BTreeMap<&str, (&str, usize)> = BTreeMap::new();
    for &((doc, pos), p) in &ordered {
        let (title, count) = documents.entry(doc).or_insert((&p.title, 0));
        ensure!(
            *title == p.title,
            "{doc}: two titles, {title:?} and {:?}",
            p.title
        );
        ensure!(
            pos == *count,
            "{doc}: passage {count} missing (next is {pos})"
        );
        *count += 1;
    }
    ensure!(
        documents.len() == DOCUMENTS,
        "expected {DOCUMENTS} documents, found {}",
        documents.len()
    );

    let mut seen: HashSet<String> = HashSet::new();
    let mut passages = Vec::with_capacity(PASSAGES);
    let mut paper_index = Vec::with_capacity(PASSAGES);
    for &((doc, _), p) in &ordered {
        let id = stable_id(&p.title, &p.text);
        if !seen.insert(id.clone()) {
            bail!("id collision on {id} ({}): duplicate passage text?", p.idx);
        }
        passages.push(Passage {
            id,
            title: &p.title,
            text: &p.text,
            in_memory: true,
            document_id: doc,
        });
    }
    for (&(_, p), passage) in ordered.iter().zip(&passages) {
        paper_index.push(PaperEntry {
            entry_id: &p.idx,
            passage_id: &passage.id,
        });
    }

    let raw_questions: Vec<RawQuestion> =
        read(&raw.join("narrativeqa_valid_questions_chunks.jsonl"))?
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| Ok(serde_json::from_str(l)?))
            .collect::<Result<_>>()?;
    ensure!(
        raw_questions.len() == QUESTIONS,
        "expected {QUESTIONS} questions, found {}",
        raw_questions.len()
    );
    let mut qids: HashSet<&str> = HashSet::new();
    let mut per_document: HashMap<&str, usize> = HashMap::new();
    let mut questions = Vec::with_capacity(QUESTIONS);
    for q in &raw_questions {
        ensure!(
            qids.insert(&q.query_id),
            "duplicate question id {}",
            q.query_id
        );
        ensure!(
            documents.contains_key(q.document_id.as_str()),
            "{}: document {} is not in the corpus",
            q.query_id,
            q.document_id
        );
        let mut answers = q.answers.iter().map(|a| a.trim());
        let answer = answers
            .next()
            .with_context(|| format!("{}: no reference answer", q.query_id))?;
        *per_document.entry(&q.document_id).or_default() += 1;
        questions.push(Question {
            qid: &q.query_id,
            question: &q.question,
            answer,
            answer_aliases: answers.collect(),
            document_id: &q.document_id,
        });
    }
    ensure!(
        per_document.len() == DOCUMENTS,
        "questions cover {} of {DOCUMENTS} documents",
        per_document.len()
    );

    fs::create_dir_all(&out)?;
    write_jsonl(&out.join("corpus.jsonl"), &passages)?;
    write_jsonl(&out.join("questions.jsonl"), &questions)?;
    write_jsonl(&out.join("paper_index.jsonl"), &paper_index)?;

    for (doc, (title, count)) in &documents {
        let n = per_document[doc];
        println!("{count:5} passages {n:3} questions  {title}");
    }
    println!(
        "wrote {} passages, {} questions to {}",
        passages.len(),
        questions.len(),
        out.display()
    );
    Ok(())
}
